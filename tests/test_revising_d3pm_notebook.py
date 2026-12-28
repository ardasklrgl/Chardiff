"""Check the revising notebook against independent dense D3PM calculations."""
import copy
from pathlib import Path

import nbformat
import pytest
import torch

from test_simple_d3pm_notebook import (
    fixture_config, fixture_data, make_trainer, assert_state_equal,
    test_resume_reproduces_next_optimizer_update,
    test_evaluation_and_sampling_preserve_training_rng,
    test_damaged_newest_and_incomplete_write_recover,
    test_all_damaged_checkpoints_stop_instead_of_restarting,
)

NOTEBOOK = Path(__file__).resolve().parents[1] / 'Revising_Character_D3PM.ipynb'


@pytest.fixture(scope='module')
def api():
    import matplotlib
    matplotlib.use('Agg')
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    namespace = {'__name__': 'revising_notebook_test'}
    for cell in nb.cells:
        if cell.cell_type != 'code':
            continue
        tag = cell.metadata['tags'][0]
        compile(cell.source, f'{NOTEBOOK}:{tag}', 'exec')
        if tag in ('imports', 'config') or tag.startswith('definitions_'):
            exec(compile(cell.source, f'{NOTEBOOK}:{tag}', 'exec'), namespace)
    torch.set_num_threads(1)
    return namespace


def dense_chain(K, T, power):
    """Construct and multiply full step matrices, never calling notebook helpers."""
    identity = torch.eye(K + 1, dtype=torch.float64)
    steps = [identity]
    cumulative = [identity]
    old_a, old_v = 1.0, torch.zeros(K + 1, dtype=torch.float64)
    for t in range(1, T + 1):
        s = 1 - t / T
        a = s ** power
        v = torch.tensor([(s - a) / K] * K + [1 - s], dtype=torch.float64)
        ratio = a / old_a
        Q = ratio * identity + (v - ratio * old_v)[None, :]
        assert Q.min() >= -1e-14
        assert torch.allclose(Q.sum(-1), torch.ones(K + 1, dtype=torch.float64))
        steps.append(Q)
        cumulative.append(cumulative[-1] @ Q)
        old_a, old_v = a, v
    return steps, cumulative


def test_reverse_mixture_and_bound_match_dense_enumeration(api):
    K, T, power = 3, 5, 1.5
    steps, cumulative = dense_chain(K, T, power)
    for t in range(1, T + 1):
        for observed in range(K + 1):
            if t == T and observed != K:
                continue  # Zero-probability terminal observations.
            logits = torch.tensor([[[0.2, -0.6, 1.1]]], requires_grad=True)
            p0 = logits.double().softmax(-1)[0, 0]
            # A row for each possible clean x0, a column for every previous state.
            true_posteriors = cumulative[t - 1][:K] * steps[t][:, observed][None, :]
            true_posteriors /= cumulative[t][:K, observed, None]
            expected_p = (p0[:, None] * true_posteriors).sum(0)
            actual_p = api['reverse_probabilities'](
                logits.softmax(-1), torch.tensor([[observed]]), torch.tensor([t]), T, K, power)[0, 0]
            assert torch.allclose(actual_p.double(), expected_p, atol=3e-7, rtol=3e-6)
            assert actual_p.sum().item() == pytest.approx(1.0, abs=2e-6)
            for clean in range(K):
                loss, _, _ = api['weighted_d3pm_loss'](
                    logits, torch.tensor([[clean]]), torch.tensor([[observed]]),
                    torch.tensor([t]), T, K, power, auxiliary_weight=0)
                q = true_posteriors[clean]
                nz = q > 0
                expected_loss = T * (q[nz] * (q[nz].log() - expected_p[nz].log())).sum()
                assert loss.item() == pytest.approx(expected_loss.item(), abs=3e-6, rel=3e-5)
                actual_grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]
                expected_grad = torch.autograd.grad(expected_loss, logits, retain_graph=True)[0]
                assert torch.allclose(actual_grad, expected_grad, atol=3e-6, rtol=3e-5)


def test_corruption_distribution_and_endpoints(api):
    K, T = 3, 8
    x0 = torch.zeros((1, 100_000), dtype=torch.long)
    generator = torch.Generator().manual_seed(79)
    assert torch.equal(api['q_sample'](x0, torch.tensor([0]), T, K), x0)
    assert api['q_sample'](x0, torch.tensor([T]), T, K).eq(K).all()
    _, cumulative = dense_chain(K, T, 1.5)
    for t in (1, 4, 7):
        xt = api['q_sample'](x0, torch.tensor([t]), T, K, generator=generator)
        frequencies = torch.bincount(xt.flatten(), minlength=K + 1).double() / x0.numel()
        assert torch.allclose(frequencies, cumulative[t][0], atol=0.005)


def test_actual_sampler_revises_and_preserves_only_explicit_anchors(api):
    trainer = make_trainer(api)
    tokens, frames, stats = api['sample'](
        trainer.model, trainer.cfg, trainer.device, batch_size=32, snapshots=4,
        seed=912, return_stats=True)
    assert frames[0][1].eq(trainer.model.mask_id).all()
    assert tokens.max() < trainer.model.mask_id
    assert sum(row['remasked'] for row in stats) > 0
    assert sum(row['replaced'] for row in stats) > 0
    assert stats[-1]['masks_left'] == 0
    for i, row in enumerate(stats):
        before, after = frames[i][1], frames[i + 1][1]
        assert row['replaced'] == int((before.ne(trainer.model.mask_id) & after.ne(trainer.model.mask_id) & before.ne(after)).sum())
    template = torch.full((1, 16), trainer.model.mask_id, dtype=torch.long)
    template[:, ::3] = 0
    result, _ = api['sample'](trainer.model, trainer.cfg, trainer.device, template=template)
    assert result[:, ::3].eq(0).all()
    editable = torch.zeros((32, 16), dtype=torch.long)
    revised, _ = api['sample'](trainer.model, trainer.cfg, trainer.device, template=editable,
                               start_t=2, freeze_visible=False)
    assert revised.ne(editable).any()


def test_bound_excludes_auxiliary_loss_and_reports_correction_metrics(api):
    trainer = make_trainer(api)
    first = trainer.evaluate()
    trainer.cfg['auxiliary_weight'] = 1000.0
    assert trainer.evaluate() == first
    metrics = first['noise_levels']['t=2/4']
    assert metrics['wrong_visible']['count'] > 0
    assert metrics['correct_visible']['count'] > 0
    assert metrics['masked']['count'] > 0
    assert first['noise_levels']['t=4/4']['wrong_visible']['accuracy'] is None


def test_architecture_matches_original_and_wrong_process_resume_is_rejected(api, tmp_path):
    original_nb = nbformat.read(NOTEBOOK.with_name('Simple_Character_D3PM.ipynb'), as_version=4)
    namespace = dict(api)
    model_cell = next(c for c in original_nb.cells if c.cell_type == 'code' and 'class CharacterD3PM' in c.source)
    exec(model_cell.source, namespace)
    config = fixture_config(api)
    original = namespace['CharacterD3PM'](32, config)
    revised = api['CharacterD3PM'](32, config)
    assert {k: v.shape for k, v in original.state_dict().items()} == {k: v.shape for k, v in revised.state_dict().items()}
    assert sum(p.numel() for p in original.parameters()) == sum(p.numel() for p in revised.parameters())
    trainer = make_trainer(api)
    state = trainer.state_dict()
    state['cfg'].pop('diffusion_kind')
    store = api['CheckpointStore'](tmp_path)
    store.save(state)
    with pytest.raises(ValueError, match='Expected a revising checkpoint'):
        api['load_model_for_generation'](store, torch.device('cpu'), which='latest')


def test_full_notebook_fresh_and_resume(api, tmp_path):
    nb = nbformat.read(NOTEBOOK, as_version=4)
    fixture = tmp_path / 'corpus.txt'
    fixture.write_text(('Once upon a time, a little cat went to the park. '
                        'The dog was happy and they played together.\n') * 80)
    override = f'''
USE_GOOGLE_DRIVE = False
LOCAL_ROOT = {str(tmp_path)!r}
RUN_NAME = 'revising_execution'
MICRO_BATCH = 4
MAX_UPDATES = 4
SESSION_MINUTES = 1.0
cfg.update(source='text_file', text_path={str(fixture)!r}, seq_len=64, timesteps=4,
           width=32, layers=1, heads=4, ff_multiplier=2, effective_batch=4,
           eval_batch=4, eval_batches=2, eval_every=2, preview_every=2,
           save_every_updates=2)
torch.set_num_threads(1)
'''
    results = []
    for run in range(2):
        namespace = {'__name__': 'revising_execution_test'}
        for cell in nb.cells:
            if cell.cell_type != 'code':
                continue
            source = cell.source
            if cell.metadata['tags'][0] == 'config':
                source += override
                if run:
                    source += '\nTRAIN = False\n'
            exec(compile(source, f'{NOTEBOOK}:{cell.metadata["tags"][0]}', 'exec'), namespace)
        results.append(namespace['trainer'])
        assert namespace['trainer'].step == 4
    assert_state_equal(results[0].model.state_dict(), results[1].model.state_dict())
    assert results[0].history == results[1].history
