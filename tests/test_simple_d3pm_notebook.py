"""Exercise the standalone notebook's real definitions without a GPU or Drive account."""
import copy
import itertools
import json
from pathlib import Path

import nbformat
import pytest
import torch


NOTEBOOK = Path(__file__).resolve().parents[1] / 'Simple_Character_D3PM.ipynb'


@pytest.fixture(scope='module')
def api():
    import matplotlib
    matplotlib.use('Agg')
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    namespace = {'__name__': 'notebook_test'}
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        tag = cell.metadata['tags'][0]
        compile(cell.source, f'{NOTEBOOK}:{tag}', 'exec')
        if tag in ('imports', 'config') or tag.startswith('definitions_'):
            exec(compile(cell.source, f'{NOTEBOOK}:{tag}', 'exec'), namespace)
    torch.set_num_threads(1)
    return namespace


def fixture_config(api):
    config = copy.deepcopy(api['cfg'])
    config.update(seq_len=16, timesteps=4, width=32, layers=1, heads=4,
                  ff_multiplier=2, dropout=0.1, effective_batch=4, eval_batch=4,
                  eval_batches=2, eval_every=2, preview_every=100,
                  save_every_updates=2, warmup_updates=2)
    return config


def fixture_data(api, config):
    return api['build_data_payload'](
        'a cat sat on a mat. a dog ran home.\n' * 40,
        'the dog sat near a tree. a cat ran away.\n' * 10,
        config, {'fixture': True})


def make_trainer(api, config=None, microbatch=2):
    config = fixture_config(api) if config is None else config
    return api['Trainer'](config, fixture_data(api, config), torch.device('cpu'),
                          total_steps=10, micro_batch=microbatch)


def assert_state_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_state_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_state_equal(a, b)
    else:
        assert left == right


def test_weighted_loss_matches_enumerated_reverse_kl(api):
    """Compare the estimator with an explicit categorical KL for every noisy state."""
    x0 = torch.tensor([[0, 1]])
    T, mask_id, length = 4, 2, 2
    bound, estimator = 0.0, 0.0
    for t in range(1, T + 1):
        for masked in itertools.product((False, True), repeat=length):
            probability = 1.0
            for is_masked in masked:
                probability *= t / T if is_masked else 1 - t / T
            if not probability:
                continue
            xt = x0.clone()
            xt[0, torch.tensor(masked)] = mask_id
            # Let predictions depend on the whole noisy sequence, as a denoiser does.
            logits = torch.tensor([[[0.1 + float(xt.sum()), -0.7], [0.8, -0.2]]])
            p0 = logits.softmax(-1)
            kl = 0.0
            for pos, is_masked in enumerate(masked):
                if not is_masked:
                    continue  # Both reverse distributions are the same point mass.
                q = torch.zeros(3)
                q[int(x0[0, pos])] = 1 / t
                q[mask_id] = 1 - 1 / t
                p = torch.cat((p0[0, pos] / t, torch.tensor([1 - 1 / t])))
                nonzero = q > 0
                kl += float((q[nonzero] * (q[nonzero].log() - p[nonzero].log())).sum())
            loss, _, _ = api['weighted_d3pm_loss'](
                logits, x0, xt, torch.tensor([t]), T, mask_id)
            bound += probability * kl / length
            estimator += probability * float(loss) / T
    assert estimator == pytest.approx(bound, rel=2e-6)


def test_corruption_and_generation_invariants(api):
    trainer = make_trainer(api)
    x0 = torch.tensor([[0, 1] * 8])
    mask_id = trainer.model.mask_id
    assert torch.equal(api['q_sample'](x0, torch.tensor([0]), 4, mask_id), x0)
    assert api['q_sample'](x0, torch.tensor([4]), 4, mask_id).eq(mask_id).all()
    template = x0.masked_fill(torch.arange(16)[None] % 3 != 0, mask_id)
    final, frames = api['sample'](trainer.model, trainer.cfg, trainer.device,
                                 template=template, seed=7, snapshots=4)
    known = template != mask_id
    assert torch.equal(final[known], template[known])
    assert final.max() < mask_id
    for (_, previous), (_, following) in zip(frames, frames[1:]):
        visible = previous != mask_id
        assert torch.equal(previous[visible], following[visible])
    assert [t for t, _ in frames] == [4, 3, 2, 1, 0]


def test_resume_reproduces_next_optimizer_update(api, tmp_path):
    torch.manual_seed(919)
    trainer = make_trainer(api)
    for _ in range(3):
        assert trainer.train_update()[1]
    store = api['CheckpointStore'](tmp_path)
    store.save(trainer.state_dict())
    uninterrupted_loss, _ = trainer.train_update()
    expected = copy.deepcopy(trainer.state_dict())

    resumed = make_trainer(api)
    resumed.load_state_dict(store.load('latest'))
    resumed_loss, _ = resumed.train_update()
    actual = resumed.state_dict()
    assert resumed_loss == uninterrupted_loss
    for key in ('model', 'optimizer', 'scheduler', 'scaler', 'batch_rng', 'rng', 'step', 'tokens_seen'):
        assert_state_equal(expected[key], actual[key])


def test_evaluation_and_sampling_preserve_training_rng(api):
    trainer = make_trainer(api)
    before = api['capture_rng']()
    batch_before = trainer.batch_rng.get_state().clone()
    first = trainer.evaluate()
    assert_state_equal(before, api['capture_rng']())
    assert torch.equal(batch_before, trainer.batch_rng.get_state())
    second = trainer.evaluate()
    assert first == second
    api['sample'](trainer.model, trainer.cfg, trainer.device)
    assert_state_equal(before, api['capture_rng']())
    assert trainer.model.training


def test_damaged_newest_and_incomplete_write_recover(api, tmp_path):
    trainer = make_trainer(api)
    store = api['CheckpointStore'](tmp_path)
    older = store.save(trainer.state_dict())
    trainer.train_update()
    newest = store.save(trainer.state_dict())
    newest.with_suffix('.pt').write_bytes(b'truncated upload')
    (store.folder / 'step_999999999_aborted.pt.part').write_bytes(b'partial')
    assert store.load('latest')['step'] == 0
    assert older.exists()


def test_all_damaged_checkpoints_stop_instead_of_restarting(api, tmp_path):
    trainer = make_trainer(api)
    store = api['CheckpointStore'](tmp_path)
    path = store.save(trainer.state_dict())
    path.with_suffix('.pt').write_bytes(b'damaged')
    with pytest.raises(RuntimeError, match='refusing to restart silently'):
        store.load('latest')


def test_retention_preserves_best_and_three_newest(api, tmp_path):
    trainer = make_trainer(api)
    store = api['CheckpointStore'](tmp_path, keep_latest=3)
    for step in range(6):
        state = trainer.state_dict()
        state['step'] = step
        store.save(state, validation_bpc=1.0 if step == 1 else 3.0)
    assert {record['step'] for _, record in store.records()} == {1, 3, 4, 5}
    assert store.load('latest')['step'] == 5
    assert store.load('best')['step'] == 1


def test_data_cache_and_resume_mismatch_are_rejected(api, tmp_path):
    config = fixture_config(api)
    corpus = fixture_data(api, config)
    api['publish_payload'](tmp_path / 'data', 'corpus', corpus)
    recovered = api['prepare_data'](config, tmp_path)
    assert recovered['fingerprint'] == corpus['fingerprint']
    config['seed'] += 1
    with pytest.raises(ValueError, match='Cached data settings differ'):
        api['prepare_data'](config, tmp_path)
    trainer = make_trainer(api)
    state = trainer.state_dict()
    state['data_fingerprint'] = 'different corpus'
    with pytest.raises(ValueError, match='does not match'):
        trainer.load_state_dict(state)


def test_story_deduplication_and_split_exclusion(api):
    validation, hashes = api['collect_stories'](
        [{'text': 'A “cat” sat.'}], 5, set(), seed=0)
    train, _ = api['collect_stories'](
        [{'text': 'A "cat" sat.'}, {'text': 'A dog ran.'}, {'text': 'A dog ran.'},
         {'text': 'A bird flew.'}], 20, hashes, seed=0)
    assert 'cat' not in train
    assert train.count('A dog ran.') == 1
    assert 'A bird flew.' in train


def test_full_notebook_executes_and_resumes_on_cpu(api, tmp_path):
    """Execute every cell twice: fresh training, then an actual restore-only session."""
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    fixture = tmp_path / 'corpus.txt'
    fixture.write_text(('Once upon a time, a little cat went to the park. '
                        'The dog was happy and they played together.\n') * 80)
    override = f'''
USE_GOOGLE_DRIVE = False
LOCAL_ROOT = {str(tmp_path)!r}
RUN_NAME = 'execution_test'
MICRO_BATCH = 4
MAX_UPDATES = 4
SESSION_MINUTES = 1.0
cfg.update(source='text_file', text_path={str(fixture)!r}, seq_len=64, timesteps=4,
           width=32, layers=1, heads=4, ff_multiplier=2, effective_batch=4,
           eval_batch=4, eval_batches=2, eval_every=2, preview_every=100,
           save_every_updates=2)
torch.set_num_threads(1)
'''
    results = []
    for run in range(2):
        namespace = {'__name__': 'notebook_execution'}
        for cell in notebook.cells:
            if cell.cell_type != 'code':
                continue
            source = cell.source
            if cell.metadata['tags'][0] == 'config':
                source += override
                if run == 1:
                    source += '\nTRAIN = False\n'
            exec(compile(source, f'{NOTEBOOK}:{cell.metadata["tags"][0]}', 'exec'), namespace)
        results.append(namespace['trainer'])
        assert namespace['trainer'].step == 4
    assert_state_equal(results[0].model.state_dict(), results[1].model.state_dict())
    assert results[0].history == results[1].history
