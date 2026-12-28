"""Verify causal modeling, likelihood, shared data, and runnable Colab notebook cells."""
import copy
import itertools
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
    test_retention_preserves_best_and_three_newest,
)

NOTEBOOK = Path(__file__).resolve().parents[1] / 'Autoregressive_Character_Transformer.ipynb'


@pytest.fixture(scope='module')
def api():
    import matplotlib
    matplotlib.use('Agg')
    nb=nbformat.read(NOTEBOOK,as_version=4)
    nbformat.validate(nb)
    ns={'__name__':'ar_notebook_test'}
    for cell in nb.cells:
        if cell.cell_type != 'code':
            continue
        tag=cell.metadata['tags'][0]
        compile(cell.source,f'{NOTEBOOK}:{tag}','exec')
        if tag in ('imports','config') or tag.startswith('definitions_'):
            exec(cell.source,ns)
    torch.set_num_threads(1)
    return ns


def test_no_current_or_future_target_leakage(api):
    trainer=make_trainer(api)
    model=trainer.model.eval()
    targets=torch.randint(model.bos_id,(2,16))
    changed=targets.clone()
    changed[:,7:]=(changed[:,7:]+1)%model.bos_id
    inputs=api['teacher_forcing_inputs'](targets,model.bos_id)
    assert inputs[:,0].eq(model.bos_id).all()
    assert torch.equal(inputs[:,1:],targets[:,:-1])
    # The prediction OF character 7 must not see character 7 or anything later.
    first=model(inputs)
    second=model(api['teacher_forcing_inputs'](changed,model.bos_id))
    assert torch.allclose(first[:,:8],second[:,:8],atol=1e-6)


def test_teacher_forcing_equals_sequential_likelihood_and_normalizes(api):
    cfg=fixture_config(api)
    cfg.update(seq_len=3,dropout=0.0)
    model=api['CharacterTransformer'](2,cfg).eval()
    targets=torch.tensor(list(itertools.product(range(2),repeat=3)))
    inputs=api['teacher_forcing_inputs'](targets,model.bos_id)
    logits=model(inputs)
    logprobs=logits.log_softmax(-1).gather(-1,targets[...,None]).squeeze(-1)
    total=logprobs.sum(-1)
    assert total.exp().sum().item()==pytest.approx(1.0,abs=2e-6)
    sequential=torch.zeros(len(targets))
    for i in range(3):
        current=model(inputs[:,:i+1])[:,-1].log_softmax(-1)
        sequential+=current.gather(-1,targets[:,i,None]).squeeze(-1)
    assert torch.allclose(total,sequential,atol=1e-6)
    loss=api['autoregressive_loss'](logits,targets)
    assert loss.item()==pytest.approx(-total.mean().item()/3,abs=1e-6)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_generation_reproducible_and_prefix_fixed(api):
    trainer=make_trainer(api)
    prefix=torch.tensor([1,2,3])
    one=api['sample'](trainer.model,trainer.cfg,trainer.device,seed=123,prefix=prefix,batch_size=3)
    two=api['sample'](trainer.model,trainer.cfg,trainer.device,seed=123,prefix=prefix,batch_size=3)
    assert torch.equal(one,two)
    assert one.shape==(3,16)
    assert torch.equal(one[:,:3],prefix[None].expand(3,-1))
    assert one.max()<trainer.model.bos_id
    with pytest.raises(ValueError):
        api['sample'](trainer.model,trainer.cfg,trainer.device,prefix=torch.tensor([trainer.model.bos_id]))


def test_reference_corpus_is_exact_and_missing_reference_is_not_silent(api,tmp_path):
    cfg=fixture_config(api)
    corpus=fixture_data(api,cfg)
    reference=tmp_path/cfg['reference_run_name']
    api['publish_payload'](reference/'data','corpus',corpus)
    recovered=api['prepare_data'](cfg,tmp_path/'ar_run')
    assert_state_equal(recovered,corpus)
    # After the first verified copy, the AR run is independent of the reference files.
    (reference/'data'/'corpus.json').unlink()
    assert_state_equal(api['prepare_data'](cfg,tmp_path/'ar_run'),corpus)
    with pytest.raises(FileNotFoundError,match='Reference corpus not found'):
        api['prepare_data'](cfg,tmp_path/'another_ar_run')
    api['publish_payload'](reference/'data','corpus',corpus)
    changed=copy.deepcopy(cfg)
    changed['seq_len']+=1
    with pytest.raises(ValueError,match='Reference data settings differ'):
        api['prepare_data'](changed,tmp_path/'mismatched_run')


def test_small_parameter_difference_and_wrong_checkpoint_rejected(api,tmp_path):
    nb=nbformat.read(NOTEBOOK.with_name('Simple_Character_D3PM.ipynb'),as_version=4)
    ns=dict(api)
    exec(next(c.source for c in nb.cells if c.cell_type=='code' and 'class CharacterD3PM' in c.source),ns)
    cfg=api['cfg']
    ar=api['CharacterTransformer'](80,cfg)
    diffusion=ns['CharacterD3PM'](80,cfg)
    ar_count=sum(p.numel() for p in ar.parameters())
    diff_count=sum(p.numel() for p in diffusion.parameters())
    assert diff_count-ar_count==2*cfg['width']**2+2*cfg['width']
    assert abs(ar_count/diff_count-1)<0.03
    trainer=make_trainer(api)
    state=trainer.state_dict()
    state['cfg'].pop('model_kind')
    store=api['CheckpointStore'](tmp_path)
    store.save(state)
    with pytest.raises(ValueError,match='autoregressive checkpoint'):
        api['load_model_for_generation'](store,torch.device('cpu'),'latest')


def test_full_notebook_training_and_resume(api,tmp_path):
    nb=nbformat.read(NOTEBOOK,as_version=4)
    corpus=tmp_path/'corpus.txt'
    corpus.write_text(('Once upon a time, a little cat went to the park. '
                      'The dog was happy and they played together.\n')*80)
    overrides=f'''
USE_GOOGLE_DRIVE=False
LOCAL_ROOT={str(tmp_path)!r}
RUN_NAME='ar_execution_test'
MICRO_BATCH=4
MAX_UPDATES=4
SESSION_MINUTES=1.0
cfg.update(source='text_file',text_path={str(corpus)!r},reference_run_name=None,
           seq_len=64,width=32,layers=1,heads=4,ff_multiplier=2,effective_batch=4,
           eval_batch=4,eval_batches=2,eval_every=2,preview_every=2,save_every_updates=2)
torch.set_num_threads(1)
'''
    runs=[]
    for run in range(2):
        ns={'__name__':'ar_execution'}
        for cell in nb.cells:
            if cell.cell_type!='code': continue
            source=cell.source
            if cell.metadata['tags'][0]=='config':
                source+=overrides
                if run: source+='\nTRAIN=False\n'
            exec(compile(source,f'{NOTEBOOK}:{cell.metadata["tags"][0]}','exec'),ns)
        assert ns['trainer'].step==4
        assert len(ns['sampling_results'])==9
        assert (ns['run_dir']/'comparison_summary.json').exists()
        assert 'nll_bpc' in ns['trainer'].history[-1]
        runs.append(ns['trainer'])
    assert_state_equal(runs[0].model.state_dict(),runs[1].model.state_dict())
    assert runs[0].history==runs[1].history
