"""Exercise the Python entry points and verify compatibility with notebook checkpoints."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_script(model, root, *args, success=True):
    result = subprocess.run(
        [sys.executable, str(ROOT / f'train_{model}.py'), '--root', str(root), *args],
        capture_output=True, text=True, timeout=60,
    )
    if success:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
    return result.stdout + result.stderr


@pytest.mark.parametrize('model', ['d3pm', 'ar', 'revising'])
def test_offline_training_resume_and_prefix(model, tmp_path):
    run_script(model, tmp_path, '--smoke', '--minutes', '0.000001')
    output = run_script(model, tmp_path, '--smoke')
    assert 'Updates: 0/2' in output
    assert 'Run stopped cleanly at update 2' in output
    output = run_script(model, tmp_path, '--smoke', '--sample-only', '--prefix', 'Once')
    assert output.splitlines()[-1].startswith('Once')


def test_revising_checkpoint_is_rejected_by_masked_sampler(tmp_path):
    run_script('revising', tmp_path, '--smoke', '--run-name', 'mixed')
    error = run_script('d3pm', tmp_path, '--sample-only', '--run-name', 'mixed', success=False)
    assert 'different model' in error


def test_comparison_rejects_revising_checkpoint(tmp_path):
    run_script('revising', tmp_path, '--smoke', '--run-name', 'tinystories_char_5m')
    run_script('ar', tmp_path, '--smoke', '--run-name', 'tinystories_char_ar_5m',
               '--reference-run', 'tinystories_char_5m')
    cells = json.loads((ROOT / 'Compare_Character_Models.ipynb').read_text())['cells']
    namespace = {}
    for cell in cells:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if 'def load_checkpoint(' in source:
            namespace['RUN_ROOT'] = tmp_path
            with pytest.raises(ValueError, match='expected absorbing D3PM'):
                exec(source, namespace)
            return
        exec(source.replace('./character_d3pm_runs', str(tmp_path)), namespace)
    pytest.fail('Comparison checkpoint loader is missing')


def test_three_model_comparison(tmp_path, monkeypatch):
    for model in ('d3pm', 'ar', 'revising'):
        run_script(model, tmp_path, '--smoke')

    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(ROOT))
    import torch
    import train_revising

    torch.set_num_threads(1)
    cells = json.loads((ROOT / 'Compare_Character_Models.ipynb').read_text())['cells']
    namespace = {}
    for cell in cells:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if 'DIFFUSION_RUN =' in source:
            source = source.replace('./character_d3pm_runs', '.').replace("_5m'", "_5m_smoke'")
            source = source.replace('EVAL_BATCHES = 8', 'EVAL_BATCHES = 1')
            source = source.replace('EVAL_BATCH_SIZE = 32', 'EVAL_BATCH_SIZE = 4')
            source = source.replace("Once upon a time, there was a little ", "Once ")
        exec(source, namespace)

    result = json.loads((tmp_path / 'character_model_comparison.json').read_text())
    assert set(result['checkpoints']) == {'d3pm', 'revising', 'ar'}
    assert result['evaluation']['metrics']['revising_bound_bpc_mc'] > 0
    assert len(result['samples']) == 12
    assert len(result['completions']) == 3
    assert all(row['text'].startswith('Once ') for row in result['completions'])

    # Compare the notebook's reverse process with the actual revising trainer.
    model = namespace['models']['revising']
    state = namespace['states']['revising']
    ids, _ = train_revising.sample(model, state['cfg'], namespace['device'], seed=123)
    expected = train_revising.decode_tokens(ids[0], state['vocab'], model.mask_id)
    sample = next(row for row in result['samples'] if row['model'] == 'revising')
    assert sample['text'] == expected
