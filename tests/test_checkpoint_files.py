"""One training state is stored once; its other names are symlinks to it."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from training.checkpoint_files import link_alias, milestone_names, write_milestone, write_state


def test_milestone_names_follow_step_and_improvement():
    assert milestone_names(5, False, True) == ['latest.pt']
    assert milestone_names(5, True, True) == ['embedding_best.pt', 'latest.pt']
    assert milestone_names(5, True, False, transition=5) == ['best.pt', 'latest.pt', 'stage_endpoint.pt']
    assert milestone_names(8, False, False, steps=8, transition=4, eval_steps=(8,)) == [
        'latest.pt', 'step_8.pt', 'final.pt'
    ]


def test_endpoint_holds_the_file_and_other_names_link_to_it(tmp_path):
    write_milestone({'step': 8}, tmp_path, ['best.pt', 'latest.pt', 'final.pt'])
    assert not (tmp_path / 'final.pt').is_symlink()
    for name in ('best.pt', 'latest.pt'):
        assert (tmp_path / name).is_symlink() and (tmp_path / name).readlink() == Path('final.pt')
        assert torch.load(tmp_path / name, weights_only=False) == {'step': 8}
    assert sorted(path.name for path in tmp_path.iterdir()) == ['best.pt', 'final.pt', 'latest.pt']


def test_milestone_without_endpoint_rewrites_each_name(tmp_path):
    (tmp_path / 'latest.pt').symlink_to('best.pt')
    write_milestone({'step': 3}, tmp_path, ['best.pt', 'latest.pt'])
    assert not any(path.is_symlink() for path in tmp_path.iterdir())


def test_saving_over_an_alias_replaces_the_link_not_its_target(tmp_path):
    write_milestone({'step': 8}, tmp_path, ['final.pt', 'latest.pt'])
    write_state({'step': 12}, tmp_path / 'latest.pt')
    assert torch.load(tmp_path / 'final.pt', weights_only=False) == {'step': 8}
    assert torch.load(tmp_path / 'latest.pt', weights_only=False) == {'step': 12}
    assert not (tmp_path / 'latest.pt').is_symlink()


def test_failed_endpoint_write_leaves_the_resume_cursor(tmp_path, monkeypatch):
    (tmp_path / 'latest.pt').write_text('previous interval')
    def interrupted(state, path):
        raise OSError('simulated interruption')
    monkeypatch.setattr(torch, 'save', interrupted)
    with pytest.raises(OSError):
        write_milestone({'step': 8}, tmp_path, ['latest.pt', 'final.pt'])
    assert (tmp_path / 'latest.pt').read_text() == 'previous interval'
    assert not (tmp_path / 'final.pt').exists()


def test_alias_is_relative_and_replaces_a_real_file(tmp_path):
    (tmp_path / 'stage_endpoint.pt').write_text('state')
    (tmp_path / 'latest.pt').write_text('older state')
    link_alias(tmp_path / 'stage_endpoint.pt', tmp_path / 'latest.pt')
    moved = tmp_path.parent / 'elsewhere'
    tmp_path.rename(moved)
    assert (moved / 'latest.pt').read_text() == 'state'


@pytest.mark.parametrize('suite, module, names', [
    ('ar-sps-qwen3-1.7b', 'workloads.adaptation.ar_sps_common', "milestone_names(8, True, False, steps=8, transition=4)"),
    ('ar-sps-qwen3-1.7b-instruct', 'workloads.instruction.extend_train', "milestone_names(2048, False, False, steps=2048, eval_steps=(2048,))"),
])
def test_worker_saves_the_final_milestone_once(tmp_path, suite, module, names):
    code = f'''from pathlib import Path
import sys, torch
from importlib import import_module
from training.checkpoint_files import milestone_names
from types import SimpleNamespace
worker = import_module("{module}")
worker.ACTIVE_EXPERIMENT = SimpleNamespace(name="arm")
root = Path(sys.argv[1])
model = torch.nn.Linear(2, 1)
worker.save(root, {names}, model, torch.optim.SGD(model.parameters(), lr=0.1), 1, 0.5, False, {{}})
assert not (root / "final.pt").is_symlink()
for name in (root).iterdir():
    if name.name != "final.pt":
        assert name.is_symlink() and name.resolve() == root / "final.pt"
assert torch.load(root / "latest.pt", weights_only=False)["step"] == 1
'''
    source = str(Path(__file__).resolve().parents[1] / 'src')
    subprocess.run([sys.executable, '-c', code, str(tmp_path)], check=True,
                   env={**os.environ, 'SPS_EXPERIMENT_SUITE': suite,
                        'PYTHONPATH': source + os.pathsep + os.environ.get('PYTHONPATH', '')})
