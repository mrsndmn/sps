"""A cleanup plan names every file it touches; applying it re-checks each one."""
from pathlib import Path

import torch

from experiments.environment import COMMON_ROOT
from orchestration.checkpoint_cleanup import apply_plan, build_plan, identical_states, pinned_tokens, recorded_state


def _state(step, best=1.0, stage=False):
    return dict(model={'weight': torch.arange(6, dtype=torch.float32)}, optimizer={'step': step},
                step=step, best=best, stage=stage)


def _staged(folder):
    folder.mkdir(parents=True)
    for name in ('final.pt', 'latest.pt', 'best.pt'):
        torch.save(_state(8), folder / name)
    for name in ('stage_endpoint.pt', 'embedding_best.pt'):
        torch.save(_state(4, 2.0, True), folder / name)


def _sps(folder):
    folder.mkdir(parents=True)
    for tokens in range(10, 160, 10):
        torch.save(_state(tokens), folder / f'ckpt_tokens_{tokens}.pt')
    torch.save(_state(165), folder / 'ckpt_tokens_165_pre_decay.pt')
    torch.save(_state(180), folder / 'ckpt_tokens_180_final.pt')
    torch.save(_state(155), folder / 'ckpt.pt')


def test_recorded_state_and_identical_states(tmp_path):
    torch.save(_state(8), tmp_path / 'a.pt')
    torch.save(_state(8), tmp_path / 'b.pt')
    torch.save(_state(9), tmp_path / 'c.pt')
    (tmp_path / 'notes.pt').write_bytes(b'not a checkpoint')

    assert recorded_state(tmp_path / 'a.pt') == recorded_state(tmp_path / 'b.pt')
    assert recorded_state(tmp_path / 'a.pt') != recorded_state(tmp_path / 'c.pt')
    assert recorded_state(tmp_path / 'notes.pt') is None
    assert identical_states(tmp_path / 'a.pt', tmp_path / 'b.pt')
    assert not identical_states(tmp_path / 'a.pt', tmp_path / 'c.pt')


def test_plan_links_duplicates_and_prunes_snapshots(tmp_path):
    _staged(tmp_path / 'family' / 'out' / 'staged')
    _sps(tmp_path / 'family' / 'out' / 'sps')
    unfinished = tmp_path / 'family' / 'out' / 'unfinished'
    unfinished.mkdir(parents=True)
    for tokens in (10, 20, 30):
        torch.save(_state(tokens), unfinished / f'ckpt_tokens_{tokens}.pt')

    plan = build_plan(tmp_path, workers=2, log=lambda line: None)

    actions = {(entry['op'], entry['path']): entry for entry in plan['actions']}
    assert {('link', 'family/out/staged/latest.pt'), ('link', 'family/out/staged/best.pt'),
            ('link', 'family/out/staged/embedding_best.pt')} <= set(actions)
    assert actions[('link', 'family/out/staged/latest.pt')]['target'] == 'final.pt'
    assert actions[('link', 'family/out/staged/embedding_best.pt')]['target'] == 'stage_endpoint.pt'
    assert ('link', 'family/out/staged/stage_endpoint.pt') not in actions
    pruned = {path for op, path in actions if op == 'unlink'}
    assert pruned == {'family/out/sps/ckpt.pt', *(
        f'family/out/sps/ckpt_tokens_{tokens}.pt' for tokens in (10, 30, 50, 70, 80, 100, 110, 130, 140))}
    assert plan['unfinished'] == ['family/out/unfinished']
    assert plan['kept'] == []


def test_plan_keeps_states_that_differ_from_their_endpoint(tmp_path):
    folder = tmp_path / 'run'
    folder.mkdir()
    same_step_other_weights = _state(8)
    same_step_other_weights['model']['weight'] = torch.arange(6, dtype=torch.float32) + 1
    torch.save(_state(8), folder / 'final.pt')
    torch.save(same_step_other_weights, folder / 'latest.pt')

    plan = build_plan(tmp_path, workers=1, log=lambda line: None)

    assert plan['actions'] == []
    assert [entry['path'] for entry in plan['kept']] == ['run/latest.pt']


def test_apply_links_duplicates_and_refuses_changed_files(tmp_path):
    folder = tmp_path / 'run'
    _staged(folder)
    plan = build_plan(tmp_path, workers=2, log=lambda line: None)
    (folder / 'latest.pt').write_bytes(b'changed after the plan')

    done, refused = apply_plan(tmp_path, plan)

    assert [entry['path'] for entry in refused] == ['run/latest.pt']
    assert (folder / 'best.pt').is_symlink() and (folder / 'embedding_best.pt').is_symlink()
    assert not (folder / 'final.pt').is_symlink() and not (folder / 'stage_endpoint.pt').is_symlink()
    assert torch.load(folder / 'best.pt', weights_only=False)['step'] == 8
    assert torch.load(folder / 'embedding_best.pt', weights_only=False)['step'] == 4
    assert (folder / 'latest.pt').read_bytes() == b'changed after the plan'
    assert sorted(path.name for path in folder.iterdir()) == [
        'best.pt', 'embedding_best.pt', 'final.pt', 'latest.pt', 'stage_endpoint.pt']


def test_summary_lists_families_largest_first():
    from orchestration.checkpoint_cleanup import summary

    plan = dict(actions=[dict(op='link', path='small/run/latest.pt', size=2_000_000_000),
                         dict(op='unlink', path='big/run/ckpt.pt', size=5_000_000_000),
                         dict(op='unlink', path='big/run/ckpt_tokens_10.pt', size=5_000_000_000)],
                kept=[dict(op='kept', path='big/run/best.pt', size=1_000_000_000)], unfinished=['big/run/other'])

    lines = summary(plan).splitlines()

    assert lines[0].startswith('big') and 'unlink 2 (10.0 GB)' in lines[0] and 'kept 1 (1.0 GB)' in lines[0]
    assert lines[1].startswith('small') and 'link 1 (2.0 GB)' in lines[1]
    assert 'delete 10.0 GB, replace by symlinks 2.0 GB' in lines[2] and 'unfinished folders skipped 1' in lines[2]


def test_pinned_tokens_name_the_comparison_snapshot():
    pins = {str(Path(path).relative_to(COMMON_ROOT)): value for path, value in pinned_tokens().items()}
    assert pins['standard-8k/out/standard_8k_xl'] == (20_000_145_408,)
