"""Portable decisions in the historical research code need no external video or weights."""

import runpy
from pathlib import Path

import numpy as np

ARCHIVE = Path(__file__).resolve().parents[1] / 'scripts/experiments/identity'


def test_sam_handoff_needs_history_separation_and_unlocked_pair(monkeypatch):
    stage = ARCHIVE / 'contacts-v17'
    monkeypatch.syspath_prepend(str(stage))
    association = runpy.run_path(str(stage / 'replay.py'))['association']
    frames = [dict(t=t, boxes=[[1, 0, 0, 10, 20], [2, 50, 0, 60, 20]]) for t in [-0.6, -0.4, -0.2, 0.2, 0.3, 0.4]]
    event = dict(id='case', target=1, x=0, y=0, frames=frames)
    obs = dict(
        source=1,
        rank=[[2, 0.9]],
        rev=[[1, 0.9]],
        forward={str(n): {'2': 0.92} for n in (3, 4, 5)},
        back={str(n): {'1': 0.92} for n in (0, 1, 2)},
        embeddings={'mask_2': 0.6, 'full_2': 0.6},
    )
    assert association(event, obs, locked=False)['accept']
    assert not association(event, obs, locked=True)['accept']
    assert not association(event, {**obs, 'rev': []}, locked=False)['accept']
    frames[0]['t'] = -0.49
    assert not association(event, obs, locked=False)['accept']


def test_v18_ambiguous_leaders_are_not_chosen():
    choose = runpy.run_path(str(ARCHIVE / 'contacts-v18/selected.py'))['choose']

    def candidate(track):
        return dict(
            previous=False,
            protected=False,
            context=dict(srole='player', drole='player', steam='A', dteam='A'),
            features=dict(j=track, matches=5, leader=True, past=0.8, seed=1, sam=0.8, sam_gap=0.16),
        )

    window = dict(duo=0.8, lost40=1)
    assert choose([candidate(3)], window) == (3, 'joint')
    assert choose([candidate(3), candidate(4)], window) is None
    assert choose([{**candidate(3), 'protected': True}], window) is None


def test_v19_protects_prior_decisions_and_skips_ties():
    choose = runpy.run_path(str(ARCHIVE / 'contacts-v19/pair19.py'))['select_changes']
    event = {'target': 1, 'frames': [{'t': t, 'boxes': [[1]]} for t in [-1, -0.8, -0.4, -0.3]]}

    def run(initial, targets, locked):
        features = [
            dict(
                n=1, j=j, leader=True, sam=0.7, sam_gap=0.2, past=0.7, seed=0.6, matches=3, sep_duration=0.4, distinct=4
            )
            for j in targets
        ]
        ctx = [dict(n=1, j=j, srole='player', drole='player') for j in targets]
        out, _ = choose([event], features, ctx, np.array([initial]), [[{2: 0.7, 3: 0.6}]], locked)
        return out[0]

    assert run(-1, [2], set()) == 2
    assert run(-1, [2], {(0, 2)}) == -1
    assert run(-1, [2, 3], set()) == -1
    assert run(7, [2], set()) == 7
