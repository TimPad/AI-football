"""A keeper and two teammates cross without any missing source rows."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.keeper_crossings import _Plan, _publish, _validate
from aifootball.perception.keeper_relay import relay
from aifootball.perception.keeper_repair import _Court
from aifootball.perception.keeper_sequences import repair_keeper_sequences
from test_identity_v38 import frame
from test_identity_v43 import reg
from test_identity_v44 import appearance, assert_intact, part


def _scene(venue, bad=None, mirror=False):
    # The first outfielder loses ID 4 at the contact and exits with ID 1.
    # ID 5 terminates on the outside edge and returns under ID 4.
    rows = frame(
        part(1, 0, 26, 106),
        part(1, 29, 60, 106),
        part(2, 23, 29, 106),
        part(2, 31, 60, 112),
        part(3, 26, 29, 110),
        part(4, 0, 21, 106),
        part(4, 28, 60, 98),
        part(5, 0, 28, 104),
        *([part(6, 24, 25, 106)] if bad == 'extra' else []),
    )
    people = []
    data = rows.to_dicts()
    for r in data:
        i, t = r['track_id'], r['frame_id']
        owner = i
        if i == 1:
            owner = 1 if t < 26 else 4
            r['role'] = 'goalkeeper' if 3 <= t < 19 else 'player'
        if i == 2:
            owner = 4 if t < 29 else 1
            r['role'] = 'goalkeeper'
            if 26 <= t < 29:
                r.update(role='unknown', team=None)
        if i == 3:
            owner = 1
            r.update(role='goalkeeper', foot_x=float(110 + t - 26))
        if i == 4 and t >= 28:
            owner = 5
        if t < 3 or 20 <= t <= 32:
            r['visibility'] = 'occluded'
        width = 26 if i == 5 else 14 if i == 4 else 10
        x = r['foot_x']
        r.update(x1=x - width / 2, x2=x + width / 2)
        if mirror:
            r.update(x1=400 - r['x2'], x2=400 - r['x1'], foot_x=400 - x, team='B' if r['team'] else None)
        if i == 3 and bad == 'team':
            r['team'] = 'B'
        if i == 3 and bad == 'shared':
            r['raw_track_id'] = 2
        if i == 3 and bad == 'clock':
            r['ts'] += 0.001
        if i == 5 and bad == 'edge':
            r['x1'] -= 7
        if i == 1 and t == 23 and bad == 'clean':
            r['visibility'] = 'clean'
        if i == 2 and t == 31 and bad == 'speed':
            r['foot_x'] = 220.0
        if i == 1 and t == 19 and bad == 'early_jump':
            r['foot_x'] = 220.0
        people.append(owner)
    actual = np.asarray(people)
    features, kit = appearance(rows, actual)
    if bad == 'kit':
        kit[(rows['track_id'] == 5).to_numpy()] += 100
    camera = reg(weak=[30] if bad == 'camera' else [])
    rows = pl.DataFrame(data, schema=rows.schema)
    v = _Court(rows, replace(venue, frame_width=400, frame_height=200), features, kit, camera, [])
    if bad == 'reserved':
        v.reserved.add(4)
    return v, actual


def _proposal(v):
    plan = _Plan(dict(appearance={}, edges=[], ignored=[], feet=[]))
    reason = relay(v, 1, plan) or _validate(v, plan)
    return reason, plan


@pytest.mark.parametrize('mirror', [False, True])
def test_relay_resolves_all_three_paths_atomically(venue, mirror):
    v, actual = _scene(venue, mirror=mirror)
    reason, plan = _proposal(v)
    assert reason is None
    assert len(plan.event['edges']) == 5
    assert not plan.duplicates and not plan.estimates
    out = _publish(v, [plan])
    assert_intact(v.rows, out)
    assert np.array_equal(out['track_id'], actual)
    assert set(out.filter(pl.col('role') == 'goalkeeper')['track_id']) == {1}
    assert json.loads(json.dumps(plan.event, allow_nan=False)) == plan.event
    _, again = _proposal(v)
    assert _publish(v, [again]).equals(out) and again.event == plan.event
    reversed_out, journal = repair_keeper_sequences(v.rows.reverse(), v.v, v.features, v.kit, reg().reverse(), [], [])
    assert reversed_out.reverse().equals(out)
    assert [e['mode'] for e in journal if e['reason'] == 'accepted'] == ['relay']


@pytest.mark.parametrize(
    'bad', ['team', 'shared', 'clock', 'edge', 'extra', 'clean', 'speed', 'early_jump', 'kit', 'camera', 'reserved']
)
def test_relay_declines_unsafe_or_ambiguous_evidence(venue, bad):
    v, _ = _scene(venue, bad)
    reason, plan = _proposal(v)
    assert reason
    assert not plan.duplicates and not plan.estimates
