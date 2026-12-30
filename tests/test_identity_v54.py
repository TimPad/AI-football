"""Synthetic recoveries and rejection cases for frozen contacts."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.contact_recovery import _check, _unchanged_prefix, recover_contacts
from aifootball.perception.keeper_crossings import _Plan, _publish
from aifootball.perception.keeper_repair import _Court
from test_identity_v38 import frame
from test_identity_v43 import reg
from test_identity_v44 import appearance, assert_intact, part


def _scene(kind, bad=''):
    left = part(2, 0, 60, 100)
    right = part(3, 70, 130, 102)
    other = []
    if kind == 'bottom_return':
        for row in left[-5:] + right[:5]:
            row.update(y1=190.0, y2=200.0)
            if bad == 'corner':
                row.update(x1=0.0, x2=8.0)
            if bad == 'tall':
                row.update(y1=150.0)
    elif kind == 'behind_opponent':
        witness = part(4, 0, 130, 101, 'B')
        for row in witness:
            delta = np.clip(row['frame_id'] - 65, -5, 5)
            if bad == 'same_side':
                delta = -5
            row.update(x1=float(91 - delta), x2=float(111 - delta))
        other.append(witness)
        if bad == 'ambiguous':
            other.append([dict(r, track_id=5) for r in witness])
        if bad == 'missing':
            del witness[61:68]
    else:
        right = right[:25]
        for r in right:
            r.update(role='unknown', team=None)
        for z in (left[::-1], right):
            for i, r in enumerate(z[:10]):
                r.update(x1=0.0, x2=5.0 + min(i, 6))
        if bad == 'opposite':
            right[0].update(x1=395.0, x2=400.0)
        if bad == 'flat':
            for r in right[:10]:
                r.update(x2=5.0)
        if bad in ('no_vectors', 'no_witness', 'no_anchor'):
            left[-1].update(y1=90.0)
            right[0].update(y1=70.0)
            if bad != 'no_witness':
                witness = part(4, 0, 110, 101, 'B')
                for r in witness:
                    r.update(x1=0.0, x2=12.0, y1=60.0, y2=90.0 if r['frame_id'] > 60 else 80.0)
                other.append(witness)
    if bad == 'other_team':
        for r in right:
            r.update(team='B')
    if bad == 'keeper':
        for r in right:
            r.update(role='goalkeeper')
    if bad == 'competition':
        other.append(part(6, 72, 125, 105))
    if bad == 'past':
        for r in right:
            r.update(ts=r['ts'] - 0.8, frame_id=r['frame_id'] - 20)
    if bad == 'far':
        for r in right:
            r.update(foot_x=350.0)
    rows = frame(left, right, *other)
    ids = rows['track_id'].to_numpy()
    ts = rows['frame_id'].to_numpy()
    hidden = (ts == 59) | (ts == 70)
    if bad == 'occluded':
        hidden |= ids == 3
    rows = rows.with_columns(visibility=pl.Series(np.where(hidden, 'occluded', 'clean')))
    f, kit = appearance(rows, (ids == 4).astype(int))
    if bad in ('no_vectors', 'no_witness'):
        f.index[ids == 3] = -1
    if bad == 'no_anchor':
        f.index[ids == 2] = -1
    if bad == 'kit':
        kit[ids == 3] = 120
    if bad == 'reid':
        f, _ = appearance(rows, (ids == 3).astype(int))
    kit[hidden] = 230
    if bad == 'poison':
        f.vectors[hidden] = 0
    return rows, f, kit


def _run(venue, kind, bad=''):
    rows, f, kit = _scene(kind, bad)
    venue = replace(venue, frame_width=400, frame_height=200)
    if bad == 'bench':
        venue = replace(venue, bench=(8, 12, 10))
    contacts = [dict(reason='accepted', tracks=[3])] if bad == 'prior' else []
    registration = reg(weak=(64,) if bad == 'camera' else ())
    result, events = recover_contacts(rows, venue, f, kit, registration, [], contacts)
    reverse, log = recover_contacts(rows.reverse(), venue, f, kit, registration.reverse(), [], contacts)
    assert reverse.reverse().equals(result)
    assert log == events == json.loads(json.dumps(events, allow_nan=False))
    assert_intact(rows, result)
    return rows, result, [e for e in events if e['reason'] == 'accepted']


@pytest.mark.parametrize('kind', ['bottom_return', 'behind_opponent', 'edge_return'])
def test_unique_gap_with_no_appearance_from_contact(venue, kind):
    rows, after, accepted = _run(venue, kind, 'poison')
    assert len(accepted) == 1 and accepted[0]['mode'] == kind
    assert accepted[0]['edges'][0]['frames'] == [59, 70]
    assert set(after['track_id']) == set(rows['track_id']) - {3}
    assert set(after.filter(pl.col('track_id') == 2)['team']) == {'A'}
    assert accepted[0]['appearance']['shirt'] == 0


@pytest.mark.parametrize('kind', ['bottom_return', 'behind_opponent', 'edge_return'])
@pytest.mark.parametrize(
    'bad', ['camera', 'bench', 'prior', 'kit', 'reid', 'other_team', 'keeper', 'competition', 'far', 'past', 'occluded']
)
def test_no_gap_repair_without_independent_support(venue, kind, bad):
    rows, after, accepted = _run(venue, kind, bad)
    assert not accepted and after.equals(rows)


@pytest.mark.parametrize(
    'kind,bad',
    [
        ('bottom_return', 'corner'),
        ('bottom_return', 'tall'),
        ('edge_return', 'opposite'),
        ('edge_return', 'flat'),
        ('edge_return', 'no_witness'),
        ('behind_opponent', 'same_side'),
        ('behind_opponent', 'ambiguous'),
        ('behind_opponent', 'missing'),
    ],
)
def test_cropped_or_ambiguous_evidence_is_insufficient(venue, kind, bad):
    rows, after, accepted = _run(venue, kind, bad)
    assert not accepted and after.equals(rows)


def test_absent_reid_for_return_requires_continuous_witness(venue):
    _, _, accepted = _run(venue, 'edge_return', 'no_vectors')
    assert len(accepted) == 1
    assert accepted[0]['witness'] == 4 and accepted[0]['appearance']['cosine'] is None


def test_protected_prefix_is_immutable():
    v = SimpleNamespace(
        seq={2: np.arange(5)}, frame=np.arange(5), team=np.array(['A'] * 5), role=np.array(['player'] * 5)
    )
    motion = [dict(root=2, reason='accepted', edges=[{'frames': [0, 1]}], feet=[{'frame': 2}])]
    plan = _Plan({})
    plan.path(2, 'A', 'player', np.arange(4))
    assert _unchanged_prefix(v, plan, motion, set()) == {2}
    assert not _unchanged_prefix(v, plan, motion, {2})
    plan.estimates[1] = [0, 0]
    assert not _unchanged_prefix(v, plan, motion, set())
    plan.estimates.clear()
    plan.path(2, 'A', 'player', np.array([0, 1, 3]))
    assert not _unchanged_prefix(v, plan, motion, set())


def test_new_suffix_id_cannot_be_a_raw_or_existing_track(venue):
    rows = frame(part(2, 0, 35, 100), part(4, 0, 35, 150))
    f, kit = appearance(rows, np.zeros(len(rows), int))
    v = _Court(rows, replace(venue, frame_width=400, frame_height=200), f, kit, reg(), [])
    for new_id in (3, 4, 5):
        plan = _Plan(dict(mode='multi_split', edges=[], feet=[], ignored=[]))
        plan.path(2, 'A', 'player', v.seq[2][:14])
        plan.path(new_id, 'A', 'player', v.seq[2][14:])
        reason = _check(v, plan, [], set())
        if new_id < 5:
            assert reason == 'invalid_split'
        else:
            assert reason is None
            out = _publish(v, [plan])
            assert_intact(rows, out)
            assert set(out['track_id']) == {2, 4, 5}
