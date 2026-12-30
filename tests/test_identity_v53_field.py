"""Reciprocal outfield ownership on synthetic detections, independent of the match archives."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception import field_exchanges as field
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import audit_steps
from test_identity_v38 import frame
from test_identity_v43 import reg
from test_identity_v44 import appearance, assert_intact, part


def scene(*, failure=None):
    rows = frame(
        part(2, 0, 66, 50),
        part(3, 0, 30, 55, 'B'),
        part(4, 32, 66, 55),
        part(5, 0, 76, 150),
        part(6, 0, 76, 180, 'B'),
    )
    t = rows['frame_id'].to_numpy()
    k = rows['track_id'].to_numpy()
    person = ((k == 3) | (k == 6) | ((k == 2) & (t >= 32))).astype(int)
    if failure == 'no_switch':
        person[k == 2] = 0
    if failure == 'rival_exit':
        person[k == 4] = 1
    f, kit = appearance(rows, person)
    if failure == 'uninformative':
        kit[:] = 0
    if failure == 'same_reid':
        f, _ = appearance(rows, np.ones(len(rows), int))
    if failure == 'occluded':
        rows = rows.with_columns(
            visibility=pl.when(pl.col('track_id') == 4).then(pl.lit('occluded')).otherwise('visibility')
        )
    if failure == 'keeper':
        rows = rows.with_columns(role=pl.when(pl.col('track_id') == 4).then(pl.lit('goalkeeper')).otherwise('role'))
    if failure == 'speed':
        rows = rows.with_columns(
            foot_x=pl.when(pl.col('track_id') == 4).then(pl.lit(85, dtype=pl.Float32)).otherwise('foot_x')
        )
    return rows, f, kit


def run(rows, venue, f, k, *, motion=(), contacts=(), bad_registration=False):
    v = replace(venue, frame_width=400, frame_height=200)
    r = reg(weak=(32,)) if bad_registration else reg()
    result, events = field.repair_field_exchanges(rows, v, f, k, r, motion, contacts)
    reverse, log = field.repair_field_exchanges(rows.reverse(), v, f, k, r.reverse(), motion, contacts)
    assert reverse.reverse().equals(result)
    assert log == events == json.loads(json.dumps(events, allow_nan=False))
    assert_intact(rows, result)
    audit = audit_steps(project_tracks(result, v), v.max_physical_speed)
    assert not audit.invalid and not audit.jumps
    return result, events


def test_relay_uses_both_exits_and_keeps_each_measurement_once(venue):
    rows, f, kit = scene()
    fixed, log = run(rows, venue, f, kit)
    accepted = [e for e in log if e['reason'] == 'accepted']
    assert len(accepted) == 1, log
    event = accepted[0]
    assert event['mode'] == 'field_relay' and event['cut'] == 32
    assert {tuple(e['frames']) for e in event['edges']} == {(29, 32), (31, 32)}
    assert event['bridge'] == [3, 4]
    expected = rows['track_id'].to_numpy().copy()
    expected[(expected == 2) & (rows['frame_id'].to_numpy() >= 32)] = 3
    expected[expected == 4] = 2
    assert np.array_equal(fixed['track_id'], expected)
    assert set(fixed.filter(pl.col('track_id') == 3)['team']) == {'B'}
    assert run(fixed, venue, f, kit)[0].equals(fixed)


@pytest.mark.parametrize(
    'bad',
    [
        'no_switch',
        'rival_exit',
        'uninformative',
        'same_reid',
        'occluded',
        'keeper',
        'speed',
        'protected',
        'motion',
        'camera',
    ],
)
def test_unsafe_relay_never_changes_one_half(venue, bad):
    rows, f, kit = scene(failure=bad)
    contacts = [dict(reason='accepted', tracks=[4])] if bad == 'protected' else []
    motion = [dict(root=3, tracks=[3, 9], edges=[dict(target=9)])] if bad == 'motion' else []
    fixed, log = run(rows, venue, f, kit, contacts=contacts, motion=motion, bad_registration=bad == 'camera')
    assert all(e['reason'] != 'accepted' for e in log)
    assert fixed.equals(rows)


def test_no_features_or_registration_no_repair(venue):
    rows, f, kit = scene()
    v = replace(venue, frame_height=200, frame_width=400)
    for args in [(None, kit, reg()), (f, None, reg()), (f, kit, None)]:
        result, log = field.repair_field_exchanges(rows, v, *args, [], [])
        assert result.equals(rows) and log == []


@pytest.mark.parametrize('bad', [None, 'late', 'contradiction', 'mixed', 'no_return'])
def test_second_exchange_is_local_and_ends_on_both_paths(bad):
    from types import SimpleNamespace

    y = np.arange(70)
    x = np.arange(70, 140)
    x = x[~np.isin(x, [104, 105, 106, 107])]
    t = np.tile(np.arange(70), 2)
    scores = np.ones(140)
    scores[70:] = -1
    scores[30:38] = -1
    scores[100:104] = 0.05
    clean = np.ones(140, bool)
    if bad == 'late':
        t = t + (t >= 20) * 60
    elif bad == 'contradiction':
        scores[102] = -0.6
    elif bad == 'mixed':
        clean[30:38] = False
    elif bad == 'no_return':
        scores[38:41] = -0.7
    v = SimpleNamespace(ts=t * 0.04, frame=t, box=np.tile([0.0, 0.0, 20.0, 60.0], (140, 1)), clean=clean)
    expected = None if bad else (30, 38)
    assert field._return_interval(v, scores, x, y, 10, 1) == expected


def test_overlapping_proposals_cannot_publish_half_a_swap(venue, monkeypatch):
    rows, f, kit = scene()
    original = field._relay

    def conflict(view, scores):
        yield from original(view, scores)
        yield from original(view, scores)

    monkeypatch.setattr(field, '_relay', conflict)
    fixed, log = run(rows, venue, f, kit)
    assert fixed.equals(rows) and [e['reason'] for e in log] == ['ambiguous', 'ambiguous']


def test_mixed_kit_hypothesis_always_requires_reid(venue, monkeypatch):
    rows, f, kit = scene(failure='same_reid')
    # Two homogeneous labels conceal opposite jerseys. The kinematic
    # proposer alone must not overrule the identical embeddings.
    rows = rows.with_columns(
        track_id=pl.when(pl.col('track_id') == 4).then(pl.lit(3, dtype=pl.Int32)).otherwise('track_id')
    )
    rows = rows.with_columns(team=pl.when(pl.col('track_id') == 3).then(pl.lit('A')).otherwise('team'))
    monkeypatch.setattr(field, 'teammate_candidates', lambda *_: [dict(first=2, second=3, frame=32, evidence={})])
    fixed, log = run(rows, venue, f, kit)
    assert fixed.equals(rows)
    assert any(q['reason'] == 'reid' for q in log)


def test_use_first_uncertain_crop_after_a_gap():
    from types import SimpleNamespace

    x = np.array([0, 1, 2, 3, 4, 5])
    y = np.array([6, 7, 8, 9])
    frames = np.array([1, 2, 3, 5, 6, 7, 1, 2, 7, 8])
    boxes = np.tile([0.0, 0.0, 20.0, 60.0], (len(frames), 1))
    v = SimpleNamespace(
        ts=frames * 0.04,
        limit=1.0,
        frame=frames,
        box=boxes,
        clean=np.zeros(len(frames), bool),
        xy=np.zeros((len(frames), 2)),
        camera=SimpleNamespace(heads=lambda f, b: b[:, :2]),
    )
    scores = np.array([0.6, 0.6, 0.6, 0.18, -0.4, -0.6, -0.6, -0.6, 0.6, 0.6])
    assert field._cut(v, scores, x, y, 0.12, 1) == 6
    v.xy[3:6, 0] = 0.5
    assert field._cut(v, scores, x, y, 0.12, 1) == 5
    v.clean[3] = True
    assert field._cut(v, scores, x, y, 0.12, 1) == 6


@pytest.mark.parametrize('bad', [None, 'team', 'partial', 'before'])
def test_successive_contacts_require_entire_middle_path(bad):
    from types import SimpleNamespace

    v = SimpleNamespace(seq={6: np.array([4, 5])})
    a, b = field._event('field_relay', 1), field._event('field_relay', 3)
    a.event.update(bridge=[2, 6], tracks=[1, 2, 6], cut=4, votes=[])
    b.event.update(bridge=[6, 7], tracks=[3, 6, 7], cut=3 if bad == 'before' else 7, votes=[])
    a.path(1, 'A', 'player', np.array([0, 1, 4, 5]))
    a.path(2, 'B', 'player', np.array([2, 3]))
    b.path(6, 'B' if bad == 'team' else 'A', 'player', np.array([5, 9] if bad == 'partial' else [4, 5, 9]))
    b.path(3, 'B', 'player', np.array([6, 7, 8]))
    plan = field._chain(v, a, b)
    if bad:
        assert plan is None
    else:
        assert set(plan.routes) == {1, 2, 3}
        assert plan.routes[1][2].tolist() == [0, 1, 4, 5, 9]
        assert sorted(i for _, _, q in plan.routes.values() for i in q) == list(range(10))


@pytest.mark.parametrize('bad', [None, 'no_flip', 'unchanged', 'too_short'])
def test_terminal_contact_requires_a_second_signal(venue, bad):
    count = 36 if bad == 'too_short' else 43
    rows = frame(part(2, 0, count, 50), part(3, 0, count, 51, 'B'), part(5, 0, 76, 150), part(6, 0, 76, 180, 'B'))
    t, k = rows['frame_id'].to_numpy(), rows['track_id'].to_numpy()
    turn = (t >= 32) & (k <= 3)
    player = (k == 3) | (k == 6)
    person = player ^ turn
    dy = pl.Series(np.where(player if bad == 'no_flip' else person, 7, 0))
    rows = rows.with_columns(
        y1=(pl.col('y1') + dy).cast(pl.Float32),
        y2=(pl.col('y2') + dy).cast(pl.Float32),
        visibility=pl.Series(np.where(turn, 'occluded', 'clean')),
    )
    f, kit = appearance(rows, (player if bad == 'unchanged' else person).astype(int))
    from aifootball.perception.keeper_repair import _Court

    v = _Court(rows, replace(venue, frame_width=400, frame_height=200), f, kit, reg(), [])
    plans = list(field._terminal(v, field._votes(v), 2, 3, 1.26))
    if bad:
        assert not plans
    else:
        [(plan, reason)] = plans
        assert reason is None and plan.event['cut'] == 32
        assert field._validate(v, plan) is None
