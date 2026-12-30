"""Synthetic keeper and outfield routes around contacts, with raw tracker witnesses."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.keeper_sequences import repair_keeper_sequences
from aifootball.state.project import exclude_duplicates
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import audit_steps
from test_identity_v38 import frame
from test_identity_v43 import reg
from test_identity_v44 import appearance, part


def _piece(t, start, end, *, keeper=False, rival=False):
    rows = part(t, start, end, 50, team='B' if rival else 'A')
    for row in rows:
        row.update(role='goalkeeper' if keeper else 'player')
    return rows


def _set(rows, mask, **values):
    return rows.with_columns(
        **{
            key: pl.when(pl.Series(mask)).then(pl.lit(value, dtype=rows.schema[key])).otherwise(key)
            for key, value in values.items()
        }
    )


def _run(venue, rows, person, mode, *, motion=(), contacts=(), bad=False):
    court = replace(venue, frame_width=400, frame_height=200)
    f, k = appearance(rows, person.astype(int))

    def process(q, cam):
        return repair_keeper_sequences(q, court, f, k, cam, motion, contacts)

    result, events = process(rows, reg())
    assert events == json.loads(json.dumps(events, allow_nan=False))
    reverse, journal = process(rows.reverse(), reg().reverse())
    assert result.equals(reverse.reverse()) and journal == events
    good = [e for e in events if e['reason'] == 'accepted']
    if bad:
        assert not good and result.equals(rows)
        return
    assert [e['mode'] for e in good] == [mode], events
    assert result.select('_sample', 'frame_id', 'raw_track_id', 'ts').equals(
        rows.select('_sample', 'frame_id', 'raw_track_id', 'ts')
    )
    assert process(result, reg())[0].equals(result)
    assert not result.select('track_id', 'frame_id').is_duplicated().any()
    live = exclude_duplicates(result, good[0]['ignored']) if good[0]['ignored'] else result
    assert live.group_by('track_id').agg(pl.col('role').n_unique())['role'].max() == 1
    state = project_tracks(live, court, exclusive_keepers=True)
    audit = audit_steps(state, court.max_physical_speed)
    assert not audit.invalid and not audit.jumps
    return live, good[0]


@pytest.mark.parametrize('bad', [None, 'prior_feet', 'after', 'same_kit', 'contact', 'different_view'])
def test_preserve_measured_motion_before_later_exchange(venue, bad):
    rows = frame(
        _piece(1, 0, 20, keeper=True),
        _piece(1, 20, 75, rival=True),
        _piece(2, 0, 23, rival=True),
        _piece(2, 30, 51, rival=True),
        _piece(3, 46, 47, keeper=True),
        _piece(3, 52, 75, keeper=True),
    )
    t, x = rows['track_id'].to_numpy(), rows['frame_id'].to_numpy()
    person = ((t == 1) & (x >= 30)) | ((t == 2) & (x < 30))
    if bad == 'same_kit':
        person[:] = False
    if bad == 'different_view':
        rows = _set(rows, (t == 3) & (x == 46), x1=150, x2=170)
    end = 32 if bad == 'after' else 24
    motion = [
        dict(
            root=1,
            tracks=[1, 4],
            edges=[dict(target=4, frames=[14, end])],
            method='measured',
            feet=[[12]] if bad == 'prior_feet' else [],
        )
    ]
    contacts = [dict(reason='accepted', tracks=[1])] if bad == 'contact' else []
    result = _run(venue, rows, person, 'late_exchange', motion=motion, contacts=contacts, bad=bool(bad))
    if result:
        live, event = result
        assert event['preserved_through'] == 24 and event['cut'] == 30 and len(event['ignored']) == 1
        assert np.array_equal(live['track_id'].to_numpy(), 1 + person[live['_sample'].to_numpy()])


@pytest.mark.parametrize('bad', [None, 'source', 'clean', 'appearance', 'wrong_raw'])
def test_hidden_field_prefix_on_returning_keeper(venue, bad):
    rows = frame(
        _piece(1, 0, 25, keeper=True),
        _piece(2, 0, 21, rival=True),
        _piece(2, 25, 50, rival=True),
        _piece(3, 21, 22, rival=True),
        _piece(3, 25, 50, keeper=True),
    )
    t, x = rows['track_id'].to_numpy(), rows['frame_id'].to_numpy()
    prefix = (t == 3) & (x == 21)
    if bad != 'clean':
        rows = _set(rows, prefix, visibility='occluded')
    if bad != 'source':
        rows = _set(rows, (t == 2) & (x >= 25), raw_track_id=1)
    if bad != 'wrong_raw':
        rows = _set(rows, t == 3, raw_track_id=2)
    person = (t == 2) | prefix
    if bad == 'appearance':
        person |= t == 3
    result = _run(venue, rows, person, 'reciprocal', bad=bool(bad))
    if result:
        live, event = result
        assert event['cut'] == 25
        assert np.array_equal(live['track_id'].to_numpy(), 1 + person)


@pytest.mark.parametrize('bad', [None, 'missing', 'conflict', 'interior'])
def test_wide_duplicate_needs_two_complete_witnesses(venue, bad):
    rows = frame(_piece(1, 0, 25, keeper=True), _piece(2, 0, 50), _piece(3, 22, 50, keeper=True))
    t, x = rows['track_id'].to_numpy(), rows['frame_id'].to_numpy()
    tail = (t == 1) & (x >= 20)
    rows = _set(rows, tail, visibility='occluded', role='unknown', team=None, in_pitch=bad == 'interior')
    if bad == 'missing':
        rows = _set(rows, (t == 2) & (x == 21), x1=160, x2=180)
    if bad == 'conflict':
        rows = _set(rows, t == 3, team='B')
    result = _run(venue, rows, t == 2, 'wide_view', bad=bool(bad))
    if result:
        _, event = result
        assert [e['frame'] for e in event['feet']] == [20, 21]
        assert [f for _, f in event['ignored']] == [22, 23, 24]


def test_role_flicker_alone_cannot_remove_a_player(venue):
    rows = frame(_piece(1, 0, 20, keeper=True), _piece(1, 20, 21), _piece(1, 21, 45, keeper=True), _piece(2, 0, 45))
    _run(venue, rows, rows['track_id'].to_numpy(), 'field_shadow', bad=True)


@pytest.mark.parametrize(
    'bad', [None, 'concurrent', 'different_team', 'no_reid', 'motion', 'registration', 'single_change', 'far']
)
def test_clean_keepers_alternating_between_frames(venue, bad):
    # Both automatic paths consist entirely of keeper observations.
    # Projecting them separately would create an unknown prediction
    # at each frame occupied by the other ID.
    rows = frame(
        _piece(1, 0, 20, keeper=True),
        _piece(2, 20, 24, keeper=True),
        _piece(1, 24, 26, keeper=True),
        _piece(2, 26, 60, keeper=True),
    )
    t = rows['track_id'].to_numpy()
    f = rows['frame_id'].to_numpy()
    person = np.ones(len(rows), int)
    motion = []
    if bad == 'concurrent':
        rows = _set(rows, f == 24, frame_id=23, ts=0.92)
    elif bad == 'different_team':
        rows = _set(rows, t == 2, team='B')
    elif bad == 'no_reid':
        person[t == 2] = 2
    elif bad == 'motion':
        motion = [dict(root=1, edges=[])]
    elif bad == 'registration':
        rows = _set(rows, f == 24, ts=0.961)
    elif bad == 'single_change':
        rows = _set(rows, (f == 24) | (f == 25), track_id=2, fragment_id=2, raw_track_id=2)
    elif bad == 'far':
        rows = _set(rows, t == 2, foot_x=56.0)
    result = _run(venue, rows, person, 'alternating', motion=motion, bad=bool(bad))
    if result:
        live, event = result
        assert event['cuts'] == [20, 24, 26] and not event['ignored']
        assert live['track_id'].unique().to_list() == [1]
        assert live['frame_id'].to_list() == list(range(60))
        assert not project_tracks(live, venue, exclusive_keepers=True)['interpolated'].any()


@pytest.mark.parametrize('bad', [None, 'two_exits', 'unchanged_pose', 'same_person', 'no_keeper', 'label_only'])
def test_height_drop_precedes_delayed_role_and_requires_both_routes(venue, bad):
    pieces = [_piece(3, 0, 40), _piece(3, 40, 65, keeper=True), _piece(3, 65, 67), _piece(4, 38, 72)]
    if bad != 'no_keeper':
        pieces.append(_piece(1, 0, 20, keeper=True))
    if bad == 'two_exits':
        pieces.append(_piece(6, 39, 68))
    rows = frame(*pieces)
    t, x = rows['track_id'].to_numpy(), rows['frame_id'].to_numpy()
    rows = _set(rows, (t == 3) & (((x >= 27) & (x <= 28)) | (x >= 65)), visibility='occluded')
    if bad != 'unchanged_pose':
        rows = _set(rows, (t == 3) & (x >= 28), y1=84.0)
    if bad == 'label_only':
        rows = _set(rows, (t == 3) & (x == 28), visibility='clean')
    person = (t == 1) | ((t == 3) & (x >= 28))
    if bad == 'same_person':
        person[:] = True
    result = _run(venue, rows, person, 'separation', bad=bool(bad))
    if result:
        live, event = result
        assert event['cut'] == 28
        assert np.array_equal(live['track_id'].to_numpy(), np.where(person, 1, 3))
