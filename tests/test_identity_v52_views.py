"""One physical keeper, several simultaneous views. Synthetic detections only."""

import json
from dataclasses import replace

import polars as pl
import pytest

from aifootball.perception.keeper_sequences import repair_keeper_sequences
from aifootball.perception.motion_repair import mark_interpolated
from aifootball.state.project import exclude_duplicates
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import audit_steps
from test_identity_v38 import frame
from test_identity_v43 import reg
from test_identity_v44 import appearance, part

tid, fid = pl.col('track_id'), pl.col('frame_id')


@pytest.fixture
def court(venue):
    return replace(venue, frame_width=400, frame_height=200)


def _views(*, cropped=False):
    # Frames 10–14 have two detections each. The keeper label moves to
    # track 2, returns to 1 for a frame, then moves back to track 2.
    rows = frame(part(1, 0, 15, 44), part(2, 10, 36, 44), part(3, 0, 36, 240, 'B'))
    contact = fid.is_between(10, 14) & (tid != 3)
    redundant = contact & (((tid == 1) & (fid != 12)) | ((tid == 2) & (fid == 12)))
    short = contact & ~redundant & pl.lit(cropped)
    bottom = pl.when(short).then(pl.lit(80, dtype=pl.Float32)).otherwise('y2')
    rows = rows.with_columns(
        team=pl.when(redundant).then(None).otherwise('team'),
        role=pl.when(redundant).then(pl.lit('unknown')).otherwise(pl.lit('goalkeeper')),
        visibility=pl.when(contact).then(pl.lit('occluded')).otherwise('visibility'),
        y2=bottom,
        foot_y=bottom,
        in_pitch=~short,
    )
    features, kit = appearance(rows, (rows['track_id'] == 3).to_numpy().astype(int))
    return dict(rows=rows, features=features, kit=kit, registration=reg(), motion=[], contacts=[])


def _alter(scene, mask, **changes):
    rows = scene['rows']
    scene['rows'] = rows.with_columns(
        **{
            key: pl.when(mask).then(pl.lit(value, dtype=rows.schema[key])).otherwise(key)
            for key, value in changes.items()
        }
    )


@pytest.mark.parametrize('cropped', [False, True])
def test_alternating_views_keep_one_keeper_per_team_and_auditable_source_rows(court, cropped):
    scene = _views(cropped=cropped)
    src = scene['rows']
    out, journal = repair_keeper_sequences(venue=court, **scene)
    (event,) = [item for item in journal if item['reason'] == 'accepted']
    assert event['mode'] == 'nested_views' and event['reason'] == 'accepted', event
    assert event['witnesses'] == [1, 2]
    assert event['min_coverage'] == 1.0
    assert sorted(f for _, f in event['ignored']) == list(range(10, 15))
    assert json.loads(json.dumps(journal, allow_nan=False)) == journal
    measured = ['frame_id', 'ts', 'raw_track_id', '_sample', 'x1', 'x2', 'y1', 'y2', 'conf']
    assert src.select(measured).equals(out.select(measured))
    assert src.filter(tid == 3).equals(out.filter(tid == 3))
    assert out.select('fragment_id', 'track_id', 'raw_track_id').unique().height == out['fragment_id'].n_unique()
    assert not out.select('track_id', 'frame_id').is_duplicated().any()
    live = exclude_duplicates(out, event['ignored'])
    assert live.group_by('track_id', 'team', 'role').len().sort('track_id').rows() == [
        (1, 'A', 'goalkeeper', 36),
        (3, 'B', 'goalkeeper', 36),
    ]
    assert live['in_pitch'].all()
    assert set(live['foot_y']) == {100.0}
    assert [edge['frames'] for edge in event['edges']] == (
        [[i, i + 1] for i in range(9, 15)] if cropped else [[9, 10], [11, 12], [12, 13]]
    )
    feet = [[e['owner'], e['frame'], *e['after']] for e in event['feet']]
    assert feet == ([[1, f, 44.0, 100.0] for f in range(10, 15)] if cropped else [])
    state = project_tracks(live, court, exclusive_keepers=True)
    state = mark_interpolated(state, live, feet)
    assert state.filter(pl.col('interpolated')).height == len(feet)
    assert not state.select('team', 'frame_id').is_duplicated().any()
    audit = audit_steps(state, court.max_physical_speed)
    assert not audit.invalid and not audit.jumps
    reversed_scene = dict(scene, rows=src.reverse(), registration=scene['registration'].reverse())
    other, log = repair_keeper_sequences(venue=court, **reversed_scene)
    assert other.reverse().equals(out) and log == journal
    again, _ = repair_keeper_sequences(venue=court, **dict(scene, rows=out))
    assert again.equals(out)


@pytest.mark.parametrize(
    'bad',
    [
        'team',
        'label',
        'clean',
        'part',
        'clock',
        'missing',
        'conflict',
        'overlap',
        'occupied',
        'speed',
        'camera',
        'shift',
        'bench',
        'motion',
        'contact',
        'ignored',
        'move',
        'late_jump',
        'head_jump',
        'unbracketed',
    ],
)
def test_incomplete_or_unsafe_views_leave_the_whole_group_untouched(court, bad):
    scene = _views(cropped=bad in ('head_jump', 'unbracketed'))
    duplicate = (tid == 1) & (fid == 13)
    if bad == 'team':
        _alter(scene, (tid == 2) & (fid >= 20), team='B')
    elif bad == 'label':
        _alter(scene, duplicate, team='A')
    elif bad == 'clean':
        _alter(scene, duplicate, visibility='clean')
    elif bad == 'part':
        _alter(scene, duplicate, x1=44, x2=64)
    elif bad == 'clock':
        _alter(scene, duplicate, ts=0.525)
    elif bad == 'missing':
        scene['rows'] = scene['rows'].filter(~((tid == 2) & (fid == 13)))
    elif bad == 'conflict':
        _alter(scene, (tid == 3) & (fid == 13), team='A')
    elif bad == 'overlap':
        _alter(scene, duplicate, role='goalkeeper', team='A')
    elif bad == 'occupied':
        _alter(scene, (tid == 3) & (fid == 30), team='A')
    elif bad == 'speed':
        _alter(scene, (tid == 1) & (fid < 10), foot_x=180)
    elif bad == 'camera':
        scene['registration'] = reg(weak=[12])
    elif bad == 'shift':
        scene['registration'] = reg(shift=100)
    elif bad == 'bench':
        court = replace(court, bench=(3, 7, 10))
    elif bad == 'motion':
        scene['motion'] = [dict(root=2, edges=[])]
    elif bad == 'contact':
        scene['contacts'] = [dict(reason='accepted', tracks=[1])]
    elif bad == 'ignored':
        scene['contacts'] = [dict(reason='accepted', ignored=[[2, 14]])]
    elif bad == 'move':
        scene['contacts'] = [dict(reason='accepted', moves=[dict(owner=7, source=1)])]
    elif bad == 'late_jump':
        _alter(scene, (tid == 2) & (fid >= 25), foot_x=220)
    elif bad == 'head_jump':
        _alter(scene, (tid != 3) & (fid == 11), x1=75, x2=95)
    else:
        scene['rows'] = scene['rows'].filter((tid == 3) | (fid < 15))
    out, events = repair_keeper_sequences(venue=court, **scene)
    assert out.equals(scene['rows'])
    assert all(e['reason'] != 'accepted' and not e['ignored'] for e in events)
    json.dumps(events, allow_nan=False)


def _ground_contact():
    # Physical positions of the keeper, seated opponent and standing opponent
    # are independent of their changing tracker IDs.
    rows = frame(
        part(1, 0, 15, 44),
        part(1, 18, 33, 56),
        part(1, 34, 60, 82),
        part(2, 0, 18, 56, 'B'),
        part(2, 18, 40, 44, 'B'),
        part(2, 40, 64, 56, 'B'),
        part(3, 0, 64, 82, 'B'),
        part(4, 46, 64, 44),
    )
    hidden = (tid == 1) & (fid >= 46)
    shared = (tid == 2) & fid.is_between(18, 21)
    overlap = tid.is_in([1, 3]) & fid.is_between(34, 59)
    rows = rows.with_columns(
        team=pl.when(hidden).then(None).otherwise('team'),
        role=pl.when(hidden).then(pl.lit('unknown')).when(tid == 4).then(pl.lit('goalkeeper')).otherwise('role'),
        visibility=pl.when(overlap | fid.is_between(18, 21)).then(pl.lit('occluded')).otherwise('visibility'),
        x2=pl.when(shared).then(pl.lit(66, dtype=pl.Float32)).otherwise('x2'),
        y2=pl.when(overlap & (tid == 3)).then(pl.lit(120, dtype=pl.Float32)).otherwise('y2'),
    )
    features, kit = appearance(rows, rows['foot_x'].replace_strict({44: 0, 56: 1, 82: 2}).to_numpy().astype(int))
    return dict(rows=rows, features=features, kit=kit, registration=reg(), motion=[], contacts=[])


def _scramble(court, scene):
    from aifootball.perception.keeper_crossings import _publish, _validate
    from aifootball.perception.keeper_repair import _Court
    from aifootball.perception.keeper_scramble import scramble
    from aifootball.perception.keeper_sequences import _event

    rows = scene['rows'].with_row_index('_position').sort('ts', 'frame_id', 'track_id')
    view = _Court(rows, court, scene['features'], scene['kit'], scene['registration'], scene['motion'])
    plan = _event('scramble', 1)
    reason = scramble(view, 1, plan) or _validate(view, plan)
    if reason:
        plan.event['reason'] = reason
        return scene['rows'], plan.event
    out = _publish(view, [plan]).sort('_position').drop('_position')
    return out, plan.event


def test_ground_contact_recovers_three_separate_paths(court):
    scene = _ground_contact()
    out, event = _scramble(court, scene)
    assert event['reason'] == 'accepted', event
    assert event['cuts'] == [18, 34, 40, 46]
    assert event['tracks'] == [1, 2, 3, 4]
    assert len(event['ignored']) == 26
    assert len(out) == len(scene['rows'])
    live = exclude_duplicates(out, event['ignored'])
    for k, team, role, x in [(1, 'A', 'goalkeeper', 44), (2, 'B', 'player', 56), (3, 'B', 'player', 82)]:
        path = live.filter(tid == k)
        assert path.select('team', 'role', 'foot_x').unique().rows() == [(team, role, float(x))]
        assert path['frame_id'].n_unique() == len(path)
    state = project_tracks(live, court, exclusive_keepers=True)
    audit = audit_steps(state, court.max_physical_speed)
    assert not audit.invalid and not audit.jumps
    for k in (1, 2, 3):
        assert state.filter(tid == k)['frame_id'].sort().to_list() == list(range(64))
    reversed_scene = dict(scene, rows=scene['rows'].reverse(), registration=scene['registration'].reverse())
    other, log = _scramble(court, reversed_scene)
    assert other.reverse().equals(out) and log == event
    json.dumps(event, allow_nan=False)


@pytest.mark.parametrize(
    'bad,reason',
    [
        ('keeper', 'no_keeper_exit'),
        ('appearance', 'appearance'),
        ('team', 'mixed_opponent'),
        ('moving', 'moving_field'),
        ('moving_exit', 'moving_exit'),
        ('missing', 'unverified_duplicate'),
        ('clean', 'unverified_duplicate'),
        ('clock', 'unverified_duplicate'),
        ('camera', 'camera'),
        ('locked', 'protected'),
        ('speed', 'speed'),
    ],
)
def test_ground_contact_needs_every_participant_and_safe_exits(court, bad, reason):
    scene = _ground_contact()
    if bad == 'keeper':
        _alter(scene, tid == 4, role='player')
    elif bad == 'appearance':
        scene['kit'][(scene['rows']['track_id'] == 4).to_numpy()] += 70
    elif bad == 'team':
        _alter(scene, (tid == 3) & (fid == 6), team='A')
    elif bad == 'moving':
        _alter(scene, (tid == 1) & (fid == 25), foot_x=74)
    elif bad == 'moving_exit':
        _alter(scene, (tid == 2) & (fid == 53), foot_x=63)
    elif bad == 'missing':
        _alter(scene, (tid == 3) & (fid == 50), x1=60, x2=80)
    elif bad == 'clean':
        _alter(scene, (tid == 3) & (fid == 50), visibility='clean')
    elif bad == 'clock':
        _alter(scene, (tid == 3) & (fid == 50), ts=2.001)
    elif bad == 'camera':
        scene['registration'] = reg(weak=[16])
    elif bad == 'locked':
        scene['motion'] = [dict(root=3, edges=[])]
    else:
        _alter(scene, tid == 4, foot_x=200)
    _, event = _scramble(court, scene)
    assert event['reason'] == reason
    assert event['ignored'] == []
