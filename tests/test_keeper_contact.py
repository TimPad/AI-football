"""One merged box, two independently verified exits, optional duplicate detections."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.association import Features
from aifootball.perception.camera_motion import static_registration
from aifootball.perception.keeper_contact import repair_keeper_contacts
from aifootball.perception.keeper_roles import resolve_goalkeepers
from aifootball.perception.kit_samples import SHAPE
from aifootball.perception.motion_repair import mark_interpolated
from aifootball.state.project import exclude_duplicates
from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import audit_steps
from test_identity_v38 import frame, segment
from test_identity_v43 import reg


@pytest.fixture
def court(venue):
    return replace(venue, frame_width=400, frame_height=200)


def _part(track, start, stop, x, width=20, confidence=0.9):
    rows = segment(track, start, stop)
    for row in rows:
        row.update(
            foot_x=float(x),
            x1=float(x - width / 2),
            x2=float(x + width / 2),
            conf=confidence,
            role='goalkeeper' if track == 1 else 'player',
        )
    return rows


def _scene(with_duplicate=False, ambiguous=False):
    # The same merged detector box temporarily covers both participants.
    # Their apparent colours in that period deliberately favour the wrong exit.
    shared = _part(1, 20, 45, 38, width=36)
    for row in shared:
        row.update(x1=12.0, x2=48.0)
    parts = [_part(1, 0, 20, 24), shared, _part(1, 45, 73, 38), _part(2, 0, 20, 38), _part(3, 49, 73, 24)]
    if with_duplicate:
        parts.extend([_part(2, 29, 31, 80, width=13, confidence=0.36), _part(4, 0, 73, 80)])
    if ambiguous:
        parts.append(_part(5, 49, 73, 24))
    rows = frame(*parts)
    time = rows['frame_id'].to_numpy()
    keys = rows['track_id'].to_numpy()
    duplicate = (keys == 2) & (time >= 20)
    rows = rows.with_columns(
        visibility=pl.when(pl.Series(duplicate)).then(pl.lit('occluded')).otherwise(pl.col('visibility'))
    )
    person = np.where(np.isin(keys, [3, 5]), 1, np.where((keys == 1) & (time >= 45), 2, keys))
    # Gaps in the mapping model suppression of earlier duplicate detections.
    samples = rows['_sample'].to_numpy() * 2 + 1
    rows = rows.with_columns(_sample=pl.Series(samples))
    vectors = np.eye(6, dtype=np.float32)
    index = np.full(2 * len(rows), -1)
    index[samples] = person
    kit = np.zeros((len(index), *SHAPE), np.float32)
    kit[samples, 1, :, 0] = person[:, None] * 50
    return rows, Features(vectors, index), kit


@pytest.mark.parametrize('duplicate', [False, True])
def test_shared_box_is_never_cloned_or_used_as_appearance(court, duplicate):
    rows, features, kit = _scene(duplicate)
    out, log = repair_keeper_contacts(rows, court, features, kit, reg(), [], [])
    again, events = repair_keeper_contacts(rows.reverse(), court, features, kit, reg().reverse(), [], [])
    assert out.equals(again) and events == log
    json.dumps(log, allow_nan=False)
    (event,) = log
    assert event['reason'] == 'accepted'
    assert event['tracks'] == [1, 2, 3]
    assert len(event['edges']) == 2 and all(0 < e['gap_s'] <= court.max_gap_s for e in event['edges'])
    assert len(event['feet']) > 0
    assert out.filter(pl.col('track_id') == 1)['role'].unique().to_list() == ['goalkeeper']
    assert out.filter(pl.col('track_id') == 2)['role'].unique().to_list() == ['player']
    assert set(out.filter(pl.col('raw_track_id') == 3)['track_id']) == {1}
    assert set(out.filter((pl.col('raw_track_id') == 1) & (pl.col('frame_id') >= 45))['track_id']) == {2}
    assert set(out.filter((pl.col('raw_track_id') == 1) & pl.col('frame_id').is_between(20, 44))['visibility']) == {
        'occluded'
    }
    assert not out.select('frame_id', 'track_id').is_duplicated().any()
    assert out['fragment_id'].n_unique() == out.select('track_id', 'fragment_id', 'raw_track_id').unique().height
    same = ['_sample', 'frame_id', 'ts', 'raw_track_id', 'x1', 'y1', 'x2', 'y2', 'conf', 'in_pitch']
    assert out.sort('_sample').select(same).equals(rows.sort('_sample').select(same))
    if duplicate:
        noise = out.filter(pl.col('role') == 'unknown')
        assert noise.height == 2 and noise['team'].null_count() == 2
        assert noise['track_id'].min() > rows['track_id'].max()
        assert noise.select('track_id', 'frame_id').to_numpy().tolist() == event['ignored']
        assert all(q['covered_by'] == 4 for q in event['duplicates'])
        assert not out.filter(pl.col('track_id') == 3).height
    else:
        assert not event['ignored']
    observed = exclude_duplicates(out, event['ignored'])
    assert observed.equals(out.filter(pl.col('role') != 'unknown'))
    estimates = [[e['owner'], e['frame'], *e['after']] for e in event['feet']]
    state = mark_interpolated(project_tracks(observed, court), observed, estimates)
    quality = audit_steps(state, court.max_physical_speed)
    assert not quality.jumps and not quality.invalid
    for tid in (1, 2):
        seq = state.filter(pl.col('track_id') == tid)
        assert seq['frame_id'].to_list() == list(range(73))
    assert state.filter((pl.col('track_id') == 1) & pl.col('frame_id').is_in([f[1] for f in estimates]))[
        'interpolated'
    ].all()


@pytest.mark.parametrize(
    'bad',
    [
        'camera',
        'bench',
        'gap',
        'duplicate',
        'weak',
        'other_team',
        'unknown',
        'reid',
        'kit',
        'ambiguous',
        'speed',
        'protected',
        'prior',
        'box',
        'outside',
    ],
)
def test_whole_contact_rejected_when_unproven(court, bad):
    rows, features, kit = _scene(True, bad == 'ambiguous')
    camera = reg()
    motion = []
    keepers = []
    if bad == 'camera':
        camera = reg(weak=[31])
    elif bad == 'bench':
        court = replace(court, bench=(1.0, 5.0, 10.0))
    elif bad == 'gap':
        court = replace(court, max_gap_s=0.4)
    elif bad == 'duplicate':
        rows = rows.with_columns(visibility=pl.lit('clean'))
    elif bad == 'weak':
        rows = rows.with_columns(conf=pl.lit(0.9))
    elif bad in ('other_team', 'unknown'):
        rows = rows.with_columns(
            team=pl.when(pl.col('track_id') == 3)
            .then(pl.lit('B' if bad == 'other_team' else None))
            .otherwise(pl.col('team'))
        )
    elif bad == 'reid':
        features = replace(features, index=np.full(len(features.index), -1))
    elif bad == 'kit':
        kit[:] = 0
    elif bad == 'speed':
        rows = rows.with_columns(foot_x=pl.when(pl.col('track_id') == 3).then(210.0).otherwise(pl.col('foot_x')))
    elif bad == 'protected':
        motion = [dict(root=3, tracks=[3], edges=[])]
    elif bad == 'prior':
        keepers = [dict(reason='accepted', moves=[dict(source=1, owner=4, last=30)])]
    elif bad == 'box':
        rows = rows.with_columns(x1=pl.col('x2') - 20.0)
    elif bad == 'outside':
        rows = rows.with_columns(in_pitch=pl.col('frame_id') != 31)
    out, log = repair_keeper_contacts(rows, court, features, kit, camera, motion, keepers)
    assert out.equals(rows)
    assert all(e['reason'] != 'accepted' for e in log)


def _hidden_scene():
    # Both automatic field tracks are B. A short common occlusion swaps them.
    # A raw continuation after the existing split proves the player's identity.
    parts = [
        _part(1, 0, 100, 12, 32),
        _part(1, 107, 133, 28, 32),
        _part(2, 60, 99, 28, 32),
        _part(2, 103, 226, 12, 32),
        _part(3, 133, 215, 28, 32),
    ]
    for period in range(6):
        begin = period * 750
        parts.extend(_part(t, begin, begin + 225, x) for t, x in [(4, 90), (5, 120), (6, 250), (7, 300)])
        if period in (1, 2, 4):
            parts.append(_part(10 + period, begin, begin + 150, 12))
    for part in parts:
        for r in part:
            tid = r['track_id']
            r.update(role='player' if tid < 10 else 'goalkeeper', team='B' if tid in (1, 2, 6, 7) else 'A')
    data = frame(*parts)
    tid = data['track_id'].to_numpy()
    f = data['frame_id'].to_numpy()
    hidden = (tid == 1) & (f >= 107)
    data = data.with_columns(
        raw_track_id=pl.when(pl.col('track_id') == 3).then(1).otherwise(pl.col('track_id')),
        visibility=pl.when(pl.Series(hidden)).then(pl.lit('occluded')).otherwise(pl.col('visibility')),
    )
    keeper = ((tid == 1) & (f < 100)) | ((tid == 2) & (f >= 103)) | (tid >= 10)
    # The covered interval is contaminated with the keeper's appearance.
    labels = np.where(keeper | hidden, 0, np.where(np.isin(tid, [6, 7]), 2, 1))
    colors = np.zeros((len(data), *SHAPE), np.float32)
    colors[:, :, :, 0] = 45 * labels[:, None, None]
    return data, Features(np.eye(3), labels), colors, static_registration(data)


def test_hidden_field_uses_external_votes_preserving_split_and_feet(court):
    rows, f, kit, camera = _hidden_scene()
    out, journal = repair_keeper_contacts(rows, court, f, kit, camera, [], [])
    again, log = repair_keeper_contacts(rows.reverse(), court, f, kit, camera.reverse(), [], [])
    assert again.equals(out) and log == journal
    (event,) = journal
    assert event['reason'] == 'accepted' and event['mode'] == 'hidden_field'
    assert event['tracks'] == [1, 2] and event['witness'] == 3
    assert event['field_votes'] == [4, 5]
    assert event['feet'] == event['ignored'] == []
    assert len(event['edges']) == 2 and max(event['alternative_m']) < 0.1
    assert set(out.filter(pl.col('track_id').is_in([1, 2]))['team']) == {'A'}
    assert out.filter(pl.col('track_id') == 3).equals(rows.filter(pl.col('track_id') == 3))
    invariant = ['_sample', 'frame_id', 'raw_track_id', 'foot_x', 'foot_y', 'visibility']
    assert out.sort('_sample').select(invariant).equals(rows.select(invariant))
    assert not out.select('track_id', 'frame_id').is_duplicated().any()
    assert out['fragment_id'].n_unique() == out.select('track_id', 'fragment_id', 'raw_track_id').unique().height
    decided, _ = resolve_goalkeepers(out, court, f, kit, camera, [])
    assert set(decided.filter(pl.col('track_id') == 2)['role']) == {'goalkeeper'}
    assert set(decided.filter(pl.col('track_id') == 1)['role']) == {'player'}


def test_two_independent_exchanges_allocate_distinct_fragments(court):
    rows, f, kit, _ = _hidden_scene()
    common = rows.filter(pl.col('track_id') > 3)
    copies = []
    for offset, start in [(20, 0), (30, 3750)]:
        copies.append(
            rows.filter(pl.col('track_id') <= 3).with_columns(
                pl.col('track_id', 'raw_track_id', 'fragment_id') + offset,
                pl.col('frame_id') + start,
                ts=(pl.col('frame_id') + start) * 0.04,
            )
        )
    rows = pl.concat([common, *copies]).sort('ts', 'track_id')
    ix = rows['_sample'].to_numpy()
    rows = rows.drop('_sample').with_row_index('_sample')
    f = replace(f, index=f.index[ix])
    out, journal = repair_keeper_contacts(rows, court, f, kit[ix], static_registration(rows), [], [])
    assert [e['tracks'] for e in journal if e['reason'] == 'accepted'] == [[21, 22], [31, 32]]
    assert out['fragment_id'].n_unique() == out.select('track_id', 'fragment_id', 'raw_track_id').unique().height
    assert out['fragment_id'].n_unique() == rows['fragment_id'].n_unique() + 4
    assert journal == json.loads(json.dumps(journal, allow_nan=False))


@pytest.mark.parametrize(
    'bad', ['raw', 'protected', 'keeper', 'camera', 'team', 'peer', 'head', 'kit', 'reid', 'speed', 'bench']
)
def test_hidden_player_without_independent_confirmation_is_not_exchanged(court, bad):
    rows, f, kit, camera = _hidden_scene()
    keepers, motion = [], []
    if bad == 'raw':
        rows = rows.with_columns(raw_track_id=pl.col('track_id'))
    elif bad == 'protected':
        motion = [dict(reason='edit', root=3, edges=[])]
    elif bad == 'keeper':
        rows = rows.filter(pl.col('track_id') < 10)
    elif bad == 'camera':
        camera = camera.with_columns(
            status=pl.when(pl.col('frame_id') == 120).then(pl.lit('weak')).otherwise(pl.col('status'))
        )
    elif bad == 'team':
        rows = rows.with_columns(team=pl.when(pl.col('track_id') == 3).then(pl.lit('B')).otherwise(pl.col('team')))
    elif bad == 'peer':
        rows = rows.with_columns(
            raw_track_id=pl.when(pl.col('track_id') == 5).then(4).otherwise(pl.col('raw_track_id'))
        )
    elif bad == 'head':
        rows = rows.with_columns(y1=pl.when(pl.col('frame_id') == 120).then(80.0).otherwise(pl.col('y1')))
    elif bad == 'kit':
        kit[:] = 0
    elif bad == 'reid':
        f.index[rows.filter(pl.col('track_id') == 3)['_sample'].to_numpy()] = -1
    elif bad == 'speed':
        rows = rows.with_columns(foot_x=pl.when(pl.col('frame_id') == 103).then(180.0).otherwise(pl.col('foot_x')))
    elif bad == 'bench':
        court = replace(court, bench=(1.0, 5.0, 10.0))
    out, journal = repair_keeper_contacts(rows, court, f, kit, camera, motion, keepers)
    assert out.equals(rows) and all(e['reason'] != 'accepted' for e in journal)
