"""Synthetic keeper exits with clean profiles and occluded observations."""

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
from test_identity_v44 import appearance, assert_intact, part
from test_identity_v51 import _set

tid, fid = pl.col('track_id'), pl.col('frame_id')


@pytest.fixture
def court(venue):
    return replace(venue, frame_width=400, frame_height=200)


def _scene(*pieces):
    rows = frame(*pieces)
    # Both people keep their physical positions throughout the scene.
    _, people = np.unique(rows['foot_x'].to_numpy(), return_inverse=True)
    features, kit = appearance(rows, people)
    kit[:, 1, :, 2] = people[:, None] * 35
    return dict(rows=rows, features=features, kit=kit, registration=reg(), motion=[], contacts=[])


def _accepted(court, scene, mode):
    out, log = repair_keeper_sequences(venue=court, **scene)
    (event,) = [e for e in log if e['reason'] == 'accepted']
    assert event['mode'] == mode
    assert_intact(scene['rows'], out)
    assert json.loads(json.dumps(log, allow_nan=False)) == log
    live = exclude_duplicates(out, event['ignored']) if event['ignored'] else out
    state = project_tracks(live, court, exclusive_keepers=True)
    audit = audit_steps(state, court.max_physical_speed)
    assert not audit.invalid and not audit.jumps
    assert not state.filter(pl.col('role') == 'goalkeeper').select('frame_id', 'team').is_duplicated().any()
    rev = dict(scene, rows=scene['rows'].reverse(), registration=scene['registration'].reverse())
    reverse, again = repair_keeper_sequences(venue=court, **rev)
    assert reverse.reverse().equals(out) and again == log
    repeated, _ = repair_keeper_sequences(venue=court, **dict(scene, rows=out))
    assert repeated.equals(out)
    return live, event


def _rejected(court, scene, mode):
    out, log = repair_keeper_sequences(venue=court, **scene)
    assert scene['rows'].equals(out)
    assert any(e['mode'] == mode for e in log)
    assert all(e['reason'] != 'accepted' and not e['ignored'] for e in log)


def _delayed(duplicate=False, prior=False, competing=False):
    # ID 1 is labelled a field player until frame 36. It already belongs
    # to the keeper once ID 2 returns from behind the player at frame 28.
    cut = 29 if duplicate else 28
    scene = _scene(
        part(1, 0, cut, 110),
        part(1, cut, 60, 98),
        part(2, 17 if prior else 0, 24, 98),
        part(2, 28, 60, 110),
        *([part(3, 0, 17, 98)] if prior else []),
        *([part(4, 0, 24, 98), part(4, 28, 60, 120)] if competing else []),
    )
    _set(scene, (tid == 1) & (fid < 36), role='player')
    _set(scene, fid.is_between(23, 30), visibility='occluded')
    if prior:
        _set(scene, tid == 3, role='goalkeeper', raw_track_id=2)
    return scene


@pytest.mark.parametrize('duplicate,prior', [(False, False), (True, True)])
def test_delayed_labels_follow_separation_and_preserve_the_prior_keeper(court, duplicate, prior):
    live, e = _accepted(court, _delayed(duplicate, prior), 'delayed_exchange')
    assert e['role_frame'] == 36 and e['cut'] == 28 + int(duplicate)
    assert [f for _, f in e['ignored']] == ([28] if duplicate else [])
    assert live.select('track_id', 'role', 'foot_x').unique().sort('track_id').rows() == [
        (1, 'player', 110.0),
        (3 if prior else 2, 'goalkeeper', 98.0),
    ]
    assert live.filter(tid == 1)['frame_id'].to_list() == list(range(60))


def test_delayed_duplicate_must_not_advance_the_cut_for_the_next_candidate(court):
    # ID 4 overlaps the first shared box but not the next one. Evaluating it
    # after advancing the cut for ID 2 would hide a competing continuation.
    scene = _delayed(duplicate=True, competing=True)
    _rejected(court, scene, 'delayed_exchange')


@pytest.mark.parametrize('bad', ['team', 'missed_contact', 'identical', 'camera', 'reserved', 'last_duplicate'])
def test_delayed_requires_two_exits_and_a_clear_margin(court, bad):
    scene = _delayed(duplicate=bad == 'last_duplicate')
    if bad == 'team':
        _set(scene, tid == 2, team='B')
    elif bad == 'missed_contact':
        _set(scene, fid == 28, visibility='clean')
    elif bad == 'identical':
        scene['kit'][:] = 0
    elif bad == 'camera':
        scene['registration'] = reg(weak=[25])
    elif bad == 'reserved':
        scene['contacts'] = [dict(reason='accepted', tracks=[2])]
    else:
        # The second path reappears as a duplicate exactly on the last row
        # of the first path. No next observation exists to identify a cut.
        scene['rows'] = scene['rows'].filter((tid != 1) | (fid <= 28))
        _set(scene, (tid == 1) & (fid == 28), role='goalkeeper')
    _rejected(court, scene, 'delayed_exchange')


def _crouching():
    # The first five boxes of keeper track 2 are the other player. The
    # original keeper ID returns on that player after a source-ID change.
    scene = _scene(part(1, 0, 28, 90), part(1, 43, 60, 130), part(2, 26, 31, 130), part(2, 31, 60, 90))
    _set(scene, (tid == 1) & (fid >= 24), role='player')
    _set(scene, (tid == 1) & (fid >= 43), raw_track_id=5, fragment_id=5)
    _set(scene, tid == 2, role='goalkeeper')
    _set(scene, fid.is_between(24, 30), visibility='occluded')
    return scene


def test_crouching_reconnects_both_physical_paths_at_their_own_cut(court):
    live, e = _accepted(court, _crouching(), 'crouching')
    assert (e['cut'], e['other_cut']) == (43, 31)
    assert [a['frames'] for a in e['edges']] == [[27, 31], [30, 43]]
    assert live.select('track_id', 'role', 'foot_x').unique().sort('track_id').rows() == [
        (1, 'goalkeeper', 90.0),
        (2, 'player', 130.0),
    ]


@pytest.mark.parametrize(
    'bad', ['team', 'clean', 'same_source', 'no_jump', 'similar_shorts', 'appearance', 'protected']
)
def test_crouching_rejects_unconfirmed_prefixes_or_returns(court, bad):
    scene = _crouching()
    if bad == 'team':
        _set(scene, tid == 2, team='B')
    elif bad == 'clean':
        _set(scene, (tid == 2) & (fid == 27), visibility='clean')
    elif bad == 'same_source':
        _set(scene, tid == 1, raw_track_id=1)
    elif bad == 'no_jump':
        _set(scene, (tid == 2) & (fid < 31), foot_x=90.0)
    elif bad == 'similar_shorts':
        scene['kit'][:, 1] = 0
    elif bad == 'appearance':
        scene['kit'][(scene['rows']['track_id'] == 2).to_numpy()] += 70
    else:
        scene['contacts'] = [dict(reason='accepted', moves=[dict(source=2, owner=5)])]
    _rejected(court, scene, 'crouching')


def _shadow(mode='internal'):
    # During an occlusion the keeper tracker repeats the field player's
    # box for three frames. The player may then continue on the stolen ID.
    pieces = [part(1, 0, 18, 90), part(1, 21, 24, 130)]
    if mode in ('internal', 'end', 'flicker'):
        pieces.append(part(2, 0, 60, 130))
        if mode != 'end':
            pieces.append(part(1, 27, 60, 90))
    else:
        pieces.extend([part(2, 0, 24, 130), part(3, 27, 60, 90), part(1, 24, 26 if mode == 'short' else 60, 130)])
        if mode == 'short':
            pieces.append(part(4, 26, 60, 130))
    scene = _scene(*pieces)
    _set(scene, (tid == 1) & (pl.col('foot_x') == 130), role='player')
    _set(scene, tid == 3, role='goalkeeper')
    _set(scene, tid == 4, raw_track_id=1)
    _set(scene, fid.is_between(21, 23), visibility='occluded')
    if mode == 'flicker':
        _set(scene, (tid == 1) & fid.is_between(8, 9), role='player', visibility='occluded')
        _set(scene, (tid == 1) & (fid >= 10), raw_track_id=5, fragment_id=5)
    return scene


@pytest.mark.parametrize('mode', ['internal', 'end', 'exchange', 'short', 'flicker'])
def test_shadow_ignores_only_the_verified_duplicate_boxes(court, mode):
    live, e = _accepted(court, _shadow(mode), 'field_shadow')
    assert e['witnesses'] == [2]
    assert [f for _, f in e['ignored']] == [21, 22, 23]
    assert live.filter(tid == 1)['foot_x'].unique().to_list() == [90.0]
    field = live.filter(pl.col('role') == 'player')
    assert field['frame_id'].to_list() == list(range(60))
    assert field['foot_x'].unique().to_list() == [130.0]
    assert set(field['track_id']) == {2}
    if mode == 'short':
        assert any(edge['owner'] == 2 and edge['frames'] == [25, 26] for edge in e['edges'])


def test_short_shadow_does_not_extend_across_an_impossible_measured_step(court):
    scene = _shadow('short')
    _set(scene, tid == 4, foot_x=220.0, x1=210.0, x2=230.0)
    out, journal = repair_keeper_sequences(venue=court, **scene)
    assert out.filter(tid == 4).equals(scene['rows'].filter(tid == 4))
    (event,) = [e for e in journal if e['reason'] == 'accepted']
    assert event['open_exit'] == 4 and not event['feet']


def test_short_shadow_can_recover_a_single_occluded_foot_between_two_clean_points(court):
    scene = _shadow('short')
    _set(scene, (tid == 4) & (fid == 26), foot_y=80.0, y2=80.0, visibility='occluded')
    out, journal = repair_keeper_sequences(venue=court, **scene)
    (event,) = [e for e in journal if e['reason'] == 'accepted']
    assert event['feet'] == [dict(owner=2, frame=26, before=[130.0, 80.0], after=[130.0, 100.0])]
    assert out.filter((tid == 2) & (fid == 26)).select('foot_y', 'y2').rows() == [(100.0, 80.0)]
    assert 4 not in out['track_id']


def test_shadow_does_not_override_an_earlier_clean_player_label(court):
    scene = _shadow('flicker')
    _set(scene, (tid == 1) & (fid == 8), visibility='clean')
    _rejected(court, scene, 'field_shadow')


@pytest.mark.parametrize(
    'bad', ['missing', 'different_top', 'clean', 'asynchronous', 'blocked', 'appearance', 'short_exit', 'return']
)
def test_shadow_requires_a_simultaneous_witness_and_a_supported_return(court, bad):
    scene = _shadow('short' if bad == 'short_exit' else 'exchange' if bad == 'return' else 'internal')
    if bad == 'missing':
        scene['rows'] = scene['rows'].filter(~((tid == 2) & (fid == 22)))
    elif bad == 'different_top':
        _set(scene, (tid == 1) & (fid == 21), y1=60.0)
    elif bad == 'clean':
        _set(scene, (tid == 1) & (fid == 21), visibility='clean')
    elif bad == 'asynchronous':
        _set(scene, (tid == 2) & (fid == 22), ts=0.881)
    elif bad == 'blocked':
        scene['motion'] = [dict(root=1, edges=[])]
    elif bad == 'appearance':
        scene['kit'][(scene['rows']['frame_id'] >= 27).to_numpy()] += 90
    elif bad == 'short_exit':
        _set(scene, tid == 4, raw_track_id=4)
    else:
        _set(scene, tid == 3, team='B')
    _rejected(court, scene, 'field_shadow')


@pytest.mark.parametrize('bad', [None, 'shifted', 'timestamp', 'visibility', 'unpaired', 'missing'])
def test_occluded_prefix_keeps_keeper_id_without_claiming_the_foreground(court, bad):
    scene = _shadow('flicker')
    # A reciprocal exchange at frame 10. The narrow, lower crop of the
    # foreground player was incorrectly classified as the keeper's return.
    _set(scene, (tid == 2) & (fid < 10), raw_track_id=5)
    _set(scene, (tid == 2) & (fid >= 10), raw_track_id=1, fragment_id=6)
    _set(scene, (tid == 2) & fid.is_between(8, 9), visibility='occluded', x1=80.0, x2=100.0, y2=110.0)
    if bad == 'shifted':
        _set(scene, (tid == 2) & (fid == 9), x1=90.0, x2=110.0)
    elif bad == 'timestamp':
        _set(scene, (tid == 2) & (fid == 9), ts=0.361)
    elif bad == 'visibility':
        _set(scene, (tid == 2) & (fid == 9), visibility='clean')
    elif bad == 'unpaired':
        _set(scene, (tid == 2) & (fid == 8), raw_track_id=8)
    elif bad == 'missing':
        scene['rows'] = scene['rows'].filter(~((tid == 2) & (fid == 9)))
    if bad:
        _rejected(court, scene, 'field_shadow')
        return
    live, event = _accepted(court, scene, 'field_shadow')
    assert event['occlusion']['witness'] == 2
    assert event['occlusion']['frames'] == [8, 9]
    assert [f for _, f in event['ignored']] == [8, 9, 21, 22, 23]
    assert live.filter(fid.is_between(8, 9))['track_id'].to_list() == [2, 2]
    assert live.filter((tid == 1) & fid.is_in([7, 10]))['role'].to_list() == ['goalkeeper'] * 2
