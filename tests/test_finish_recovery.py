"""Synthetic live play with metric camera coordinates and no saved identities."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball.analytics.finishes import Ball, Contacts, ball_points, detect_finishes, last_pass, live_markers
from aifootball.analytics.keeper_zone import locate_saves, zone_evidence
from aifootball.perception.scoreboard import board_goals
from aifootball.perception.scoring_video import live_windows


def team(tid):
    return 'A' if tid < 3 else 'B'


def positions():
    return pl.DataFrame(
        [
            dict(
                track_id=k,
                ts=t / 10,
                role='player',
                team=team(k),
                x_m=x if t < 100 else 40 - x,
                y_m=10.0,
                interpolated=t == 50,
            )
            for k, x in [(1, 2.0), (2, 12.0), (3, 38.0)]
            for t in range(200)
        ]
    )


def actors():
    return {i: dict(role='player', team=team(i), intervals=[[0, 20]]) for i in (1, 2, 3)}


def test_only_live_registered_ball_points_can_support_an_attack():
    reg = pl.DataFrame(
        [
            dict(
                frame_id=i, status='ok' if i != 2 else 'lost', **{f'h{k}': v for k, v in enumerate(np.eye(3).flatten())}
            )
            for i in range(5)
        ]
    )
    venue = SimpleNamespace(require_homography=lambda: np.eye(3), length_m=40, width_m=20)
    samples = [(i, float(i), 34, 10, 0.8 if i != 3 else 0.01) for i in range(6)]
    assert [p.t for p in ball_points(samples, reg, venue, [(1.0, 1.5)])] == [0.0, 4.0]


def test_delayed_plate_changes_use_live_play_not_replay_or_another_half():
    spans = [(0, 120), (145, 260)]
    board = board_goals(dict(left=[29, 100, 104], right=[156]), spans)
    replays = [(10, 18), (55, 68), (105, 116), (151, 154)]
    assert live_markers(board, replays, spans) == [10, 55, 104, 151]
    windows = live_windows(board, replays, spans)
    assert windows[0][0] == 0 and windows[-1][0] == 145
    assert all(b < c for (_, b), (c, _) in zip(windows, windows[1:]))
    assert live_windows({'goals': []}, replays, spans) == []


def test_shot_and_direct_pass_deduplication_across_overlapping_windows():
    board = board_goals(dict(left=[7, 8], right=[]), [(0, 10)])
    tracks = pl.DataFrame([dict(ts=4.0, track_id=2, x1=325, y1=0, x2=355, y2=100)])
    samples = [Ball(4 + i * 0.04, 340 + i * 5, 100, 34 + i * 0.5, 10, 0.9) for i in range(13)]
    assist = dict(
        period=1,
        team='A',
        kind='pass',
        track_id=1,
        start_ms=2200,
        end_ms=3600,
        recipient_track_id=2,
        success=True,
        excluded=False,
    )
    shot = dict(period=1, team='A', kind='shot', track_id=2, start_ms=4000, excluded=False, on_target=None)

    def detect(extra):
        return detect_finishes(
            board, samples, positions(), tracks, actors(), [(0, 10)], [], [assist, *extra, shot], 40, 20
        )

    [candidate] = detect([])
    assert (
        candidate['team'],
        candidate['track_id'],
        candidate['at_ms'],
        candidate['assist_track_id'],
        candidate['assist_ms'],
    ) == ('A', 2, 4000, 1, 2200)
    assert candidate['evidence'] == 'shot' and candidate['board_ms'] == 7000
    assert detect([dict(shot, track_id=1, start_ms=3900)]) == []
    assert detect([dict(shot, kind='save', team='B', track_id=3, start_ms=4400)]) == []
    assist['excluded'] = True
    assert detect([])[0]['assist_track_id'] is None


def test_save_breaks_assist_and_a_rebound_does_not_count_as_pass():
    contacts = Contacts(
        pl.DataFrame(
            schema=dict(ts=pl.Float64, track_id=pl.Int32, x1=pl.Float64, y1=pl.Float64, x2=pl.Float64, y2=pl.Float64)
        ),
        actors(),
    )
    shot = dict(kind='shot', team='A', track_id=1, start_ms=4000, on_target=True, excluded=False)
    assert last_pass([], contacts, 'A', 2, 4.7, [shot]) == (1, 4000)
    assert last_pass([], contacts, 'A', 2, 4.7, [shot, dict(shot, kind='save', team='B', start_ms=4350)]) == (
        None,
        None,
    )


def test_zones_change_ends_and_ignore_interpolation_and_replay():
    state = positions()
    zones = zone_evidence(state, [(0, 10), (10, 20)], actors(), 40, 20, [(0.5, 1.5)])
    assert [(z['frames'], z['near']) for z in zones if z['track_id'] == 1] == [(88, 88), (100, 100)]
    assert all(not z['near'] for z in zones if z['track_id'] == 2)


@pytest.mark.parametrize(
    'bad', ['weak', 'duplicate', 'assigned', 'excluded', 'wrong_end', 'far', 'wrong_team', 'ambiguous']
)
def test_saves_require_one_unassigned_response_and_a_unique_nearby_keeper(bad):
    state = positions()
    zones = zone_evidence(state, [(0, 10)], actors(), 40, 20, [])
    row = dict(
        kind='save',
        team='A',
        period=1,
        start_ms=3300,
        start_xy=[2.0, 10.0],
        direction='right',
        excluded=False,
        track_id=None,
    )
    rows = [row]
    assert locate_saves(rows, state, zones, actors(), 40, 20) == [dict(period=1, team='A', at_ms=3300, track_id=1)]
    if bad == 'weak':
        zones[0]['near'] = 80
    if bad == 'duplicate':
        rows.append(row.copy())
    if bad == 'assigned':
        row['track_id'] = 1
    if bad == 'excluded':
        row['excluded'] = True
    if bad == 'wrong_end':
        row['direction'] = 'left'
    if bad == 'far':
        row['start_xy'] = [9.0, 10.0]
    if bad == 'wrong_team':
        row['team'] = 'B'
    if bad == 'ambiguous':
        state = state.with_columns(pl.when(pl.col('track_id') == 2).then(2.0).otherwise(pl.col('x_m')).alias('x_m'))
        zones = zone_evidence(state, [(0, 10)], actors(), 40, 20, [])
    assert not locate_saves(rows, state, zones, actors(), 40, 20)
