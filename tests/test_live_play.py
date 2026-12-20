"""Synthetic possession windows in seconds and metres."""

from copy import deepcopy

import polars as pl
import pytest

from aifootball.analytics.live_play import (
    adjust,
    carry_after_jump,
    delayed_holds,
    line_releases,
    restart_candidates,
    revised_stops,
)
from aifootball.analytics.possession import BallPath
from aifootball.analytics.tactics import Episode, live_items


def scene():
    period = dict(span=[0, 5], stops=[[0, 3]])
    meta = dict(length=40, width=20, fps=10, replays=[], periods=[period])
    sides = {'A': 'home', 'B': 'away'}
    rows = [
        dict(
            ts=i / 10,
            frame_id=i,
            team='A',
            track_id=1 if i <= 10 else 2,
            x_m=12,
            y_m=0.2 + max(0, i - 10) * 0.4,
            interpolated=False,
        )
        for i in range(26)
    ]
    players = pl.DataFrame([dict(r, role='player', speed=2.0) for r in rows])
    return period, BallPath(rows, meta, sides), players


def test_restart_removes_wait_and_rebuilds_evidence():
    period, path, players = scene()
    original = Episode(1, 'home', 0, 2.5, evidence=[{'id': 99}])
    tags = dict(id='p1', edits=[], contact_reason='', sources=['p1'], deflections=[])
    actions = [dict(id=i, kind='pass', start_ms=t, side='home') for i, t in enumerate([200, 1200])]
    result = list(live_items([(original, tags)], path.rows, path.meta, 1, period, path.side_map, actions, players))
    ((episode, revised),) = result
    assert (episode.start, episode.end, revised['reason']) == (1, 2.5, 'release_time')
    assert episode.controls == 1 and episode.evidence == actions[1:]
    assert original.start == 0 and 'v4' not in tags


@pytest.mark.parametrize('bad', ['static', 'replay', 'jump', 'outside', 'interpolated', 'no_stop'])
def test_ignore_false_restart(bad):
    period, path, _ = scene()
    if bad == 'no_stop':
        period['stops'] = []
    if bad == 'replay':
        path.meta['replays'] = [[1, 1.3]]
    for r in path.rows[11:]:
        if bad == 'static':
            r['y_m'] = 0.2
        if bad == 'jump':
            r['y_m'] += 12
        if bad == 'outside':
            r['y_m'] = -1
        if bad == 'interpolated':
            r['interpolated'] = True
    assert not list(line_releases(BallPath(path.rows, path.meta, path.side_map), period))


def test_same_player_dribbling_or_shielding_is_not_a_kick():
    period, path, _ = scene()
    for r in path.rows:
        r['track_id'] = 1
    releases = list(line_releases(path, period))
    assert releases
    assert not list(restart_candidates([], path, releases, period, []))


def test_inbound_control_ends_when_opponent_takes_over():
    period, path, _ = scene()
    for r in path.rows[20:]:
        r.update(team='B', track_id=3)
    releases = list(line_releases(path, period))
    (row,) = restart_candidates([], path, releases, period, [])
    assert (row['side'], row['start'], row['end']) == ('home', 1, 2)


def test_one_stop_can_hide_two_distinct_plays():
    stops = [[1, 16]]
    new = dict(id='x', start=3, end=5, v4='restart', reason='release_receive')
    old = dict(id='p2', start=16, end=20)
    rows = [
        new,
        dict(new, id='y', start=8, end=11),
        dict(new, id='z', start=12, end=15, contact_reason='uncertain_regain'),
        dict(old, start=17, reason='release_time', v4='restart'),
    ]
    assert revised_stops(stops, [old], rows) == [(1, 3), (5, 8), (11, 17)]
    assert stops == [[1, 16]]


def test_save_label_alone_cannot_create_a_catch():
    period, path, players = scene()
    for r in path.rows:
        r.update(x_m=1.0, y_m=10.0)
    previous = [dict(id='other', side='away', start=0, end=0.5)]
    path = BallPath(path.rows[10:], path.meta, path.side_map)
    actions = [dict(kind='save', side='home', start_ms=900, direction='right')]
    assert not list(delayed_holds(previous, path, players, period, actions))
    keeper = players.with_columns(role=pl.lit('goalkeeper'), x_m=pl.lit(1.0), y_m=pl.lit(10.0))
    (signal,) = delayed_holds(previous, path, keeper, period, actions)
    assert signal['start'] == 0.9
    assert not list(delayed_holds(previous, path, keeper, period, [dict(actions[0], direction='left')]))
    path.meta['replays'] = [[0.9, 1.8]]
    previous[0].update(contact_reason='', sources=['other'], boundary='gap')
    assert adjust(previous, path.rows, path.meta, 1, period, path.side_map, actions, keeper) == previous


def test_temporary_loss_to_outside_point_requires_same_visible_moving_carrier():
    _, path, players = scene()
    observations = deepcopy(path.rows)
    for r in observations[18:]:
        r.update(team=None, track_id=None, x_m=0.0, y_m=-0.6)
    path = BallPath(observations, path.meta, path.side_map)
    assert carry_after_jump(path, players, [], 'home', 1.7, 2.5) == 2.5
    assert carry_after_jump(path, players, [dict(start_ms=1900)], 'home', 1.7, 2.5) == 1.7
    assert carry_after_jump(path, players.with_columns(interpolated=pl.lit(True)), [], 'home', 1.7, 2.5) == 1.7
