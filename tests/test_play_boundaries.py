"""Synthetic checks of v11 corrections, without video, tracks or protocol files."""

import polars as pl
import pytest
from scripts.boundary_review import score_timings

from aifootball.analytics.play_boundaries import corner_setup, restart_reception
from aifootball.analytics.possession import BallPath
from aifootball.analytics.shot_boundaries import adjust_shots, repeated
from aifootball.analytics.wide_restart import adjust_wide


def point(ts, x, y=10, **extra):
    return dict(
        dict(ts=ts, x_m=x, y_m=y, u=x * 40, v=y * 30, dist=0.2, conf=0.8, track_id=1, team='A', interpolated=False),
        **extra,
    )


def path(points=(), replays=()):
    return BallPath(list(points), dict(length=40, width=20, fps=25, replays=replays), {'A': 'home', 'B': 'away'})


def interval(a, b, side='home', **kw):
    return dict(
        dict(start=a, end=b, side=side, contact_reason='', actions=[1], edits=[], boundary='stop', deflections=[]), **kw
    )


def attempt(ts=2, **kw):
    return dict(dict(id=1, kind='shot', side='home', start_ms=ts * 1000, start_xy=[32, 10], direction='right'), **kw)


def flight():
    return [point(2 + i * 0.04, 32 + i * 0.6) for i in range(16)]


def shots(raw, *, following=(), extra=(), players=(), replays=(), stops=()):
    return adjust_shots(
        [interval(1, 2), *following],
        path(replays=replays),
        path(raw),
        path(players),
        [attempt(on_target=True), *extra],
        dict(span=[0, 20], stops=stops),
    )


def test_follow_flight_through_second_detection_beyond_line():
    (row,) = shots(flight())
    assert row['v11'] == 'shot_flight' and row['end'] == pytest.approx(2.56)
    # A single displaced point or another possession is insufficient.
    assert shots(flight()[:-1]) == [interval(1, 2)]
    assert shots(flight(), following=[interval(2.44, 4, 'away')])[0] == interval(1, 2)
    assert shots(flight(), replays=[(2.2, 3)])[0] == interval(1, 2)
    assert shots(flight(), stops=[(1, 2.4)])[0] == interval(1, 2)
    assert shots(flight(), extra=[dict(kind='recovery', start_ms=2230)])[0] == interval(1, 2)


def test_save_has_to_be_linked_or_visible():
    raw = [
        point(t, x, track_id=None, dist=None)
        for t, x in [(2, 32), (2.21, 34.2), (2.28, 35.6), (2.56, 38.5), (2.61, 38.7)]
    ]
    save = dict(id=2, kind='save', start_ms=2800, start_xy=[39, 10], shot_id=1, side='away', track_id=None)
    kwargs = dict(extra=[save], following=[interval(2.8, 5, 'away')])
    assert shots(raw, **kwargs)[0] == interval(1, 2)
    keeper = point(2.56, 38.8, role='goalkeeper', team='B')
    row = shots(raw, players=[keeper], **kwargs)[0]
    assert row['v11'] == 'shot_save' and row['end'] == 2.56
    assert shots(raw, players=[dict(keeper, role='player')], **kwargs)[0] == interval(1, 2)
    # A linked held save can supersede an apparent crossing on a high ball.
    row = shots(flight(), extra=[dict(save, evidence='held')], following=kwargs['following'])[0]
    assert row['v11'] == 'shot_save' and row['end'] == 2.8


def test_replay_needs_motion_same_side_and_many_distinct_frames():
    def replay(points, side='home'):
        ball = path([*points, *(dict(p, ts=p['ts'] + 10) for p in points)])
        return repeated(attempt(11), interval(10, 11), ball, [attempt(1, side=side)])

    series = [point(i / 20, 20 + i * 0.4) for i in range(26)]
    assert replay(series)
    assert not replay(series, 'away')
    assert not replay([point(i / 20, 20) for i in range(26)])
    assert not replay([p for p in series[::4] for _ in range(3)])


def test_block_in_flight_only_consumes_a_deferred_contact():
    contact = interval(2, 2.3, 'away', contact_reason='short_contact', sources=['c'])
    raw = [point(2 + i * 0.05, 35.1 + 0.5 * i) for i in range(12)]
    block = dict(id=2, kind='shot_block', start_ms=2000 + 10)
    (row,) = shots(raw, following=[contact], extra=[block])
    assert row['v11'] == 'shot_block' and row['deflections'] == ['c'] and row['end'] == 2.5
    assert len(shots(raw[:-1], following=[contact], extra=[block])) == 2
    assert len(shots(raw, following=[dict(contact, contact_reason='')], extra=[block])) == 2


def test_corner_setup_needs_non_play_and_same_recipient():
    rows = [
        interval(1, 2, v11='keeper_release'),
        interval(2, 3, 'away', contact_reason='short_contact'),
        interval(3, 5),
        interval(11, 12, 'away'),
    ]
    moves = [dict(kind='pass', direction='right', start_ms=1200, success=False), dict(kind='recovery', start_ms=3200)]
    samples = path([point(2 + i * 0.1, 10) for i in range(8)])
    near = [point(9.8 + i * 0.1, 0.2, 0.2, team='B', track_id=3) for i in range(7)]

    def corner(recipient=3, actions=moves, stops=((5, 11),)):
        raw = [point(6 + i * 0.1, 6 - i, -0.1, team='B', track_id=recipient) for i in range(3)]
        return corner_setup(rows, samples, path(raw + near), actions, dict(stops=stops))

    adjusted = corner()
    assert [r['contact_reason'] for r in adjusted] == ['restart_setup', 'short_contact', 'restart_setup', '']
    assert adjusted[-1]['start'] == pytest.approx(10.4)
    assert corner(recipient=4) == rows
    assert corner(actions=[dict(moves[0], success=True)]) == rows
    assert corner(stops=[]) == rows


def test_duplicate_candidates_on_restart_frame_do_not_imply_a_flight():
    rows = [interval(5, 6)]
    raw = [point(2.5 + 0.1 * i, 20, 0.2) for i in range(5)] + [point(3, 20, 0.2)] * 3
    raw.extend(point(3.2 + i * 0.2, 20, 0.4 + i * 0.25) for i in range(10))
    actions = [dict(kind='recovery', side='home', track_id=1, start_ms=5000)]
    assert restart_reception(rows, path(), path(raw), path(), actions, dict(span=[0, 10], stops=[(0, 3)])) == rows


def test_unassigned_taker_needs_form_colour_pan_and_reception():
    rows = [interval(4.3, 6, 'away')]

    def person(t, team, lightness):
        return dict(
            ts=t,
            team=team,
            track_id=3,
            role='player' if team else 'referee',
            x1=780,
            x2=900,
            y1=460,
            y2=700,
            torso_l=lightness,
            torso_a=130,
            torso_b=130,
        )

    ball = [point(t, 21, 19.9, v=700) for t in (2.6, 2.7, 2.8, 3.0)]
    ball += [point(t, 14, 8) for t in (3.7, 3.8)]
    ball += [point(t, 14, 8, team='B', track_id=2) for t in (4.25, 4.33)]

    def run(lightness=120, view=7.0, raw=ball, replays=()):
        tracks = pl.DataFrame(
            [
                person(1.0, 'A', 120),
                person(1.0, 'B', 5),
                *(person(round(2.6 + i * 0.1, 1), None, lightness) for i in range(7)),
            ]
        )
        cam = pl.DataFrame(dict(ts=[3.0, 4.0], view_x=[16.0, view]))
        actions = [dict(kind='carry', track_id=2, start_ms=4300, side='away')]
        return adjust_wide(
            rows, path(replays=replays), path(raw), actions, dict(span=[0, 10], stops=[(0, 3)]), tracks, cam, 1
        )

    first, second = run()
    assert first['side'] == 'home' and first['start'] == 3 and first['end'] == 4.3 and second == rows[0]
    assert run(lightness=65) == rows
    assert run(view=15.0) == rows
    assert run(view=float('nan')) == rows
    assert run(raw=ball[:-1]) == rows
    assert run(replays=[(2.9, 3.7)]) == rows


def test_paired_timing_errors_do_not_count_insertions_or_suppressed_intervals():
    item = dict(
        case_id='p',
        match='m',
        side='home',
        team='t',
        methods='kick_in',
        verdict='real',
        after='TP',
        live_start='1.0',
        live_end='3.0',
        extent='ok',
        start='1.5',
        end='3.5',
        before_start='1.8',
        before_end='3.2',
    )
    rows, summary = score_timings(
        [item, dict(item, case_id='q', before_start='', before_end=''), dict(item, after='contact')]
    )
    assert len(rows) == 2 and rows[1]['v10_within_half'] == ''
    assert [r['within_half'] for r in summary] == [0, 1] and summary[0]['paired'] == 1
    assert summary[0]['start_mae'] == 0.8 and summary[1]['end_mae'] == 0.5
    for change in (
        dict(extent='partial'),
        dict(start='nan'),
        dict(end='inf'),
        dict(before_start='4'),
        dict(live_start=''),
        dict(live_start='3'),
        dict(before_end=''),
    ):
        with pytest.raises(ValueError):
            score_timings([dict(item, **change)])
