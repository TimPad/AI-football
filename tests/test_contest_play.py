"""Synthetic possession changes under pressure. No video or organizer data."""

from copy import deepcopy

import polars as pl
import pytest
from scripts.contest_review import score_partials
from scripts.tactical_review import write_csv

from aifootball.analytics.contest_play import refine_contests
from aifootball.analytics.tactics import analyze, revised_items

SIDES = {'A': 'home', 'B': 'away'}
META = dict(fps=25, length=40, width=20, replays=[])


def point(k, x, team='A', track=1, **kw):
    p = dict(
        ts=k / 25,
        x_m=float(x),
        y_m=10.0,
        track_id=track,
        team=team,
        dist=0.15,
        rival=0.6,
        role='player',
        interpolated=False,
        u=float(40 * x),
        v=400.0,
        conf=0.8,
    )
    p.update(kw)
    return p


def event(k, kind, side='away', track=2, success=None):
    return dict(
        id=str(k),
        start_ms=k * 40,
        side=side,
        kind=kind,
        track_id=track,
        success=success,
        direction='right' if side == 'home' else 'left',
    )


def spell(name, a, b, side='home', **kw):
    row = dict(
        id=name,
        side=side,
        period=1,
        start=a / 25,
        end=b / 25,
        edits=[],
        actions=[],
        contact_reason='',
        boundary='opponent',
        sources=[name],
        deflections=[],
    )
    row.update(kw)
    return row


def pair():
    return [spell('left', 1, 50), spell('right', 50, 110, 'away')]


def run(rows, obs=(), actions=(), *, raw=(), state=(), stops=(), replays=()):
    def frame(data):
        return pl.DataFrame(data or [point(200, 20)])

    original = deepcopy(rows)
    out = refine_contests(
        rows,
        list(obs),
        dict(META, replays=replays),
        1,
        dict(stops=stops, span=[0, 5]),
        SIDES,
        list(actions),
        frame(state),
        frame(raw),
    )
    assert rows == original
    assert all(a['end'] <= b['start'] for a, b in zip(out, out[1:]))
    return out


def passing():
    return [
        point(k, 10 + 0.35 * (k - 50), 'B' if 50 <= k <= 52 else None, 3 if 50 <= k <= 52 else None)
        for k in range(46, 66)
    ]


def test_flying_pass_moves_both_boundaries_only_at_the_receiver():
    obs = [*passing(), point(69, 16, 'B', 2)]
    actions = [event(65, 'recovery')]
    left, right = run(pair(), obs, actions)
    assert left['end'] == right['start'] == 2.6
    assert left['v10'] == right['v10'] == 'pass_through'
    assert run(pair(), obs, actions, stops=[(2.2, 3)]) == pair()
    assert run(pair(), obs, actions, replays=[(2.2, 3)]) == pair()
    assert run(pair(), obs, actions + [event(52, 'save')]) == pair()
    assert run(pair(), obs, [event(65, 'recovery', track=None)]) == pair()
    assert run(pair(), obs, [event(65, 'recovery', track=3)]) == pair()


def test_never_use_the_next_possession_to_confirm_reception():
    rows = pair()
    rows[1]['end'] = 3.2
    for p in [point(83, 18, 'B', 2), point(68, 16, 'A', 2), point(69, 16, 'B', 2, interpolated=True)]:
        assert run(rows, passing() + [p], [event(65, 'recovery')]) == rows


def test_rebound_requires_a_hold_by_the_actual_keeper():
    pts = [point(k, 34 + (k - 42) * 0.35, 'B', 2) for k in range(42, 54)]
    pts += [point(k, 38.2 - (k - 54) * 0.17, 'B', 2) for k in range(54, 60)]
    pts += [point(k, 37.0, 'B', 2) for k in range(60, 77)]
    keeper = [dict(p, role='goalkeeper') for p in pts]
    a, b = run(pair(), pts, raw=pts, state=keeper)
    assert a['end'] == b['start'] == 60 / 25 and b['v10'] == 'keeper_hold'
    assert run(pair(), pts, raw=pts, state=pts) == pair()
    assert run(pair(), pts, raw=pts[:15], state=keeper) == pair()
    assert run(pair(), pts, [event(55, 'save')], raw=pts, state=keeper) == pair()


def test_require_same_measured_runner_under_pressure_after_occlusion():
    rows = [spell('p', 1, 25, boundary='gap')]
    runner = [point(k, 10 + 0.1 * k) for k in range(21, 66)]
    defenders = [point(k, 11 + 0.1 * k, 'B', 2) for k in range(21, 66)]
    obs = runner[:5] + runner[-4:]
    state = runner + defenders
    out = run(rows, obs, state=state)
    assert out[0]['v10'] == 'protected_ball' and out[0]['end'] == 2.6
    assert run(rows, obs, state=runner) == rows
    assert run(rows, obs, state=state, stops=[(1.2, 2.4)]) == rows
    assert run(rows, obs, state=state, replays=[(1.4, 1.8)]) == rows
    assert run(rows, obs, [event(37, 'interception')], state=state) == rows
    assert run(rows, obs[:5] + [point(41, 14, 'B', 2)] + obs[5:], state=state) == rows
    assert run(rows, obs, state=[dict(p, interpolated=True) for p in state]) == rows


def test_second_strike_must_reach_the_end_line_without_an_intervening_save():
    rows = [spell('p', 1, 25, boundary='gap')]
    obs = [point(k, 28 + (k - 18) * 0.5) for k in range(18, 26)]
    raw = [point(32, 32), point(33, 32.2)] + [point(k, 33 + 0.6 * (k - 40)) for k in range(40, 54)]
    actions = [event(18, 'pass', 'home', 1)]
    out = run(rows, obs, actions, raw=raw)
    assert out[0]['v10'] == 'second_shot' and out[0]['end'] == 51 / 25
    assert run(rows, obs, actions, raw=raw[:-2]) == rows
    assert run(rows, obs, actions + [event(46, 'save')], raw=raw) == rows
    assert run(rows, obs, actions, raw=raw[2:]) == rows


def test_overlapping_detections_can_reveal_earlier_control():
    runner = [point(k, k * 0.13, 'B', 2) for k in range(20, 65)]
    raw = [runner[i - 20] for i in [30, 32, 34, 35, 50, 51, 52, 53, 54]]
    other = point(32, 17)
    act = [event(52, 'interception')]
    a, b = run(pair(), actions=act, state=runner, raw=raw + [other])
    assert a['v10'] == 'early_tackle' and a['end'] == b['start'] == 1.2
    assert run(pair(), actions=act, state=runner, raw=raw) == pair()
    assert run(pair(), actions=act, state=runner[18:], raw=raw + [other]) == pair()
    assert run(pair(), actions=act + [event(35, 'shot')], state=runner, raw=raw + [other]) == pair()


def triple():
    return [spell('p', 1, 25), spell('d', 25, 65, 'away'), spell('q', 65, 97)]


def challenge():
    return [event(25, 'recovery'), event(36, 'pass', success=False), event(65, 'recovery', 'home', 1)]


def test_disputed_touch_needs_an_early_return_and_no_confirmed_opposing_control():
    obs = [point(k, 10 + 0.1 * k, None, None) for k in range(36, 65)]
    raw = [point(k, 10 + 0.1 * k) for k in [29, 30, 31, 65, 66]]
    (combined,) = run(triple(), obs, challenge(), raw=raw)
    assert combined['v10'] == 'contested_return'
    assert combined['sources'] == ['p', 'q'] and combined['deflections'] == ['d']
    actual = [point(k, 10 + 0.1 * k, 'B', 2) for k in range(25, 36)]
    assert run(triple(), actual + obs, challenge(), raw=raw) == triple()
    assert run(triple(), obs, challenge(), raw=raw[1:]) == triple()
    assert run(triple(), obs, challenge(), raw=raw, stops=[(1, 1.2)]) == triple()


def test_stationary_object_does_not_break_a_visible_pass():
    anchor = [point(k, 15, 'B', 2) for k in range(23, 39)]
    obs = anchor + [point(k, 11 - 0.2 * (k - 40), None, None) for k in range(40, 65)]
    raw = anchor + [point(16, 12), point(17, 12), point(30, 12), point(65, 6)]
    (result,) = run(triple(), obs, challenge(), raw=raw)
    assert result['v10'] == 'ghost_touch'
    assert run(triple(), obs, challenge(), raw=raw[:-1]) == triple()
    assert run(triple(), obs, challenge(), raw=raw[:-2] + raw[-1:]) == triple()
    assert run(triple(), obs, challenge(), raw=raw, replays=[(1.4, 1.6)]) == triple()
    rows = triple()
    rows[1]['contact_reason'] = 'uncertain_regain'
    assert run(rows, obs, challenge(), raw=raw) == rows


def test_revision_keeps_terminal_shot_but_never_revives_rejected_evidence():
    row = spell('p', 1, 25, v10='ghost_touch', actions=['25', '30'])
    actions = [event(k, 'shot', 'home', 1) for k in (22, 25, 30)]
    [(episode, _)] = revised_items([], [row], [], META, 1, SIDES, actions, 'v10')
    assert episode.evidence == actions[1:2]


def test_contests_need_raw_detections_and_one_period():
    with pytest.raises(ValueError, match='camera'):
        analyze(None, None, {}, SIDES, [], contests=True)
    with pytest.raises(ValueError, match='period'):
        run([spell('p', 1, 22, period=2)])


def test_partial_review_checks_exact_parent_and_propagates_hidden_end(tmp_path):
    base = tmp_path / 'old'
    base.mkdir()
    original = dict(case_id='p', side='home', team='Home', start=1, end=2, extent='partial')
    after = dict(original, before_start=1, before_end=2, end=4)
    timing = dict(case_id='p', side='home', live_start=1, live_end=4.4, latest_end=4.6)
    write_csv(base / 'verified.csv', [original])
    write_csv(tmp_path / 'verified.csv', [after])
    write_csv(tmp_path / 'partial_times.csv', [timing])
    row = score_partials(base, tmp_path)[0]
    assert row['v9_within_half'] == 'no' and row['v10_within_half'] == 'uncertain'
    write_csv(tmp_path / 'partial_times.csv', [timing, timing])
    with pytest.raises(ValueError, match='repeated'):
        score_partials(base, tmp_path)
    write_csv(tmp_path / 'partial_times.csv', [timing])
    write_csv(tmp_path / 'verified.csv', [dict(after, before_end=2.1)])
    with pytest.raises(ValueError, match='changed'):
        score_partials(base, tmp_path)
