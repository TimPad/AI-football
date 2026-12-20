import polars as pl
import pytest
from scripts.tactical_review import evaluate, pair

from aifootball.analytics.tactics import Episode, analyze, decision, keeper_support, pressure, recover

MAP = {'A': 'home', 'B': 'away'}


def ball(t, team='A', track=1, x=10, interp=False):
    return dict(ts=t, team=team, track_id=track, x_m=float(x), interpolated=interp)


def event(a, b, side='home', kind='pass', start=5, end=12, success=True):
    return dict(
        id=str(a),
        start_ms=int(a * 1000),
        end_ms=int(b * 1000),
        side=side,
        kind=kind,
        success=success,
        start_xy=[start, 5],
        end_xy=[end, 5],
        period=1,
        direction='right' if side == 'home' else 'left',
        team='A' if side == 'home' else 'B',
    )


def test_stoppages_replays_and_transient_contacts():
    samples = [ball(i / 25) for i in range(10)] + [ball(0.48, 'B', 2)]
    events = [event(1, 2), event(5, 6), event(6.1, 7, 'away'), event(8, 9), event(10.2, 11), event(12, 13)]
    result = recover(samples, events, 1, dict(span=[0, 12], stops=[[2, 5]]), [[7.9, 9.1]], MAP, 25)
    assert [(p.start, p.end, p.boundary) for p in result] == [
        (0, 2, 'stop'),
        (5, 6, 'opponent'),
        (6.1, 7, 'stop'),
        (10.2, 11, 'period'),
    ]
    assert result[0].controls == 1


def test_sparse_or_interpolated_control_cannot_start_possession():
    rows = [ball(i / 25, interp=i % 3 != 0) for i in range(18)]
    assert not recover(rows, [], 1, dict(span=[0, 3], stops=[]), [], MAP, 25)


def scene(t, velocity=-1, other_x=17, keeper=None):
    players = {
        1: ('player', 'A', 10, 5, 0, 0),
        2: ('player', 'B', 12, 5, velocity, 0),
        3: ('player', 'B', other_x, 10, 0, 0),
    }
    if keeper:
        track, x, team = keeper
        players[track] = ('goalkeeper', team, x, 7, 1, 0)
    return ball(t), players


@pytest.mark.parametrize(
    'speed,other,first,block', [(-1, 17, 0, 0), (0, 17, None, 0), (2, 17, None, 0), (-2, 24, None, None)]
)
def test_high_block_and_directed_pressure(speed, other, first, block):
    frames = [scene(t / 25, speed, other) for t in range(6)]
    assert pressure(frames, 'home', MAP, float, 40) == (first, block, 6)
    assert pressure(frames[:3], 'home', MAP, float, 40)[0] is None
    assert pressure(frames, 'home', MAP, lambda x: 40 - x, 40)[0] is None


@pytest.mark.parametrize(
    'team,x,switched,found',
    [
        ('A', 16, False, True),
        ('A', 20, False, True),
        ('A', 21, False, False),
        ('B', 16, False, False),
        ('A', 16, True, False),
    ],
)
def test_keeper_must_advance_with_same_track_and_team(team, x, switched, found):
    frames = [scene(0, keeper=(4, x, team))] + [
        scene(t / 10, keeper=(5 if switched else 4, 22, team)) for t in range(1, 6)
    ]
    run, outlet = keeper_support(frames, 'home', MAP, float, 40)
    assert (run[0] is not None) == found
    assert outlet is None


def test_settled_needs_a_second_pass_in_attacking_half():
    p = Episode(1, 'away', 1, 9, [event(1, 2, start=35, end=13)])
    assert decision(p, 1, lambda x: 40 - x, 40) == ('unknown', 'long_pass')
    p.evidence.extend([event(3, 4, start=13, end=9), event(5, 5, kind='shot')])
    assert decision(p, 1, lambda x: 40 - x, 40) == ('settled', 'long_pass')
    assert decision(p, None, float, 40) == (None, None)


def test_other_press_outcomes():
    p = Episode(1, 'home', 0, 6, [event(0, 1), event(1, 2, start=15, end=23)], boundary='opponent')
    assert decision(p, 0, float, 40) == ('lost', 'combination')
    p.evidence = [event(0, 1, kind='carry', start=15, end=23), event(2, 2, kind='shot')]
    assert decision(p, 0, float, 40) == ('shot', 'carry')
    p.evidence = [event(0, 1, start=15, end=10)]
    p.boundary = 'gap'
    assert decision(p, 0, float, 40) == ('reset', 'unknown')


def test_analysis_filters_skips_and_handles_period_orientation():
    control = pl.DataFrame([dict(ball(i / 25), frame_id=i, period=1) for i in range(12)])
    state = pl.DataFrame(
        [
            dict(frame_id=i, track_id=k, role=v[0], team=v[1], x_m=v[2], y_m=v[3], vx=v[4], vy=v[5], interpolated=False)
            for i in range(12)
            for k, v in scene(i)[1].items()
        ]
    )
    meta = dict(length=40, periods=[dict(span=[0, 5], stops=[])], replays=[], fps=25)
    events = [event(0, 1), dict(event(1, 2, 'away'), skip='no_control'), event(3, 4, 'away')]
    result = analyze(state, control, meta, MAP, events)
    assert [(r['side'], r['start'], r['press']) for r in result] == [('home', 0, 0), ('away', 3, None)]
    with pytest.raises(ValueError):
        analyze(state, control, meta, MAP, [event(0, 1), dict(event(1, 2, 'away'), direction='right')])


def point(id, start, end, press=None, quality='ok', side='home', result='lost'):
    return dict(id=id, start=start, end=end, press=press, quality=quality, side=side, result=result, route=None)


def test_single_match_per_prediction_and_ambiguity():
    ref = [point(1, 0, 10, 3), point(2, 11, 15, '?', quality='unsure'), point(3, 20, 24, 21)]
    preds = [
        point('a', 0, 4, 0),
        point('b', 4, 10, 4, result='shot'),
        point('c', 12, 14, 13),
        point('d', 21, 23, 21, side='away'),
    ]
    assert pair(ref, preds, 'possession') == {0: 1, 1: 2}
    counts, _ = evaluate(ref, preds, 'home', 'press')
    assert [counts[k] for k in ('tp', 'fn', 'fp', 'review', 'outcomes', 'correct')] == [1, 1, 1, 1, 1, 0]
    assert evaluate(ref, preds, 'home', 'exit')[0]['fp'] == 1


def test_press_time_is_not_enough_without_possession_overlap():
    assert not pair([point(1, 3, 5, 4)], [point('a', 5, 8, 5)], 'press')
    assert not pair([point(1, 3, 9, 4)], [point('a', 6, 8, 7.01)], 'press')


def test_video_adjudication_preserves_alignment_and_links_only_once(tmp_path):
    from scripts.tactical_report import annotate

    (tmp_path / 'rehab-press.csv').write_text('id,verdict,note\n1-0004,true,shifted\n')
    link = 'rehab,press,1-0004,5\n'
    path = tmp_path / 'links.csv'
    path.write_text('match,kind,id,reference\n' + link)
    base = dict(match='rehab', kind='press', side='away')
    rows = [
        dict(**base, predicted='1-0004', status='FP', reference=''),
        dict(**base, predicted='', status='FN', reference='5'),
    ]
    first, second = annotate(rows, tmp_path)
    assert (first['status'], first['second_look'], first['linked_to']) == ('FP', 'true', '5')
    assert (second['status'], second['linked_to']) == ('FN', '1-0004')
    path.write_text(path.read_text() + link)
    with pytest.raises(ValueError, match='Inconsistent'):
        annotate(rows, tmp_path)


def test_review_does_not_apply_to_a_different_run(tmp_path):
    from scripts.tactical_report import annotate

    (tmp_path / 'exits-spot.csv').write_text('match,id,verdict,note\njwh,1-0050,true,pass\n')
    with pytest.raises(ValueError, match='Stale'):
        annotate([], tmp_path)
