import pytest
from scripts.tactical_delta import checked, comparison, fragmentation

from aifootball.analytics.continuity import join_fragments
from aifootball.analytics.tactics import Episode


def path(start=2, end=3, team=None, speed=5):
    return [
        dict(ts=t / 20, x_m=10 + (t / 20 - start) * speed, y_m=5, team=team, interpolated=False)
        for t in range(int(start * 20), int(end * 20) + 1)
    ]


def fragments():
    return [Episode(1, 'home', 0, 2, controls=1), Episode(1, 'home', 3, 6, controls=2, boundary='period')]


def join(parts, rows=None, replays=(), actions=(), stops=()):
    return join_fragments(
        parts,
        path() if rows is None else rows,
        dict(length=40, width=20, replays=replays, fps=20),
        dict(stops=stops),
        {'A': 'home', 'B': 'away'},
        actions,
    )


def test_same_side_join_preserves_source_intervals_and_final_boundary():
    parts = fragments()
    (group,) = join(parts)
    possession, sources, dropped = group
    assert (possession.start, possession.end, possession.controls, possession.boundary) == (0, 6, 3, 'period')
    assert (sources, dropped) == ([0, 1], [])
    assert parts == fragments()


def test_pause_evidence_cannot_extend_a_standalone_possession():
    parts = fragments()[:1]
    assert join(parts, path(2.4, 3.4, 'A'))[0][0] == parts[0]


@pytest.mark.parametrize('kind', ['shot', 'save', 'shot_block', 'interception', 'pickup'])
def test_boundary_event_blocks_join(kind):
    assert len(join(fragments(), actions=[dict(side='away', kind=kind, start_ms=2200)])) == 2


def test_replay_opponent_period_and_absent_ball_block_join():
    assert len(join(fragments(), replays=[(2.25, 2.4)])) == 2
    assert len(join(fragments(), path(team='B'))) == 2
    assert len(join(fragments(), [])) == 2
    assert len(join(fragments(), [dict(r, interpolated=True) for r in path()])) == 2
    rows = path()
    rows[3]['x_m'] = -0.4
    assert len(join(fragments(), rows)) == 2
    parts = fragments()
    parts[-1].period = 2
    assert len(join(parts)) == 2


def test_static_restart_and_long_stoppage():
    parts = fragments()
    parts[0].boundary = 'stop'
    parts[-1].start = 5
    assert len(join(parts, path(2, 5, speed=0))) == 2
    assert len(join(parts, path(2, 5), stops=[(1, 7)])) == 2
    assert len(join(parts, path(2, 5))) == 1


def test_failed_pass_needs_short_measured_path():
    parts = fragments()
    parts[0].evidence = [dict(kind='pass', start_ms=1800, success=False)]
    assert len(join(parts, path())) == 1
    assert len(join(parts, path()[::10])) == 2
    parts[0].evidence.append(dict(kind='turnover', start_ms=1900))
    assert len(join(parts, path())) == 2


def test_deflection_preserves_provenance_but_not_real_opponent_action():
    left, right = fragments()
    left.boundary = 'opponent'
    contact = Episode(1, 'away', 2.2, 2.8, controls=1, boundary='opponent')
    parts = [left, contact, right]
    rows = path(2.2, 2.8, 'B')
    (group,) = join(parts, rows)
    assert group[1:] == ([0, 2], [1])
    assert len(join(parts, path(2.2, 2.8, 'B', speed=0))) == 3
    contact.evidence.append(dict(kind='pass', success=True, start_ms=2300))
    assert len(join(parts, rows)) == 3


def test_delta_distinguishes_new_false_events_from_removed_and_inherited():
    def item(key, t):
        return dict(id=key, side='home', start=t, end=t + 1, quality='ok', result='', route='')

    refs = [item('one', 0), item('two', 10)]
    old = [item('a', 0), item('b', 2), item('c', 4)]
    new = [dict(item('a', 0.9), sources=['a']), dict(item('b', 3), sources=['b', 'c']), item('d', 10)]
    result, details = comparison('jwh', 'home', 'possession', refs, old, new)
    assert (result['fixed'], result['lost']) == (1, 1)
    assert (result['fp_added'], result['fp_removed']) == (1, 1)
    assert result['fp_before'] == result['fp_after'] == 2
    assert {e['change'] for e in details} == {'lost', 'fixed', 'extra', ''}


def test_video_decision_rejected_for_changed_interval_missing_or_duplicate():
    row = dict(case_id='test', start='1', end='2')
    review = dict(row, second_look='unsure', note='Not visible')
    assert list(checked([row], [review])) == [review]
    for reviews in ([], [review, review], [dict(review, end='2.1')]):
        with pytest.raises(ValueError):
            list(checked([row], reviews))


def test_split_requires_two_distinct_pieces_and_reports_disappearance():
    refs = [dict(id=i, side='home', start=i * 10, end=i * 10 + 10, quality='ok') for i in range(3)]
    old = [dict(side='home', start=t, end=t + 1) for t in (1, 5, 11, 15, 21)]
    new = [dict(side='home', start=t, end=t + 3) for t in (1, 21, 26)]
    result = fragmentation('jwh', 'home', refs, old, new)
    assert (result['split_before'], result['split_after']) == (2, 1)
    assert (result['reunited'], result['disappeared'], result['newly_split']) == (1, 1, 1)
