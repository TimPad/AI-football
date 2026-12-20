"""Synthetic possession cases only. These tests do not use the organizer database or video."""

import polars as pl
import pytest
from scripts.possession_diagnosis import overlaps, sample_rows, stop_share
from scripts.possession_review import checked, lineage
from scripts.tactical_review import write_csv

from aifootball.analytics.possession import (
    BallPath,
    Segment,
    combine,
    keeper_conflicts,
    refine_possessions,
    suspect_keepers,
)
from aifootball.analytics.tactics import Episode

META = dict(length=40, width=20, fps=20, replays=[])
SIDES = {'A': 'home', 'B': 'away'}
PERIOD = dict(span=(0, 12), stops=[])


def samples(start, end, team=None, track=1):
    return [
        dict(ts=i / 20, x_m=4 + i / 5, y_m=10, team=team, track_id=track, interpolated=False)
        for i in range(round(20 * start), round(20 * end) + 1)
    ]


def path(rows, replays=()):
    return BallPath(rows, dict(META, replays=replays), SIDES)


def state(x=38.0, speed=1.5):
    return pl.DataFrame(
        [
            dict(track_id=7, ts=i / 20, team='A', role='player', interpolated=False, speed=speed, x_m=x, y_m=10.0)
            for i in range(220)
        ]
    )


def refine(parts, rows, stops=(), speed=1.5):
    groups = [(p, [i], []) for i, p in enumerate(parts)]
    return refine_possessions(groups, rows, META, 1, dict(PERIOD, stops=stops), SIDES, [], state(speed=speed))


def test_short_contacts_stay_separate_and_keep_the_original_evidence():
    parts = [Episode(1, 'home', 0, 0.6, controls=1), Episode(1, 'away', 1, 1.7, [dict(kind='shot', start_ms=1200)])]
    a, b = refine(parts, [])
    assert a.reason == 'short_contact' and a.sources == [0]
    assert not b.reason and b.episode.evidence == parts[1].evidence
    assert b.episode.evidence is not parts[1].evidence


def test_flight_clips_to_visible_motion_and_cannot_overwrite_opposition():
    p = Episode(1, 'home', 2, 4, controls=1)
    ball = path(samples(1, 4.7) + samples(4.75, 5, 'B'))
    assert ball.approach(p, 1.25) == 1.25
    assert ball.tail(p, 6) == 4.7
    assert ball.tail(p, 4.5) == 4.5
    assert path(samples(3, 5), [(4.4, 6)]).tail(p, 6) == 4.35
    assert path(samples(4, 4.1) + samples(5, 6)).tail(p, 6) == 4
    assert path([dict(r, interpolated=True) for r in samples(2, 6)]).tail(p, 6) == 4
    p.evidence = [dict(kind='interception', start_ms=2000)]
    assert ball.approach(p, 0) == 2


def test_no_flight_through_a_camera_cut_or_out_of_bounds():
    p = Episode(1, 'home', 1, 3)
    assert path([dict(r, x_m=1) for r in samples(2.2, 2.4)] + samples(3, 4)).tail(p, 5) == 3
    assert path(samples(3, 3.2) + [dict(r, y_m=-0.1) for r in samples(3.25, 4)]).tail(p, 5) == 3


def test_recover_only_moving_control_with_a_neighbor():
    p = Episode(1, 'home', 4, 7, controls=1)
    rows = samples(2, 3, 'A')
    (recovered,) = refine([p], rows, [(1, 3.8)])
    assert recovered.episode.start == 2 and recovered.episode.controls == 2
    assert recovered.edits == ['recovered_start'] and p.start == 4
    (stationary,) = refine([p], rows, [(1, 3.8)], speed=0.1)
    assert stationary.episode.start == 4
    assert not refine([], rows + samples(3.5, 4.7, 'A', 2), [(1, 6)])


def test_return_to_centre_cannot_start_a_possession_even_with_two_tracks():
    rows = samples(1, 2, 'A') + samples(3, 5, 'A', 2)
    brief = Episode(1, 'home', 6, 6.6, controls=1)
    (contact,) = refine([brief], rows, [(1, 5.5)])
    assert contact.reason == 'short_contact'
    active = Episode(1, 'home', 6, 10, controls=2)
    (merged,) = refine([active], rows, [(1, 5.5)])
    assert merged.sources == [0] and merged.episode.start == 1 and merged.episode.end == 10


def pieces():
    return [
        Segment(Episode(1, team, a, b, controls=1, boundary='opponent'), [i], [])
        for i, (team, a, b) in enumerate([('home', 0, 2), ('away', 2.1, 2.6), ('home', 2.7, 6)])
    ]


def test_challenge_is_not_a_completed_pass():
    ball = path(samples(2, 2.7))
    (merged,) = combine(pieces(), ball, [], [])
    assert merged.sources == [0, 2] and merged.deflections == [1]
    parts = pieces()
    parts[1].episode.evidence.append(dict(kind='pass', success=True, start_ms=2200))
    assert len(combine(parts, ball, [], [])) == 3
    assert len(combine(pieces(), path(samples(2, 2.7), [(2.4, 3)]), [], [])) == 3
    assert len(combine(pieces(), ball, [], [(1, 5)])) == 3


def test_keeper_warning_requires_consistent_depth_and_no_identified_keeper():
    actions = [dict(team='A', direction='right')]
    assert suspect_keepers(state(), PERIOD, META, actions) == {7}
    assert not suspect_keepers(state(4.0), PERIOD, META, actions)
    switched = state().with_columns(x_m=pl.when(pl.col('ts') > 8).then(18.0).otherwise(38.0))
    assert not suspect_keepers(switched, PERIOD, META, actions)
    goalkeeper = state().with_columns(role=pl.lit('goalkeeper'), track_id=pl.lit(8, dtype=pl.Int64))
    assert not suspect_keepers(pl.concat([state(), goalkeeper]), PERIOD, META, actions)


def test_keeper_side_conflict_alone_defers_but_bracketed_return_can_join():
    ball = path(samples(2.1, 2.6, 'B', 7))
    (merged,) = keeper_conflicts(pieces(), ball, {7})
    assert merged.edits == ['keeper_return'] and merged.deflections == [1] and merged.sources == [0, 2]
    (single,) = keeper_conflicts(pieces()[1:2], ball, {7})
    assert single.reason == 'keeper_conflict'
    blocked = pieces()
    blocked[0].episode.evidence = [dict(kind='shot')]
    assert len(keeper_conflicts(blocked, ball, {7})) == 3


def test_diagnostics_use_positive_overlap_and_union_of_stops():
    r = dict(side='home', start=1, end=4)
    assert overlaps(r, [dict(r, start=4, end=5), dict(r, side='away'), r]) == dict(
        same_overlaps=1, other_overlaps=1, best_iou=1
    )
    assert stop_share(1, 5, [(0, 2), (1, 3), (4, 6)]) == 0.75
    cases = [
        dict(side=side, status=status, start=i) for side in SIDES.values() for status in ('FP', 'FN') for i in range(30)
    ]
    sample = sample_rows(cases, 'jwh')
    assert sample == sample_rows(cases, 'jwh') and len(sample) == 48
    assert sum(r['status'] == 'FN' for r in sample) == 20


def test_parent_accounting_and_stale_review_protection(tmp_path):
    old = [dict(id=k, side='home', start=i, end=i + 1) for i, k in enumerate(['a', 'c'])]
    before = [dict(match='jwh', predicted=k, kind='possession', status='FP') for k in ('a', 'c')]
    updated = [dict(old[0], end=2, sources=['a', 'b', 'c'], deflections=[], contact_reason='', edits=['continued'])]
    details = [dict(predicted='a', status='FP', change='')]
    rows = list(lineage('jwh', old, updated, before, details))
    assert [r['fp_removed'] for r in rows] == [0, 1]
    path = tmp_path / 'check.csv'
    row = dict(case_id='test', start='1', end='5')
    write_csv(path, [dict(row, verdict='real', extent='ok', note='received')])
    assert len(checked([row], path)) == 1
    with pytest.raises(ValueError):
        checked([dict(row, end='6')], path)
