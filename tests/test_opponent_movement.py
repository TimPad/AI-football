"""Synthetic movement in camera coordinates. No video, weights, or database."""

import polars as pl
import pytest

from aifootball.analytics.opponent_movement import movement

PITCH = dict(length_m=10, width_m=4, cell_m=1, orientation='camera')


def calculate(rows, windows, *, fps=2, spans=((0, 3), (3, 6)), tracks=None):
    state = pl.DataFrame(rows, schema=['track_id', 'ts', 'x_m', 'y_m', 'interpolated'], orient='row')
    bindings = [dict(track_id=t, player_id=p, start_ms=a, end_ms=b) for t, p, a, b in windows]
    tracks = tracks or [dict(track_id=t, intervals=[[0, 6]]) for t in (1, 2)]
    return movement(state, bindings, tracks, spans, PITCH, fps)


def test_periods_weight_time_and_sum_cells_without_connecting_different_windows():
    values = calculate(
        [
            (1, 0.0, 0, 0, False),
            (1, 0.5, 1, 0, False),
            (1, 1.0, 5, 2, False),
            (1, 1.5, 5, 2, False),
            (1, 2.0, 6, 2, False),
            (1, 2.5, 7, 2, False),
            (1, 3.0, 9, 3, False),
            (1, 3.5, 10, 4, False),
            (2, 4.0, 7, 2, False),
            (2, 4.5, 7, 2, False),
            (2, 5.0, 8, 2, False),
            (2, 5.5, 9, 2, False),
        ],
        [(1, 'a', 0, 1000), (1, 'a', 1000, 4000), (2, 'a', 4000, 5000), (2, 'b', 5000, 6000)],
    )
    one, two = values['a']['period_metrics'].values()
    total = values['a']['metrics']
    assert one['distance_m'] == 3 and one['observed_s'] == 2 and one['m_per_min'] == 90
    assert two['distance_m'] == 1.41 and two['observed_s'] == 1
    assert two['heatmap_s'][9][3] == 0.5
    assert total['distance_m'] == 4.41 and total['observed_s'] == 3 and total['m_per_min'] == 88.2
    assert total['heatmap_s'][7][2] == 1 and sum(map(sum, total['heatmap_s'])) == 3
    assert values['b']['metrics']['distance_m'] == 1 and list(values['b']['period_metrics']) == ['2']
    assert values['b']['metrics']['sprints'] is None


def test_reject_interpolation_outside_pitch_excess_speed_and_missing_frame_without_bridging():
    rows = [(1, i / 4, x, 1, i == 2) for i, x in enumerate([0, 1, 2, 3, 7, 8, 11, 9, 8, 7]) if i != 8]
    a = calculate(rows, [(1, 'a', 0, 3000)], fps=4)['a']
    assert list(a['period_metrics']) == ['1']
    assert a['metrics']['observed_s'] == 0.5 and a['metrics']['distance_m'] == 2
    assert a['metrics']['heatmap_s'][1][1] == a['metrics']['heatmap_s'][8][1] == 0.25


def test_disjoint_track_intervals_playing_spans_and_singletons_do_not_add_phantom_travel():
    rows = [(1, i / 2, i, 0, False) for i in range(9)]
    tracks = [dict(track_id=1, intervals=[[0, 1], [1.5, 2.5], [3, 5]])]
    a = calculate(rows, [(1, 'a', 0, 4100)], tracks=tracks, spans=((0.5, 2.5), (4, 6)))['a']
    assert a['metrics']['distance_m'] == 1 and a['metrics']['observed_s'] == 0.5
    assert list(a['period_metrics']) == ['1']
    assert calculate(rows, [(1, 'a', 0, 500)]) == {}
    assert calculate(rows, []) == {}


def test_reduced_cadence_keeps_tail_and_ignores_jitter():
    rows = [(1, i / 12, x, 1, False) for i, x in enumerate([0.0, 0.3, 0.1, 0.3, 0.0, 0.2, 0.4])]
    m = calculate(rows, [(1, 'a', 0, 750)], fps=12)['a']['metrics']
    assert m['distance_m'] == 0.4 and m['observed_s'] == 0.5


def test_duplicate_time_is_not_resolved_arbitrarily():
    with pytest.raises(ValueError, match='duplicate'):
        calculate([(1, 0.0, 0, 0, False), (1, 0.0, 1, 1, False)], [(1, 'a', 0, 1000)])


def test_short_impossible_switch_is_excluded_before_averaging():
    rows = [(1, i / 10, 1, 1, False) for i in range(20)] + [(2, i / 10, 9, 3, False) for i in range(20, 25)]
    a = calculate(rows, [(2, 'a', 2000, 2800), (1, 'a', 0, 2000)], fps=10)['a']['metrics']
    assert a['observed_s'] == 1.9 and a['distance_m'] == 0 and a['heatmap_s'][9][3] == 0


def test_an_isolated_kit_sample_is_not_enough_for_movement():
    rows = [(1, i / 10, 1, 1, False) for i in range(24)]
    values = calculate(
        rows, [(1, 'a', 0, 600), (1, 'b', 600, 1200), (1, 'a', 1300, 1800), (1, 'a', 1800, 2300)], fps=10
    )
    assert list(values) == ['a']
    assert values['a']['metrics']['observed_s'] == 0.8
