"""Synthetic gap reconstruction and leakage checks."""

from copy import deepcopy

import polars as pl
import pytest
from scripts.check_ball_gaps import evaluate, metrics

from aifootball.analytics.ball_gaps import fill_gaps


def sample(frame, *, team='A', track=4, step=1, x=None, y=6):
    return dict(
        frame_id=frame * step,
        ts=frame / 10,
        team=team,
        track_id=track,
        interpolated=False,
        x_m=10 + frame / 2 if x is None else x,
        y_m=y,
        period=1,
    )


def scene(frames, step=1):
    return dict(
        samples=[sample(i, step=step) for i in frames],
        state=pl.DataFrame([dict(sample(i, step=step), role='player') for i in range(31)]),
        meta=dict(fps=10, length=40, width=20, replays=[]),
        period=dict(span=[0, 3], stops=[]),
        side_map={'A': 'away', 'B': 'home'},
    )


@pytest.mark.parametrize('step', [1, 2])
def test_carrier_requires_one_continuously_visible_track(step):
    data = scene([0, 1, 2, 12, 13, 14], step=step)
    before = deepcopy(data['samples'])
    points = fill_gaps(**data)
    assert len(points) == 9 and data['samples'] == before
    assert {r['method'] for r in points} == {'carrier'}
    assert all(r['interpolated'] and r['team'] == 'A' and r['track_id'] == 4 for r in points)
    assert [(r['frame_id'], r['start'], r['end']) for r in points] == [(i * step, 0.2, 1.2) for i in range(3, 12)]
    assert [r['x_m'] for r in points] == pytest.approx([sample(i)['x_m'] for i in range(3, 12)])
    data['state'] = data['state'].with_columns(interpolated=pl.col('frame_id') == 5 * step)
    fallback = fill_gaps(**data)
    assert all(r['track_id'] is None for r in fallback)


@pytest.mark.parametrize(
    'error', ['jump', 'outside', 'long', 'pause', 'replay', 'opponent', 'period', 'unknown_team', 'drift']
)
def test_impossible_or_ambiguous_gap_is_left_blank(error):
    data = scene([1, 5])
    a, b = data['samples']
    if error == 'jump':
        b['x_m'] = 30
    elif error == 'outside':
        b['y_m'] = -1
    elif error == 'long':
        data['samples'] = [a, sample(18)]
    elif error == 'pause':
        data['period']['stops'] = [[0.2, 0.3]]
    elif error == 'replay':
        data['meta']['replays'] = [[0.15, 0.18]]
    elif error == 'opponent':
        b.update(team='B', track_id=5)
    elif error == 'period':
        b['period'] = 2
    elif error == 'unknown_team':
        b['team'] = 'X'
    elif error == 'drift':
        b['frame_id'] = 6
    assert not fill_gaps(**data)


def test_no_extrapolation_or_recursion_from_cached_estimates():
    data = scene([0, 1, 2, 5])
    expected = fill_gaps(**data)
    assert len(expected) == 2
    data['samples'].insert(3, dict(sample(3), x_m=39, interpolated=True, team='B'))
    assert fill_gaps(**data) == expected
    data['samples'][-1]['interpolated'] = True
    assert not fill_gaps(**data)


def test_motion_uses_endpoint_velocities_but_never_manufactures_carrier():
    data = scene([0, 1, 2, 8, 9, 10])
    for r in data['samples']:
        # A curved pass rises from the chord, then approaches the receiver.
        r.update(team=None, track_id=None, y_m=6 - abs(r['ts'] - 0.5) * 3)
    points = fill_gaps(**data)
    assert len(points) == 5
    assert all(r['team'] is None and r['track_id'] is None and r['method'] == 'motion' for r in points)
    assert points[2]['y_m'] > data['samples'][2]['y_m']
    assert points[2]['x_m'] == pytest.approx(12.5)


def test_pass_between_teammates_does_not_assign_a_specific_owner():
    data = scene([1, 5])
    data['samples'][-1]['track_id'] = 9
    points = fill_gaps(**data)
    assert len(points) == 3
    assert all(r['team'] == 'A' and r['track_id'] is None and r['method'] == 'linear' for r in points)


def test_evaluation_hides_coordinates_and_drops_cached_owner_hints():
    data = scene(range(31))
    reference = list(evaluate(**data))
    assert reference
    data['samples'][1].update(y_m=9, team='B', track_id=300)
    # Corrupt the masked position and both retained owners. Only the error at
    # the modified point may change, never the estimate or coverage.
    data['samples'][0].update(team='B', track_id=300)
    data['samples'][2].update(team=None, track_id=None)
    data['samples'].insert(1, dict(sample(1), y_m=2, interpolated=True))
    after = list(evaluate(**data))
    assert len(reference) == len(after)
    assert after[1:] == reference[1:]
    assert after[0]['error'] == pytest.approx(3)
    assert after[0]['method'] == 'carrier'
    paired = metrics('example', [after[0], dict(after[1], error=None, method='', linear=100)])
    assert paired['linear_mean_m'] == 3 and paired['coverage'] == 0.5


def test_long_gap_needs_additional_measured_support_and_continuous_player():
    data = scene([0, 1, 2, 3, 20, 21, 22])
    estimates = fill_gaps(**data)
    assert len(estimates) == 16 and {r['method'] for r in estimates} == {'long_carrier'}
    assert not fill_gaps(**dict(data, samples=data['samples'][2:6]))
    assert not fill_gaps(**dict(data, state=data['state'].filter(pl.col('frame_id') != 12)))
    assert not fill_gaps(**scene([0, 1, 2, 3, 25, 26, 27]))
