"""Synthetic measurements only, independent of the ball selection code."""

import csv

import pytest
from scripts.camera_validation import validate


def _write(dest, match, points):
    folder = dest / match
    folder.mkdir(exist_ok=True)
    with (folder / 'flights.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['match', 'side', 'id', 'frame_id', 'ts', 'u', 'v', 'estimated'])
        for flight, frame, ts, u, v, estimated in points:
            writer.writerow([match, 'away', flight, frame, ts, u, v, estimated])


def test_stress_test_uses_measured_pixels_and_pools_points(tmp_path):
    # Anchors at 0 and 160 ms predict (4, 3) and (8, 6), giving errors 5 and 10 px.
    # The deliberately wrong estimated point must affect neither anchors nor targets.
    irregular = [
        ('a', 1, 0, 0, 0, 0),
        ('a', 2, 0.04, 7, 7, 0),
        ('a', 3, 0.08, 8, 16, 0),
        ('a', 4, 0.12, 900, 800, 1),
        ('a', 5, 0.16, 16, 12, 0),
    ]
    _write(tmp_path, 'one', reversed(irregular))
    # Two adjacent 280 ms gaps, each hiding six points from the same flight.
    _write(tmp_path, 'two', [('a', i, 100 + i * 0.04, 100 + i, 20 + i * 2, 0) for i in range(15)])
    rows = validate(tmp_path)
    assert rows == [
        dict(match='one', total_flights=1, flights=1, windows=1, points=2, median_px=7.5, p90_px=9.5),
        dict(match='two', total_flights=1, flights=1, windows=2, points=12, median_px=0, p90_px=0),
        dict(match='all', total_flights=2, flights=2, windows=3, points=14, median_px=0, p90_px=3.5),
    ]
    with (tmp_path / 'camera_validation.csv').open(encoding='utf-8-sig', newline='') as file:
        saved = list(csv.DictReader(file))
    assert [r['match'] for r in saved] == ['one', 'two', 'all']
    assert saved[-1]['p90_px'] == '3.5'
    _write(tmp_path, 'one', irregular)
    assert validate(tmp_path) == rows


def test_unsupported_gaps_have_no_error_estimate(tmp_path):
    times = {
        'short': [0, 0.02, 0.04, 0.06],
        'missing': [0.1, 0.14, 0.26, 0.30],
        'one_hidden': [0.34, 0.4, 0.46],
    }
    points = [(name, i, t, 0, 0, 0) for name, group in times.items() for i, t in enumerate(group)]
    points += [('estimated', i, i * 0.04, 0, 0, 1) for i in range(10)]
    _write(tmp_path, 'game', points)
    game, total = validate(tmp_path)
    for row in [game, total]:
        assert row['total_flights'] == 4
        assert row['flights'] == row['windows'] == row['points'] == 0
        assert row['median_px'] is row['p90_px'] is None


def test_duplicate_frames_cannot_inflate_coverage(tmp_path):
    _write(tmp_path, 'game', [('a', 2, 0.08, 5, 1, 0)] * 2)
    with pytest.raises(ValueError, match='repeated measurement'):
        validate(tmp_path)
