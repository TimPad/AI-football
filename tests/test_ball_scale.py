"""Synthetic court and image data for the offline size check."""

import csv
import sys

import numpy as np
import pytest
from scripts.eval_ball_scale import main, replay


@pytest.fixture
def clip():
    # Optical axis meets the floor at depth 20 m. Camera depression 30 degrees.
    intrinsics = np.array([[1200, 0, 960], [0, 1200, 540], [0, 0, 1]])
    floor = np.array([[1, 0, 0], [0, -0.5, 0], [0, np.sqrt(0.75), 20]])
    n = 5
    y, x = np.indices((48, 48))
    image = np.where((x - 24) ** 2 + (y - 24) ** 2 <= 36, 225, 65).astype('uint8')
    votes = np.array([[k, m, w, 951, 531, 969, 549, 0.85] for k in range(n) for w in [192, 256] for m in [0, 1]])
    return dict(
        ts=np.arange(n) * 0.08,
        H=np.tile(np.linalg.inv(intrinsics @ floor), (n, 1, 1)),
        boxes=np.tile([944.0, 524.0, 976.0, 556.0], (n, 1)),
        tiles=np.tile(image, (n, 1, 1)),
        xy=np.zeros((n, 2)),
        repeat=np.zeros(n, dtype=bool),
        votes=votes,
    )


def test_projected_diameter_and_position(clip):
    result = replay(**clip)
    assert len(result) == 5
    for p in result:
        assert p['use'] and p['sectors'] == 8
        assert p['diameter'] == pytest.approx(0.2 * 1200 / (20 - 0.1 / 0.5))
        assert p['zoom'] == 18
        assert (p['u'], p['v']) == pytest.approx((960, 540))


def test_geometry_needs_edge(clip):
    clip['tiles'][:] = 160
    assert {r['status'] for r in replay(**clip)} == {'edge'}


@pytest.mark.parametrize('bad', ['one_model', 'one_scale', 'ambiguous', 'displaced', 'low_zoom'])
def test_zoom_consensus(clip, bad):
    v = clip['votes']
    if bad == 'one_model':
        v[:, 1] = 0
    if bad == 'one_scale':
        v[:, 2] = 192
    if bad == 'ambiguous':
        other = v.copy()
        other[:, [3, 5]] += 25
        clip['votes'] = np.vstack([v, other])
    if bad == 'displaced':
        v[:, [3, 5]] += 7
    if bad == 'low_zoom':
        v[:, 2] = 640
    assert {r['status'] for r in replay(**clip)} == {'no_consensus'}


def test_oversized_zoom_is_rejected_even_with_a_visible_circle(clip):
    clip['votes'][:, 3:7] = clip['boxes'][0]
    assert {r['status'] for r in replay(**clip)} == {'scale'}


def test_leave_normal_box_untouched(clip):
    clip['boxes'][:] = [952, 532, 968, 548]
    assert {r['status'] for r in replay(**clip)} == {'outside_scope'}


@pytest.mark.parametrize('bad', ['time', 'gap', 'repeat', 'jump', 'singular'])
def test_no_shortcuts_to_ground_series(clip, bad):
    if bad == 'time':
        clip['ts'] *= 0.9
    if bad == 'gap':
        clip['ts'][3:] += 0.13
    if bad == 'repeat':
        clip['repeat'][2] = True
    if bad == 'jump':
        clip['xy'][2, 1] = 1.0
    if bad == 'singular':
        clip['H'][2] = 0
    assert not any(r['use'] for r in replay(**clip))


def test_cli_does_not_overwrite_results(clip, tmp_path, monkeypatch):
    file = tmp_path / 'one.npz'
    output = tmp_path / 'edges.tsv'
    np.savez(file, **clip)
    monkeypatch.setattr(sys, 'argv', ['eval_ball_scale.py', str(file), '--output', str(output), '--fit-radius'])
    main()
    with output.open() as stream:
        assert [p['use'] for p in csv.DictReader(stream, delimiter='\t')] == ['True'] * 5
    with pytest.raises(FileExistsError):
        main()
