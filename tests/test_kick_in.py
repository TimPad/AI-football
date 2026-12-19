"""Reprojection and source-image tests. No weights or match footage are needed."""

from types import SimpleNamespace

import av
import numpy as np
import polars as pl
import pytest

from aifootball.perception import kick_in


def camera():
    intrinsic = np.array([[1200, 0, 960], [0, 1200, 540], [0, 0, 1]])
    floor = np.array([[1, 0, 0], [0, -0.5, 0], [0, np.sqrt(0.75), 20]])
    return SimpleNamespace(
        H=np.linalg.inv(intrinsic @ floor),
        frame_height=1080,
        frame_width=1920,
        length_m=40,
        width_m=20,
        overlay=(),
        conf_ball=0.25,
    )


def test_native_crop_uses_pts_and_pitch_mask(tmp_path, monkeypatch):
    venue = camera()
    path = tmp_path / 'source.mkv'
    with av.open(str(path), 'w') as dst:
        stream = dst.add_stream('ffv1', rate=25)
        stream.width, stream.height, stream.pix_fmt = 1920, 1080, 'yuv420p'
        for i in range(4):
            pic = np.full((1080, 1920), 50 + i * 25, np.uint8)
            dst.mux(stream.encode(av.VideoFrame.from_ndarray(pic, format='gray')))
        dst.mux(stream.encode())
    mask = np.full((1080, 1920), 255, np.uint8)
    mask[:, :800] = 0
    monkeypatch.setattr(kick_in, 'frame_keep_mask', lambda *args: mask)
    centers = np.array([[960, 540], [960, 540], [1918, 1079]])
    H = np.array([venue.H] * 3)
    # No nearest-neighbour substitution for 0.045.
    a, b = list(kick_in._crops(path, np.array([0, 0.045, 0.12]), centers, H, venue))
    assert a[:2] == (0, (640, 220)) and b[:2] == (2, (1280, 440))
    assert a[2].shape == b[2].shape == (640, 640, 3)
    assert np.all(a[2][:, :160] == 114)
    assert a[2][300, 300, 0] < b[2][300, 300, 0]


def test_detection_matches_prediction_and_independently_measured_rim():
    H = camera().H
    c = np.array([960.0, 534.0])
    xy = kick_in.geometry(H[None], c[None])[0][0]
    box = np.array([[310.0, 310.0, 330.0, 330.0]])

    def find(conf=0.25, boxes=box, pred=xy, rim=xy):
        return kick_in._locate(boxes, np.full(len(boxes), conf), (640, 214), c, 6, H, pred, rim, 0.25)

    point, score = find()
    np.testing.assert_allclose(point, xy)
    assert score == 0.25
    assert find(0.2499) is None
    assert find(boxes=np.repeat(box, 2, axis=0)) is None
    assert find(boxes=box + 16) is None
    assert find(pred=xy + [0.21, 0]) is None
    assert find(rim=xy + [0, 0.21]) is None
    assert find(boxes=box[:0]) is None


@pytest.mark.parametrize(
    'bad',
    ['', 'missing', 'ambiguous', 'no_registration', 'stale', 'singular', 'repeat', 'no_rim', 'no_weights', 'shift'],
)
def test_gap_requires_registered_pixels_and_a_fresh_detection(monkeypatch, bad):
    venue = camera()
    idx = np.arange(7, dtype=np.int32)
    ts = idx / 25
    b = pl.DataFrame(
        dict(
            frame_id=idx,
            ts=ts,
            x_m=np.zeros(7),
            y_m=np.ones(7),
            image_x=[960.0] * 3 + [None] + [960.0] * 3,
            image_y=[550.0] * 3 + [None] + [550.0] * 3,
            interpolated=idx == 3,
        )
    )
    raw = b.filter(~pl.col('interpolated')).select(
        'frame_id', 'image_x', 'image_y', cls=pl.lit('ball'), y1=pl.lit(518.0), y2=pl.lit(550.0)
    )
    reg = b.select('frame_id', 'ts', status=pl.lit('ok'), **{f'h{i}': pl.lit(x) for i, x in enumerate(np.eye(3).flat)})
    if bad == 'missing':
        raw = raw.slice(1)
    if bad == 'ambiguous':
        raw = pl.concat([raw, raw.head(1)])
    if bad == 'no_registration':
        reg = reg.filter(pl.col('frame_id') != 3)
    if bad == 'stale':
        reg = reg.with_columns(ts=pl.col('ts') + 0.002)
    if bad == 'singular':
        reg = reg.with_columns(h0=pl.lit(0.0))

    def fit(video, pts, uv, radius, ix, *, local_motion, fixed):
        assert local_motion and fixed and np.allclose(uv[:, 0], 960, atol=0.01)
        assert np.all(abs(uv[:, 1] - 534) < 1)
        keep = np.ones(len(pts), bool)
        fresh = keep.copy()
        if bad == 'repeat':
            fresh[3] = False
        if bad == 'no_rim':
            keep[3] = False
        return radius, keep, fresh, np.ones(len(pts), np.int8)

    def crops(video, times, uv, H, venue):
        assert times.tolist() == [0.12]
        yield 0, (640, 214), np.zeros((640, 640, 3), np.uint8)

    def predict(images):
        assert len(images) == 1
        return [(np.array([[307.0, 307.0, 333.0, 333.0]]) + (40 if bad == 'shift' else 0), np.array([0.86]))]

    monkeypatch.setattr(kick_in, '_fit_rims', fit)
    monkeypatch.setattr(kick_in, '_crops', crops)
    result = kick_in.kick_in_track('source', b, raw, reg, venue, lambda: None if bad == 'no_weights' else predict)
    if bad in ('missing', 'ambiguous', 'no_registration', 'stale', 'singular'):
        assert result is None
        return
    local, visible, signs, confirmed = result
    assert b['interpolated'][3] and b['image_y'][3] is None
    if bad:
        assert not confirmed and local['interpolated'][3] and 3 not in visible and 3 not in signs
    else:
        assert confirmed == {3: 0.86} and not local['interpolated'][3]
        assert 3 in visible and signs[3] == 1
        assert abs(local['y_m'][3]) < 0.1
