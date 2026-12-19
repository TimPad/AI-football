"""Frame-level checks using generated images and two synthetic teammates."""

from types import SimpleNamespace

import av
import numpy as np
import polars as pl
import pytest

from aifootball.analytics import pass_review as review
from aifootball.perception import adjacent_frames as adjacent
from aifootball.perception.ball_scale import ring


def test_disks_require_one_center_supported_in_both_channels():
    yy, xx = np.mgrid[:96, :96]

    def disk(x):
        return np.where((xx - x) ** 2 + (yy - 48) ** 2 <= 7**2, 170, 50).astype(np.uint8)

    blue = np.stack([disk(48)] * 4)
    luma = np.stack([disk(48), 255 - disk(48), disk(61), np.full_like(blue[0], 100)])
    uv = np.full((4, 2), 48.0)
    radius = np.full(4, 7.0)
    *_, valid, polarity = ring(blue, uv, radius, paired_luma=luma, with_polarity=True)
    assert valid.tolist() == [True, True, False, False]
    assert polarity[:2].tolist() == [1, 1]
    # The original single-channel fit remains independent.
    assert ring(blue, uv, radius)[-1].all()


@pytest.mark.parametrize('middle', [60, 130, 200])
def test_intervening_frame_must_be_new_on_both_sides(tmp_path, middle):
    path = tmp_path / 'exposures.mkv'
    with av.open(str(path), 'w') as dst:
        st = dst.add_stream('ffv1', rate=50)
        st.width, st.height, st.pix_fmt = 1920, 1080, 'yuv420p'
        for value in (60, 60, 60, middle, 200):
            arr = np.full((1080, 1920), value, np.uint8)
            dst.mux(st.encode(av.VideoFrame.from_ndarray(arr, format='gray')))
        dst.mux(st.encode())
    xy = np.tile([960.0, 540.0], (3, 1))
    direct = np.ones(3, bool)
    fresh = np.array([True, False, True])

    def read(pts, ids):
        return adjacent._exposures(path, np.array(pts), xy, ids, direct, fresh)

    actual = read([0, 0.04, 0.08], [0, 2, 4])
    if middle == 130:
        _, [(i, t, center, gray, blue)] = actual
        assert i == 1 and t == pytest.approx(0.06)
        assert np.array_equal(center, xy[1])
        assert gray.shape == blue.shape == (96, 96)
        assert read([0, 0.04, 0.08], [0, 2, 5]) is None
        assert read([0, 0.043, 0.08], [0, 2, 4]) is None
        fresh[1] = True
        assert read([0, 0.04, 0.08], [0, 2, 4]) is None
    else:
        assert actual is None


def _scene(monkeypatch, case=''):
    # Eighteen slots from departure through reception. Ten usable, three
    # repeated frames with an intervening exposure, five complete misses.
    k = np.arange(38, dtype=np.int32)
    ts = k / 25
    x = np.clip((k - 10) * 0.28, 0, 17 * 0.28)
    missing = [17, 20, 22, 23, 25]
    ball = pl.DataFrame(
        dict(
            frame_id=2 * k,
            ts=ts,
            x_m=x,
            y_m=k * 0.0,
            image_x=500 + 50 * x,
            image_y=np.full(len(k), 540.0),
            interpolated=np.isin(k, missing),
        )
    )
    players = pl.concat(
        [
            ball.select(
                'frame_id',
                'ts',
                track_id=pl.lit(j),
                team=pl.lit('A'),
                role=pl.lit('player'),
                x_m=pl.lit(px),
                y_m=pl.lit(0.0),
                interpolated=pl.lit(False),
            )
            for j, px in [(1, 0.0), (2, x[-1])]
        ]
    )
    if case == 'third':
        players = pl.concat(
            [
                players,
                players.filter((pl.col('track_id') == 1) & (pl.col('frame_id') == 28)).with_columns(
                    track_id=pl.lit(3), x_m=pl.lit(1.7), y_m=pl.lit(1.3), team=pl.lit('B')
                ),
            ]
        )
    tracks = players.select(
        'frame_id',
        'ts',
        'track_id',
        x1=480 + 50 * pl.col('x_m'),
        x2=520 + 50 * pl.col('x_m'),
        y1=pl.lit(400.0),
        y2=pl.lit(540.0),
    )
    owners = players.filter(
        ((pl.col('track_id') == 1) & (pl.col('frame_id') <= 20))
        | ((pl.col('track_id') == 2) & (pl.col('frame_id') >= 54))
    ).select('frame_id', 'ts', 'track_id', 'team')
    if case == 'late':
        tracks = tracks.with_columns(ts=pl.when(pl.col('frame_id') == 24).then(pl.col('ts') + 0.002).otherwise('ts'))
    if case == 'missing_foot':
        tracks = tracks.filter((pl.col('track_id') != 1) | (pl.col('frame_id') != 24))
    if case == 'carry':
        tracks = tracks.with_columns(
            pl.when((pl.col('track_id') == 1) & (pl.col('frame_id') == 24))
            .then(pl.col(col) + 28)
            .otherwise(col)
            .alias(col)
            for col in ('x1', 'x2')
        )

    def extra(segment):
        assert segment.equals(ball)
        registration = np.tile([[0.02, 0, -10], [0, 0.02, -10.8], [0, 0, 1]], (len(k), 1, 1))
        visible = set((2 * k).tolist()) - {2 * i for i in [*missing, 11, 14, 18]}
        if case == 'gap':
            visible -= {42, 48}
        if case == 'short':
            visible -= {54, 56, 58, 60}
        if case == 'already_visible':
            visible |= {22, 28, 36}
        rims = {i: (-1 if case == 'contrast' and i >= 54 else 1) for i in visible}
        hits = {
            2 * i: dict(
                ts=float(ts[i] + 0.02), frame_id=2 * i + 1, xy=np.array([x[i] + 0.14, 0.0]), confidence=0.7, sign=1
            )
            for i in (11, 14, 18)
        }
        if case == 'one':
            hits = {22: hits[22]}
        if case == 'wrong_disk':
            for hit in hits.values():
                hit['sign'] = -1
        if case == 'offset':
            hits[22]['xy'][1] = 0.5
        if case == 'clock':
            hits[22]['ts'] = ts[12]
        if case == 'too_fast':
            hits[22]['ts'] = ts[12] - 0.001
        return segment, visible, rims, hits, registration

    monkeypatch.setattr(review, 'flight_evidence', lambda *args, **kwargs: (set(), {}))
    venue = SimpleNamespace(frame_width=1920, frame_height=1080, calib=None, width_m=20)
    events, after, log = review.review_passes(
        'clip', ball, players, owners, tracks, pl.DataFrame(), venue, [], [], neighbors=extra
    )
    assert np.array_equal(ball['ts'].to_numpy(), ts)
    assert np.array_equal(ball['x_m'].to_numpy(), x)
    assert after.equals(owners)
    return events, log


def test_fresh_neighbors_restore_one_pass_with_original_boundaries(monkeypatch):
    [event], [change] = _scene(monkeypatch)
    assert (event['start_s'], event['end_s']) == (0.4, 1.08)
    assert change['observed'] == 13 and change['bridged'] == 3
    assert change['max_gap_s'] == pytest.approx(0.12)
    proof = change['adjacent']
    assert [r['frame_id'] for r in proof['redetected']] == [23, 29, 37]
    assert proof['departure']['distances_m'] == [0.0, 0.56, 0.84]


@pytest.mark.parametrize(
    'case',
    [
        'gap',
        'short',
        'already_visible',
        'wrong_disk',
        'clock',
        'too_fast',
        'offset',
        'late',
        'one',
        'third',
        'contrast',
        'missing_foot',
        'carry',
    ],
)
def test_unproven_neighbors_do_not_change_events(monkeypatch, case):
    assert _scene(monkeypatch, case) == ([], [])
