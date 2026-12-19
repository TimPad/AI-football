"""Measure intervening exposures without duplicating frames or moving a contact."""

from collections import deque

import numpy as np

from aifootball.perception.ball_scale import R, geometry, ring
from aifootball.perception.kick_in import _crops, _locate, projected_track, projected_window
from aifootball.perception.pressure import _local_motion, _tiles


def _patch(frame, uv):
    x, y = np.rint(uv).astype(int) - 48
    if not (0 <= x <= 1824 and 0 <= y <= 984):
        return None
    plane = frame.planes[0]
    gray = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)
    return gray[y : y + 96, x : x + 96]


def _blue(frame, uv):
    x, y = np.rint(uv).astype(int) - 48
    return frame.to_ndarray(format='bgr24')[y : y + 96, x : x + 96, 0].copy()


def _exposures(video, pts, uv, ids, direct, fresh):
    """The middle frame must be distinct from both neighbours at identical pixels."""
    import av

    blue = np.zeros((len(pts), 96, 96), np.uint8)
    extra = []
    with av.open(str(video)) as src:
        stream = src.streams.video[0]
        stream.thread_count = 2
        origin = stream.start_time or 0
        unit = float(stream.time_base)
        src.seek(int(max(0, pts[0] - 0.25) / unit) + origin, stream=stream)
        recent = deque(maxlen=3)
        for frame in src.decode(stream):
            if frame.pts is None or (frame.width, frame.height, frame.format.name) != (1920, 1080, 'yuv420p'):
                return None
            t = (frame.pts - origin) * unit
            if t > pts[-1] + 0.001:
                break
            recent.append((t, frame))
            j = int(np.searchsorted(pts, t - 0.001))
            if j == len(pts) or abs(pts[j] - t) > 0.001 or not (direct[j] and fresh[j]):
                continue
            blue[j] = _blue(frame, uv[j])
            i = j - 1
            if i < 1 or (direct[i] and fresh[i]) or ids[j] - ids[i] != 2 or len(recent) != 3:
                continue
            (ta, a), (tb, b), _ = recent
            if abs(ta - pts[i]) > 0.001 or abs(tb - (ta + t) / 2) > 0.001 or not ta < tb < t:
                continue
            center = (uv[i] + uv[j]) / 2
            patches = [_patch(f, center) for f in (a, b, frame)]
            if any(p is None for p in patches):
                continue
            mid = patches[1].astype(np.int16)
            if all(_local_motion(abs(mid - other)) for other in (patches[0], patches[2])):
                extra.append((i, tb, center, patches[1].copy(), _blue(b, center)))
    if extra:
        return blue, extra


def _disks(gray, blue, uv, radius, matrices, xy):
    """Require a physical rim in luma and in the same colour plane across the pass."""
    center, _, _, _, valid, sign = ring(
        blue, uv - uv.round() + 48, radius, fixed=True, with_polarity=True, paired_luma=gray
    )
    measured = geometry(matrices, center + uv.round() - 48)[0]
    good = valid & (np.linalg.norm(measured - xy, axis=1) <= 2 * R)
    return np.where(good, sign, 0), measured


def adjacent_track(video, sample, raw, registration, venue, get_detector):
    window = projected_window(sample, raw, registration, venue)
    if window is None:
        return None
    pts, H, inverse, xy, uv, radius, direct = window
    local = projected_track(sample, pts, inverse, xy, direct)
    if local is None:
        return None
    ids = sample['frame_id'].to_list()
    gray, fresh = _tiles(video, pts, uv, local_motion=True)
    pixels = _exposures(video, pts, uv, ids, direct, fresh)
    if pixels is None:
        return None
    blue, extra = pixels
    signs, _ = _disks(gray, blue, uv, radius, H, xy)
    visible = {ids[i] for i in np.flatnonzero(fresh & direct)}
    rims = {ids[i]: int(signs[i]) for i in np.flatnonzero(fresh & direct & (signs != 0))}
    ix, times, centers, y, b = map(np.asarray, zip(*extra, strict=True))
    # Registration exists on both sides only. Reject camera movement that
    # would shift the estimated point by more than a ball radius.
    matrices = (H[ix] + H[ix + 1]) / 2
    try:
        predicted, ok, _, ht, d = geometry(matrices, centers)
        displacement = geometry(H[ix], centers)[0] - geometry(H[ix + 1], centers)[0]
        polarity, fits = _disks(y, b, centers, d / 2, matrices, predicted)
    except np.linalg.LinAlgError:
        return None
    valid = ok & (ht > R) & (np.linalg.norm(displacement, axis=1) <= R) & (polarity != 0)
    candidates = np.flatnonzero(valid)
    detector = get_detector() if len(candidates) else None
    if detector is None:
        return None
    confirmed = {}
    for k, origin, crop in _crops(video, times[candidates], centers[candidates], matrices[candidates], venue):
        j = candidates[k]
        boxes, scores = detector([crop])[0]
        hit = _locate(boxes, scores, origin, centers[j], d[j] / 2, matrices[j], predicted[j], fits[j], venue.conf_ball)
        if hit is None:
            continue
        i = ix[j]
        confirmed[ids[i]] = dict(
            frame_id=ids[i] + 1, ts=float(times[j]), xy=hit[0], confidence=hit[1], sign=int(polarity[j])
        )
    return local, visible, rims, confirmed, H
