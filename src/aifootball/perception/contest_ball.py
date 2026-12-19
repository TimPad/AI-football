"""Re-detect a large foreground ball through a short contest at a broken track."""

from itertools import product
from math import dist

import cv2
import numpy as np
import polars as pl

from aifootball.perception.ball import MAX_BALL_SPEED_MS
from aifootball.perception.ball_scale import R, geometry, ring
from aifootball.perception.kick_in import CROP, _crops
from aifootball.perception.pressure import MAX_GAP, _local_motion

TILE = CROP // 2


def _rim(image, point, radius):
    """Refine the YOLO box using a disk of the expected radius in the source image."""
    x, y = np.rint(point).astype(int)
    if min(x, y, CROP - x, CROP - y) < 48 or not 11 < radius <= 22:
        return None
    b, _, r = cv2.split(image[y - 48 : y + 48, x - 48 : x + 48])
    # Blue versus red separates the light ball from wooden flooring. Reject a
    # chromatic edge unless the independent blue intensity edge is also present.
    color = np.clip(b.astype(float) - r + 128, 0, 255).astype(np.uint8)
    field = cv2.GaussianBlur(color, (5, 5), 0).astype(np.float32)
    i = int(np.ceil(radius * 1.6))
    yy, xx = np.mgrid[-i : i + 1, -i : i + 1]
    rho = np.hypot(xx, yy) / radius
    inside, outside = rho <= 0.83, (rho >= 1.15) & (rho <= 1.55)
    kernel = inside / inside.sum() - outside / outside.sum()
    response = cv2.filter2D(field, -1, kernel.astype(np.float32))
    dx, dy = np.rint(point) - point
    search = np.hypot(xx + dx, yy + dy) <= radius
    score = response[48 - i : 49 + i, 48 - i : 49 + i]
    index = np.unravel_index(np.argmax(np.where(search, score, -np.inf)), score.shape)
    delta = np.array([xx[index], yy[index]])
    tiles = np.stack([cv2.resize(t, (48, 48), interpolation=cv2.INTER_AREA) for t in (b, color)])
    _, _, _, _, ok, sign = ring(
        tiles, np.tile((delta + 47.5) / 2, (2, 1)), np.full(2, radius / 2), fixed=True, with_polarity=True
    )
    if (ok & (sign > 0)).all():
        return np.array([x, y]) + delta


def _views(image, *, scales=(0.375, 0.45)):
    # At close range a 22–44px ball is larger than most training examples.
    # Return it to the detector's scale without changing the confidence cut.
    for scale, contrast, flip in product(scales, (False, True), (False, True)):
        resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        pad = (TILE - len(resized)) // 2
        crop = cv2.copyMakeBorder(resized, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        if contrast:
            crop = cv2.convertScaleAbs(crop, alpha=1.5, beta=-20)
        yield scale, flip, crop[:, ::-1].copy() if flip else crop


def _measure(image, origin, matrix, detector, threshold):
    views = list(_views(image))
    candidates = []
    for (scale, flip, _), (boxes, scores) in zip(views, detector([v[2] for v in views]), strict=True):
        for (x, y, w, h), conf in zip(boxes, scores, strict=True):
            if conf < threshold:
                continue
            offset = np.array([(x + w) / 2, (y + h) / 2]) - TILE / 2
            if flip:
                offset[0] *= -1
            uv = offset / scale + CROP / 2
            est, ok, _, ht, d = geometry(matrix[None], (uv + origin)[None])
            if not ok[0] or not ht[0] > R:
                continue
            point = _rim(image, uv, d[0] / 2)
            if point is None:
                continue
            xy, valid, _, _, diam = geometry(matrix[None], (point + origin)[None])
            if valid[0] and dist(est[0], xy[0]) <= 2 * R:
                candidates.append((xy[0], point, diam[0] / 2))
    return candidates


def remeasure(video, registration, venue, get_detector, start, end, center, anchor):
    """The original last ball is the anchor. Empty frames stay in the denominator."""
    data = registration.filter(pl.col('ts').is_between(start - 0.001, end + 0.001)).sort('ts')
    ts = data['ts'].to_numpy()
    if len(ts) < 2 or abs(ts[0] - start) > 0.001 or not (data['status'] == 'ok').all():
        return None
    ids = data['frame_id'].to_list()
    if (
        np.any(np.diff(ts) <= 0)
        or np.any(np.diff(ts) > MAX_GAP)
        or np.any(np.diff(ids) != ids[1] - ids[0])
        or ids[1] <= ids[0]
    ):
        return None
    matrices = venue.H @ data.select([f'h{i}' for i in range(9)]).to_numpy().reshape(-1, 3, 3)
    if not np.isfinite(matrices).all() or np.any(np.linalg.matrix_rank(matrices) != 3):
        return None
    target = ids.index(anchor) if anchor in ids else None
    if target is None:
        return None
    detector = get_detector(TILE)
    if detector is None:
        return None
    samples = {}
    prior = None
    for i, origin, image in _crops(video, ts, np.tile(center, (len(ts), 1)), matrices, venue):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
        with np.errstate(divide='ignore', invalid='ignore'):
            try:
                proposals = _measure(image, origin, matrices[i], detector, max(0.25, venue.conf_ball))
            except np.linalg.LinAlgError:
                return None
        points = []
        for xy, (x, y), radius in proposals:
            if not (0 <= xy[0] <= venue.length_m and 0 <= xy[1] <= venue.width_m):
                continue
            if prior is not None:
                patch = np.s_[y - 48 : y + 48, x - 48 : x + 48]
                if not _local_motion(abs(gray[patch] - prior[patch])):
                    continue
            foot = np.array([x, y + radius]) + origin
            if i == target and dist(foot, center) > 2 * radius:
                continue
            if samples:
                last = next(reversed(samples))
                if dist(samples[last][0], xy) > MAX_BALL_SPEED_MS * (ts[i] - ts[last]):
                    continue
            points.append((xy, foot))
        prior = gray
        if not points or any(dist(p, points[0][0]) > 2 * R for p, _ in points):
            continue
        # All augmentations of one exposure count exactly once.
        samples[i] = np.median(np.array(points), axis=0)
    if target not in samples or 0 not in samples:
        return None
    return ts, ids, samples
