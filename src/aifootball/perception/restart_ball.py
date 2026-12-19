"""Measure the start of a restart on the source clock without editing possession."""

from math import dist

import cv2
import numpy as np
import polars as pl

from aifootball.perception.ball_scale import R, geometry
from aifootball.perception.contest_ball import TILE, _rim, _views
from aifootball.perception.kick_in import CROP, _crops, _project
from aifootball.perception.pressure import MAX_GAP, MIN_OBS


def _locate(image, origin, matrix, detector, threshold, sideline, spot=None):
    # The near touchline needs a smaller image of the ball than midfield.
    views = list(_views(image, scales=(0.25, 0.30) if sideline else (0.375, 0.45)))
    points = []
    for (scale, flip, _), (boxes, scores) in zip(views, detector([v[2] for v in views]), strict=True):
        for (x, y, w, h), conf in zip(boxes, scores, strict=True):
            if conf < threshold:
                continue
            offset = np.array([(x + w) / 2, (y + h) / 2]) - TILE / 2
            if flip:
                offset[0] *= -1
            uv = offset / scale + CROP / 2
            # Before the first rolling observation only seek the stationary
            # ball on the centre mark. Remote detections are unrelated.
            if spot is not None:
                pos, valid, _, ht, _ = geometry(matrix[None], (uv + origin)[None])
                if not valid[0] or not ht[0] > R or dist(pos[0], spot) > 2 * R:
                    continue
            if sideline:
                radius = geometry(matrix[None], (uv + origin)[None])[-1][0] / 2
                uv = _rim(image, uv, radius)
                if uv is None:
                    continue
            points.append(uv)
    if len(points) < 2:
        return None
    center = np.rint(np.median(points, axis=0)).astype(int)
    xy, ok, _, ht, d = geometry(matrix[None], (center + origin)[None])
    if not ok[0] or not ht[0] > R or not 3 <= d[0] / 2 <= 22 or any(dist(p, center) > d[0] / 2 for p in points):
        return None
    return xy[0], center, d[0] / 2


def _follow(images, matrices, detections):
    """Match the set ball in both directions. Bound drift by its measured court position."""
    if len(detections) < 2:
        return {}
    seed = sorted(detections)[len(detections) // 2]
    base, center, radius = detections[seed]
    if any(dist(p, base) > R for p, _, _ in detections.values()):
        return {}
    result = detections.copy()
    s = round(radius)
    for step in (1, -1):
        a, b = center
        for i in range(seed + step, len(images) if step > 0 else -1, step):
            origin, image = images[i]
            prior = images[i - step][1]
            template = prior[b - s : b + s + 1, a - s : a + s + 1]
            pos = _project(np.linalg.inv(matrices[i : i + 1]), base[None])[0] - origin - [0, radius]
            if not np.isfinite(pos).all() or np.min(np.minimum(pos, CROP - pos)) <= 2 * s + 1:
                break
            x, y = np.rint(pos).astype(int)
            window = image[y - 2 * s : y + 2 * s + 1, x - 2 * s : x + 2 * s + 1]
            _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED))
            loc = np.array([x - s + u, y - s + v])
            if i in detections:
                if dist(loc, detections[i][1]) > radius / 2:
                    return {}
                a, b = detections[i][1]
                continue
            if score < 0.8:
                break
            xy, valid, _, ht, d = geometry(matrices[i : i + 1], (loc + origin)[None])
            if not valid[0] or not ht[0] > R or dist(xy[0], base) > R or not 11 < d[0] / 2 <= 22:
                break
            result[i] = xy[0], loc, d[0] / 2
            a, b = loc
    return result


def measure_restart(video, registration, venue, get_detector, start, end, center, *, sideline, launch=None):
    data = registration.filter(pl.col('ts').is_between(start - 0.001, end + 0.001)).sort('ts')
    ts = data['ts'].to_numpy()
    ids = data['frame_id'].to_list()
    if (
        len(ts) < MIN_OBS
        or not (data['status'] == 'ok').all()
        or np.any(np.diff(ts) <= 0)
        or np.any(np.diff(ts) > MAX_GAP)
        or ids[1] <= ids[0]
        or np.any(np.diff(ids) != ids[1] - ids[0])
    ):
        return None
    H = venue.H @ data.select([f'h{i}' for i in range(9)]).to_numpy().reshape(-1, 3, 3)
    if not np.isfinite(H).all() or np.any(np.linalg.matrix_rank(H) != 3):
        return None
    detector = get_detector(TILE)
    if detector is None:
        return None
    centers = np.tile(center, (len(ts), 1))
    spot_until = 0
    if launch is not None:
        first_frame, stationary, rolling = launch
        if first_frame not in ids or ids[0] == first_frame:
            return None
        # The exposure just before the first rolling detection may already
        # show a moving ball. Search it near that detection, off the spot.
        spot_until = ids.index(first_frame) - 1
        centers[:spot_until] = stationary
        centers[spot_until] = rolling
    frames = list(_crops(video, ts, centers, H, venue))
    if len(frames) != len(ts):
        return None
    images = [(o, p) for _, o, p in frames]
    found = {}
    with np.errstate(divide='ignore', invalid='ignore'):
        try:
            for i, origin, p in frames:
                spot = (venue.length_m / 2, venue.width_m / 2) if i < spot_until else None
                value = _locate(p, origin, H[i], detector, max(0.25, venue.conf_ball), sideline, spot)
                if value is not None:
                    found[i] = value
            if sideline:
                found = _follow(images, H, found)
        except np.linalg.LinAlgError:
            return None
    return ts, ids, {i: (xy, uv + images[i][0] + [0, r]) for i, (xy, uv, r) in sorted(found.items())}
