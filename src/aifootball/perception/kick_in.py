"""Reproject a short kick-in hypothesis without changing the saved ball track."""

import numpy as np
import polars as pl

from aifootball.geometry.registration import overlay_mask
from aifootball.perception.ball import MAX_BALL_SPEED_MS
from aifootball.perception.ball_detect import FILL_BGR, frame_keep_mask, ptz_search_region_m
from aifootball.perception.ball_scale import R, edge_speeds, geometry
from aifootball.perception.pressure import MAX_GAP, _fit_rims

CROP = 640


def _project(matrix, xy):
    p = (matrix @ np.column_stack((xy, np.ones(len(xy))))[:, :, None])[:, :, 0]
    return p[:, :2] / p[:, 2:]


def _crops(video, pts, centers, matrices, venue):
    """Same mask and native pixels as the original detector, recentered over each gap."""
    import av

    shape = venue.frame_height, venue.frame_width
    region = ptz_search_region_m(venue.H, venue.length_m, venue.width_m)
    overlay = overlay_mask(shape, venue.overlay)
    with av.open(str(video)) as src:
        stream = src.streams.video[0]
        stream.thread_count = 2
        origin = stream.start_time or 0
        unit = float(stream.time_base)
        src.seek(int(max(0, pts[0] - 0.25) / unit) + origin, stream=stream)
        j = 0
        for frame in src.decode(stream):
            if frame.pts is None:
                continue
            t = (frame.pts - origin) * unit
            while j < len(pts) and pts[j] < t - 0.001:
                j += 1
            if j == len(pts):
                break
            if abs(pts[j] - t) <= 0.001 and (frame.height, frame.width) == shape:
                x, y = np.clip(np.rint(centers[j]).astype(int) - CROP // 2, 0, np.array(shape[::-1]) - CROP)
                keep = frame_keep_mask(matrices[j], region, shape, overlay)
                patch = frame.to_ndarray(format='bgr24')[y : y + CROP, x : x + CROP].copy()
                patch[keep[y : y + CROP, x : x + CROP] == 0] = FILL_BGR
                yield j, (x, y), patch
                j += 1


def _locate(boxes, scores, origin, center, radius, H, prediction, rim, threshold):
    """Require a single new detection consistent with BOTH independent position estimates."""
    uv = (boxes[:, :2] + boxes[:, 2:]) / 2 + origin
    near = (scores >= threshold) & (np.linalg.norm(uv - center, axis=1) <= 2 * radius)
    if near.sum() != 1:
        return None
    xy, valid, _, height, _ = geometry(H[None], uv[near])
    errors = np.linalg.norm(xy - [prediction, rim], axis=1)
    if valid[0] and height[0] > R and np.all(errors <= 2 * R):
        return xy[0], float(scores[near][0])


def projected_window(sample, raw, registration, venue):
    """A detector box may include several pixels of floor. Intersect its centre ray at z=R."""
    keys = ['frame_id', 'image_x', 'image_y']
    boxes = raw.filter(pl.col('cls') == 'ball').select(*keys, cy=(pl.col('y1') + pl.col('y2')) / 2)
    cols = [f'h{i}' for i in range(9)]
    valid = registration.filter(pl.col('status') == 'ok').select('frame_id', pl.col('ts').alias('pts'), *cols)
    rows = (
        sample.join(boxes.filter(pl.len().over(keys) == 1), on=keys, how='left').join(valid, on='frame_id').sort('ts')
    )
    pts = rows['pts'].to_numpy()
    if not rows['frame_id'].equals(sample['frame_id']) or np.any(abs(pts - rows['ts'].to_numpy()) > 0.001):
        return None
    H = venue.H @ rows.select(cols).to_numpy().reshape(-1, 3, 3)
    direct = ~rows['interpolated'].to_numpy()
    uv = rows.select('image_x', 'cy').to_numpy().astype(float)
    if not (direct[0] and direct[-1] and np.isfinite(uv[direct]).all() and np.isfinite(H).all()):
        return None
    if np.any(np.linalg.matrix_rank(H) != 3) or np.any(np.diff(pts) <= 0) or np.any(np.diff(pts) > MAX_GAP):
        return None
    with np.errstate(divide='ignore', invalid='ignore'):
        try:
            inverse = np.linalg.inv(H)
            xy, ok, _, ht, _ = geometry(H, uv)
            # Missing positions only suggest where to look in the source frame.
            for axis in (0, 1):
                xy[~direct, axis] = np.interp(pts[~direct], pts[direct], xy[direct, axis])
            floor = _project(inverse, xy)
            uv[~direct] = floor[~direct]
            uv[~direct, 1] -= geometry(H, floor)[-1][~direct] / 2
            radius = geometry(H, uv)[-1] / 2
        except np.linalg.LinAlgError:
            return None
    if not (ok & (ht > R) & (radius >= 3) & (radius <= 11)).all() or not np.isfinite(uv).all():
        return None
    return pts, H, inverse, xy, uv, radius, direct


def projected_track(sample, pts, inverse, xy, direct):
    if not np.isfinite(xy).all() or np.any(edge_speeds(pts, xy) > MAX_BALL_SPEED_MS):
        return None
    floor = _project(inverse, xy)
    return sample.with_columns(
        x_m=pl.Series(xy[:, 0]),
        y_m=pl.Series(xy[:, 1]),
        image_x=pl.Series(floor[:, 0]),
        image_y=pl.Series(floor[:, 1]),
        interpolated=pl.Series(~direct),
    )


def kick_in_track(video, sample, raw, registration, venue, get_detector):
    window = projected_window(sample, raw, registration, venue)
    if window is None:
        return None
    pts, H, inverse, xy, uv, radius, direct = window
    # Use the physical radius only, even when a shoe or line would fit a different scale.
    fitted = uv.copy()
    _, good, fresh, sign = _fit_rims(video, pts, fitted, radius, np.arange(len(sample)), local_motion=True, fixed=True)
    measured = geometry(H, fitted)[0]
    good &= fresh & (np.linalg.norm(measured - xy, axis=1) <= 2 * R)
    gaps = np.flatnonzero(good & ~direct)
    detector = get_detector() if len(gaps) else None
    ids = sample['frame_id'].to_list()
    confirmed = {}
    if detector is not None:
        for j, origin, crop in _crops(video, pts[gaps], uv[gaps], H[gaps], venue):
            i = gaps[j]
            boxes, scores = detector([crop])[0]
            match = _locate(boxes, scores, origin, uv[i], radius[i], H[i], xy[i], measured[i], venue.conf_ball)
            if match is not None:
                xy[i], confirmed[ids[i]] = match
                direct[i] = True
    track = projected_track(sample, pts, inverse, xy, direct)
    if track is None:
        return None
    visible = {ids[i] for i in np.flatnonzero(fresh & direct)}
    signs = {ids[i]: int(sign[i]) for i in np.flatnonzero(good & direct)}
    return track, visible, signs, confirmed
