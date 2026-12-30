"""Retest a low shot with a missed observation at the start of its flight.

The clock of the replay and its camera stay fixed. Only accept a correction
when both the delayed kick and the outgoing image streak are measurable.
"""

import numpy as np
from kit_motion import norm
from scipy.optimize import least_squares


def pixels(cam, x):
    xy = cam[..., :3] @ x[..., None] + cam[..., 3:]
    return xy[..., :2, 0] / xy[..., 2:3, 0]


def intersect(cam, uv, y=0.105):
    a = cam[:2] - uv[:, None] * cam[2:3]
    x, z = np.linalg.solve(a[:, [0, 2]], -a[:, 3] - y * a[:, 1])
    return np.array([x, y, z])


def shot_windows(ball, cam, frames, det, fps):
    for i in range(2, len(ball) - round(0.45 * fps)):
        start = i + 1
        if frames[i]['st'] != 2 or frames[start]['st'] != 1:
            continue
        incoming = ball[i] - ball[i - 1]
        outgoing = ball[start] - ball[i]
        if not (10 < fps * norm(outgoing) < 33 and fps * norm(incoming) < 7 and ball[i, 1] < 0.14):
            continue
        if norm(outgoing - incoming) * fps < 7:
            continue
        for obs in det.get(str(start), []):
            uv = np.asarray(obs[:2])
            if obs[2] < 0.48 or norm(pixels(cam[start], ball[start]) - uv) < 25:
                continue
            try:
                pos = intersect(cam[start], uv)
            except np.linalg.LinAlgError:
                continue
            if not np.all(np.isfinite(pos)):
                continue
            if norm(pos - ball[i] - incoming) > 0.135:
                continue
            stop = next(
                (
                    k
                    for k in range(start + round(0.31 * fps), min(len(ball), start + round(0.46 * fps)))
                    if frames[k]['st'] == 2
                ),
                None,
            )
            if stop is None or ball[start : stop + 1, 1].max() > 0.22:
                continue
            if np.min(np.diff(ball[start : stop + 1], axis=0) @ outgoing) < 0.035:
                continue
            yield start, stop, pos
            break


def arc(start, end, count, fps, lag, drag, lift):
    """Straight horizontal shot with impact between samples, fixed endpoints."""
    t = np.maximum(np.arange(count) - lag, 0)
    duration = count - 1 - lag
    u = t / duration
    result = start + (u + drag * u * (1 - u))[:, None] * (end - start)
    result[:, 1] += 0.5 * 9.81 * lift * t * (duration - t) / fps**2
    return result


def estimate(start, end, cam, measurements, fps):
    """Fit contact time and small horizontal deceleration, comparing roll and flight."""
    if len(measurements) < 4:
        return None
    ids = np.array(sorted(measurements))
    uv = np.array([measurements[j] for j in ids])
    best = None
    for lift in [0.0, 1.0]:

        def residual(p, lift=lift):
            x = arc(start, end, len(cam), fps, *p, lift)
            return (pixels(cam[ids], x[ids]) - uv).ravel()

        fit = least_squares(residual, [0.3, 0.03], bounds=([0.0, 0.0], [0.78, 0.11]), loss='soft_l1', f_scale=4.0)
        if best is None or fit.cost < best[0]:
            best = (fit.cost, fit.x, lift)
    _, p, lift = best
    x = arc(start, end, len(cam), fps, *p, lift)
    if np.max(norm(np.diff(x, axis=0))) * fps > 32:
        return None
    residuals = norm(pixels(cam[ids], x[ids]) - uv)
    if np.median(residuals) > 10 or np.max(residuals) > 22:
        return None
    return x, float(p[0])


def streak(frames, cam, i, guide):
    import cv2

    # Register adjacent pictures on the court so painted lines are cancelled.
    xy = np.rint(pixels(cam[i], guide)).astype(int)
    origin = xy - [68, 45]
    hom = cam[:, :, [0, 2, 3]].astype(float)
    hom[:, :, 2] += 0.11 * cam[:, :, 1]

    def patch(j):
        a = hom[i] @ np.linalg.inv(hom[j])
        a[:2] -= origin[:, None] * a[2]
        return cv2.warpPerspective(frames[j], a, (136, 90)).astype(float)

    sliding = patch(i) - 0.5 * (patch(i - 1) + patch(i + 1))
    # White moving ball against a warm court. Blur varies with camera shutter.
    response = cv2.GaussianBlur(2 * sliding[:, :, 0] - sliding[:, :, 1] - sliding[:, :, 2], (0, 0), 6, 4)
    v, u = np.indices(response.shape)
    weight = np.exp(-0.5 * ((u - 68) ** 2 / 23**2 + (v - 45) ** 2 / 12**2))
    peak = np.unravel_index((response * weight).argmax(), response.shape)
    if response[peak] < 9:
        return None
    mask = ((u - peak[1]) / 27) ** 2 + ((v - peak[0]) / 13) ** 2 < 1
    energy = np.maximum(0, response - 0.18 * response[peak]) * mask
    return origin + np.array([(energy * z).sum() / energy.sum() for z in [u, v]])


def retime(archive, key, data, det, cam, ball):
    from heading_film import source_frames

    fps = data['fps']
    for start, stop, pos in shot_windows(ball, cam, data['frames'], det, fps):
        raw = {i: f.to_ndarray(format='bgr24') for i, f in source_frames(archive, key, data, start, stop)}
        guide = arc(pos, ball[stop], stop - start + 1, fps, 0.28, 0.015, 1.0)
        hits = {}
        for i in range(start + 1, stop - 1):
            pt = streak(raw, cam, i, guide[i - start])
            if pt is not None:
                hits[i - start] = pt
        if len(hits) < 4:
            continue
        window = cam[start : stop + 1]
        new = estimate(pos, ball[stop], window, hits, fps)
        if new is None:
            continue
        new, lag = new
        idx = np.array(sorted(hits))
        uv = np.array([hits[j] for j in idx])
        olderr = norm(pixels(window[idx], ball[start + idx]) - uv)
        newerr = norm(pixels(window[idx], new[idx]) - uv)
        if np.median(newerr) > 0.6 * np.median(olderr):
            continue
        yield start, stop, new, hits, lag


def boot_clearance(pose, model, mesh, foot, point):
    sign = 1 if foot == 1 else -1
    a = mesh[(mesh[:, 1] < 0.14) & (mesh[:, 0] * sign > 0)]
    skin = pose[model.bones] @ model.inv
    points = np.column_stack([a[:, :3], np.ones(len(a))])
    xyz = sum(np.einsum('vij,vj->vi', skin[a[:, 9 + i].astype(int)], points) * a[:, 13 + i, None] for i in range(4))
    return norm(xyz - point).min() - 0.105
