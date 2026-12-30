"""Locate a saturated airborne boot near the predicted swing using source pixels."""

import json

import numpy as np
from heading_film import source_frames
from kit_axis import limit
from kit_balance import shoe
from kit_brace_fall import seated
from kit_glide import proximity
from kit_motion import UP, apply, norm, polar, protect, ramp, smooth, spin, unit
from kit_pose_solver import D, band_solve, cross_matrix, difference, projection
from kit_relay import compatible
from kit_reproject import accumulate
from kit_stride import logs
from native_palm import place_elbow
from scipy.ndimage import find_objects, label


def patches(rgb, center, scale):
    """High chroma components of a plausible physical size near the boot."""
    x, y = np.maximum(0, np.rint(center - 0.39 * scale).astype(int))
    u, v = np.maximum(0, np.rint(center + 0.39 * scale).astype(int))
    tile = rgb[y:v, x:u].astype(float)
    if not tile.size:
        return []
    hi = tile.max(2)
    sat = (hi > 42) & (hi > 1.82 * (tile.sum(2) - hi - tile.min(2)))
    mask, _ = label(sat, structure=np.ones((3, 3)))
    result = []
    for j, box in enumerate(find_objects(mask), 1):
        inside = mask[box] == j
        area = inside.sum() / scale**2
        if not 0.005 < area < 0.046:
            continue
        row, col = np.nonzero(inside)
        points = np.column_stack([col + box[1].start + x, row + box[0].start + y])
        pos = points.mean(0)
        if norm(pos - center) > 0.244 * scale:
            continue
        rgb0 = tile[box][inside].mean(0)
        result.append((pos, unit(rgb0), area))
    return result


def locate(w, cam, model, pair, side, frames):
    foot = 1 + side * 4
    ankle, j = projection(w[:, foot, :, 3][:, None], cam)
    scale = norm(j[:, 0, 1]).clip(10)
    sole = shoe(w[:, model.bones] @ model.inv, pair[side]).mean(2)
    predicted = projection(sole[:, None, :], cam)[0][:, 0]
    offset = np.zeros((len(w), 2))
    good = np.zeros(len(w))
    # Learn the dominant component colour over the visible arc, then
    # compare the shoe position only where the image is unambiguous.
    found = {i: patches(im, predicted[i], scale[i]) for i, im in frames}
    colors = [a[0][1] for a in found.values() if len(a) == 1]
    if len(colors) < 3:
        return offset, good
    ref = np.median(colors, axis=0)
    for i, items in found.items():
        keep = [pos for pos, c, area in items if norm(c - ref) < 0.24 and area > 0.007]
        if len(keep) != 1:
            continue
        # The ankle is closer to the heel than the centre of the sole.
        # Near edge-on views rely on the observed centre of the boot.
        pos = keep[0]
        aim = pos + 0.15 * (ankle[i, 0] - predicted[i])
        offset[i] = aim - ankle[i, 0]
        good[i] = ramp(0.245, 0.165, norm(offset[i]) / scale[i])
    return offset, good


def arc(w, cam, fps, idx, offset, good, guard, fit):
    # Three world rotations, with fixed lengths. Use a separate compact
    # banded solve for this chain, including the measured swing of the toes.
    n = len(w)
    p = w[:, :, :, 3][:, idx]
    bones = np.diff(p, axis=1)
    rot = polar(w[:, idx[:-1], :, :3])
    start, j = projection(p[:, 1:], cam)
    scale = norm(j[:, 1, 1]).clip(10)
    prior = np.tile(np.eye(3), (n, 3, 1, 1))
    eye = np.tile(np.eye(D), (n, 1, 1)) * guard[:, None, None]
    axes = eye[:, :9].reshape(n, 3, 3, D)
    target = start[:, 1] + offset
    rate = fps / 25
    # Only use a toe-up cue during a fast, visible upward swing.
    speed = np.gradient(start[:, 1, 1]) * fps / scale
    lift = ramp(1.0, 4.7, -speed) * good
    # Reuse only the non-withheld knee and ankle proposals. Weaken the
    # colour cue when there is a usable landmark and both agree in time.
    score = ramp(0.21, 0.56, fit[:, :, 2]) * ramp(0.44, 0.19, norm(fit[:, :, :2] - start[:, :2]) / scale[:, None])
    color = good * (1 - 0.94 * score[:, 1]) * (1 + 4 * lift)
    # On a fast upward stroke the trailing edge is blurred. Bias the
    # observation towards the leading part of the coloured patch.
    target += unit(np.gradient(start[:, 1], axis=0)) * scale[:, None] * (0.064 * lift)[:, None]
    # Preserve the measured apex of a successful lift. Give extra weight to
    # the observed ankle at the top when the colour centre shifts with roll.
    peak = np.argmin(np.where((score[:, 1] > 0.22) & (good > 0.2), fit[:, 1, 1], np.inf))
    if score[peak, 1] <= 0.22 or good[peak] <= 0.2:
        peak = np.argmin(np.where(good > 0.2, start[:, 1, 1], np.inf))
    score[peak, 1] *= 6
    top = ramp(0.105, 0.025, (start[:, 1, 1] - start[peak, 1, 1]) / scale)
    above = start[peak, 1, 1]
    if score[peak, 1] > 0.5:
        above = min(above, fit[peak, 1, 1])
    desired = above + np.maximum(0.75 * (start[:, 1, 1] - start[peak, 1, 1]), (np.arange(n) != peak) * scale * 0.026)
    score *= ramp(0.19, 0.35, p[:, 2, 1])[:, None]
    for it in range(70):
        v = apply(prior, bones)
        points = p[:, :1] + v.cumsum(1)
        jac = (cross_matrix(v) @ axes).cumsum(1)
        diag = np.tile(np.eye(D) * 0.0004, (n, 1, 1))
        b = np.zeros((n, D))
        one = np.zeros_like(diag[1:])
        two = np.zeros_like(diag[2:])
        pos, pr = projection(points, cam)
        xyjac = (pr @ jac) / scale[:, None, None, None]
        err = (pos[:, 1] - target) / scale[:, None]
        accumulate(diag, b, xyjac[:, 1], err, 68 * color[:, None])
        obs = (pos[:, :2] - fit[:, :, :2]) / scale[:, None, None]
        accumulate(diag, b, xyjac[:, :2], obs, score[:, :, None] * np.array([12.0, 102.0])[None, :, None])
        accumulate(diag, b, xyjac[:, 1, 1], (pos[:, 1, 1] - desired) / scale, top * 500)
        pitch = (pos[:, 2, 1] - pos[:, 1, 1]) / scale
        accumulate(diag, b, xyjac[:, 2, 1] - xyjac[:, 1, 1], pitch + 0.11, 7 * lift)
        d = points - p[:, 1:]
        accumulate(diag, b, jac, d, np.array([0.52, 0.16, 0.03])[None, :, None])
        accumulate(diag, b, axes, logs(prior), np.array([0.038, 0.029, 0.012])[None, :, None])
        difference(diag, one, two, b, jac, np.diff(d, axis=0), np.array(0.29 * rate**2), 1)
        difference(
            diag,
            one,
            two,
            b,
            jac,
            np.diff(d + np.array([0.93, 0.12, 0.05])[None, :, None] * p[:, 1:], 2, axis=0),
            np.array([96.0, 1.8, 0.35])[None, :, None] * rate**4,
            2,
        )
        difference(diag, one, two, b, axes, np.diff(logs(prior), 2, axis=0), np.array(0.09 * rate**4), 2)
        now = prior @ rot
        vrel = logs(now[1:] @ now[:-1].swapaxes(-1, -2))
        excess = norm(vrel) - np.deg2rad([27.0, 27.0, 24.3])
        # Each pair shares one world-space rotation axis for this derivative.
        deriv = unit(vrel)[:, :, None] @ axes[1:]
        earlier = unit(vrel)[:, :, None] @ axes[:-1]
        weight = (excess > 0) * min(5500, 0.5 * 1.26**it)
        for block, k, sign in ((earlier, slice(None, -1), -1), (deriv, slice(1, None), 1)):
            a = block[:, :, 0]
            diag[k] += a.swapaxes(1, 2) @ (weight[:, :, None] * a)
            b[k] -= sign * apply(a.swapaxes(1, 2), weight * excess)
        one -= deriv[:, :, 0].swapaxes(1, 2) @ ((weight[:, :, None]) * earlier[:, :, 0])
        dx = band_solve(diag, one, two, b)[:, :9].reshape(n, 3, 3) * guard[:, None, None]
        prior = spin(0.44 * dx / np.maximum(1, norm(dx) / 0.11)[:, :, None]) @ prior
    trial = w.copy()
    trial[:, idx[:-1], :, :3] = prior @ w[:, idx[:-1], :, :3]
    trial[:, idx[-1], :, :3] = prior[:, 2] @ w[:, idx[-1], :, :3]
    trial[:, :, :, 3][:, idx[1:]] = p[:, :1] + apply(prior, bones).cumsum(1)
    trial[guard == 0] = w[guard == 0]
    return trial


def carry(w, cam, fit, fps, side, trust, dist):
    # During the drop distribute vertical image residual between the hip
    # and the swing. Hold the supporting ankle and end before palm contact.
    p = w[:, :, :, 3]
    xy, j = projection(p[:, [3, 7]], cam)
    diff = (xy[:, :, 1] - fit[:, 6:8, 1]) / norm(j[:, :, 1]).clip(10)
    score = ramp(0.22, 0.62, fit[:, 6:8, 2]) * ramp(0.42, 0.23, abs(diff))
    height = smooth((diff * score).sum(1), 0.065 * fps) / smooth(score.sum(1), 0.065 * fps).clip(0.15)
    free = protect(np.minimum(dist.min(1) - 0.28, p[:, [8, 16], 1].min(1) - 0.16), 0.80 * fps)
    hit = np.flatnonzero(trust > 0.1)
    free *= ramp(0.25, 0.075, np.min(abs(np.arange(len(w))[:, None] - hit), axis=1) / fps)
    anchor = 1 + 4 * (1 - side)
    h, k, a = [p[:, anchor + z] for z in (2, 1, 0)]
    slack = norm(h - k) + norm(k - a) - norm(h - a)
    lift = np.minimum(0.43 * slack, np.clip(0.52 * height, 0, 0.088) * free)
    ids = np.flatnonzero(lift > 1.0e-6)
    out = w.copy()
    if len(ids):
        q = w[ids].copy()
        q[:, :24, :, 3] += lift[ids, None, None] * UP
        place_elbow(q, (anchor + 2, anchor + 1, anchor), a[ids], (k - h)[ids])
        q[:, anchor - 1 : anchor + 1] = w[ids, anchor - 1 : anchor + 1]
        out[ids] = q
    return out


def correct(w, cam, fps, model, pair, mesh, ball, side, offset, good, fit):
    foot = 1 + side * 4
    p = w[:, :, :, 3]
    dist = proximity(w, ball, model, mesh)
    active = ramp(0.12, 0.37, p[:, foot, 1]) * ramp(0.26, 0.41, dist[:, side])
    trust = active * good
    if np.sum(trust) < 3 or not (trust > 0.1).any():
        return w
    sole = shoe(w[:, model.bones] @ model.inv, pair[side])[:, 1].min(1)
    guard = protect(np.minimum(sole - np.where(np.gradient(sole) > 0, 0.023, 0.118), dist[:, side] - 0.26), fps * 0.56)
    hit = np.flatnonzero(trust > 0.1)
    ids = np.arange(max(0, hit[0] - round(0.42 * fps)), min(len(w), hit[-1] + round(0.42 * fps) + 1))
    guard *= ramp(0.40, 0.16, np.min(abs(np.arange(len(w))[:, None] - hit), axis=1) / fps)
    idx = [foot + 2, foot + 1, foot, foot - 1]
    out = carry(w, cam, fit, fps, side, trust, dist)
    offset = offset + projection(p[:, [foot]], cam)[0][:, 0] - projection(out[:, :, :, 3][:, [foot]], cam)[0][:, 0]
    out[ids] = arc(
        out[ids], cam[ids], fps, idx, offset[ids], trust[ids], guard[ids], fit[ids][:, [8 + side, 10 + side]]
    )
    limit(out, model, fps, dist, pinned=guard == 0)
    out[guard == 0] = w[guard == 0]
    low = shoe(out[:, model.bones] @ model.inv, pair[side])[:, 1].min(1)
    if np.any(low < np.minimum(sole, -0.0035)) or not compatible(out, w, dist, ball, model, mesh):
        return w
    q = out[:, :, :, 3]
    if np.any((norm(q[:, 0] - q[:, 4]) < 0.115) & (norm(p[:, 0] - p[:, 4]) >= 0.115)):
        return w
    if np.any(norm(q[:, foot] - p[:, foot]) > 0.22):
        return w
    return out


def recover(w, cam, fps, model, pair, mesh, ball, times, local, video, key, fit):
    for a, side in seated(w[:, :, :, 3], fps):
        data = json.loads((local / f'shadow57/data/{key}.js').read_bytes()[15:-2])
        first = times[max(0, a - round(0.32 * fps))]
        last = times[min(len(w) - 1, a + round(0.49 * fps))]
        source = source_frames(video, key, data, int(first), int(last))
        frames = ((t - times[0], frame.to_ndarray(format='rgb24')) for t, frame in source)
        offset, good = locate(w, cam, model, pair, side, frames)
        w = correct(w, cam, fps, model, pair, mesh, ball, side, offset, good, fit)
    return w
