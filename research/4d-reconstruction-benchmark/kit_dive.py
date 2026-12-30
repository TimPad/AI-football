"""Monocular goalkeeper recovery with tracked limb sides and ground constraints."""

import numpy as np
from kit_axis import clear_ground
from kit_balance import shoe
from kit_motion import UP, apply, dot, norm, polar, ramp, smooth, spin, unit
from kit_pose_solver import (
    ENDS,
    NODES,
    D,
    band_solve,
    cross_matrix,
    difference,
    jacobian,
    product,
    projection,
    retract,
    rhs,
    rig,
)
from kit_stride import logs, untwist
from scipy.ndimage import maximum_filter1d


def falls(meta, w, fps):
    p = w[:, :, :, 3]
    low = (p[:, 23, 1] < 0.56) & (meta[:, 3] == 2)
    if len(w) < 10 or not low.any():
        return np.zeros(len(w))
    # include approach, reaching motion, ground roll and recovery
    wide = maximum_filter1d(low.astype(float), 2 * round(fps * 0.56) + 1, mode='nearest')
    return ramp(0.005, 0.97, smooth(wide, 0.12 * fps))


def follow_pair(points, weight, guide):
    """Two-state assignment across a whole track. A single merged detection
    cannot be used as evidence that the two limbs changed sides."""
    n = len(points)
    out = points.copy()
    w = weight.copy()
    gap = norm(points[:, 0] - points[:, 1])
    dup = (gap < 0.082) & (w.min(1) > 0)
    w[dup, np.argmin(w[dup], axis=1)] = 0
    use = np.flatnonzero((w.min(1) > 0.09) & (gap > 0.085))
    if len(use) < 2:
        return out, w
    v = points[use, 0] - points[use, 1]
    ref = guide[use, 0] - guide[use, 1]
    cost = np.zeros((len(use), 2))
    link = np.zeros((len(use), 2), int)
    local = np.stack([np.minimum(norm(v - ref), 0.84), np.minimum(norm(-v - ref), 0.84)], 1)
    local *= 0.049
    local[:, 1] += 0.017
    cost[0] = local[0] + [0, 0.34]
    for i in range(1, len(use)):
        dt = min(use[i] - use[i - 1], 8)
        same = norm(v[i] - v[i - 1]) ** 2 / dt
        flip = norm(v[i] + v[i - 1]) ** 2 / dt + 0.055
        mat = cost[i - 1, :, None] + np.array([[same, flip], [flip, same]])
        link[i] = mat.argmin(0)
        cost[i] = mat.min(0) + local[i]
    path = np.empty(len(use), int)
    path[-1] = cost[-1].argmin()
    for i in range(len(use) - 1, 0, -1):
        path[i - 1] = link[i, path[i]]
    change = np.interp(np.arange(n), use, path) > 0.5
    out[change] = out[change, ::-1]
    w[change] = w[change, ::-1]
    return out, w


def evidence(cam, raw, p, frames):
    xy, j = projection(p, cam)
    scale = norm(j[:, 23, 1]).clip(10)
    normed = (raw[:, 1:13, :2] - xy[:, 23:24]) / scale[:, None, None]
    prior = (xy[:, NODES] - xy[:, 23:24]) / scale[:, None, None]
    confidence = ramp(0.22, 0.74, raw[:, 1:13, 2])
    confidence *= ramp(1.7, 1.14, norm(normed))
    confidence[frames % 5 == 0] = 0
    for i in (0, 2, 4, 6, 8, 10):
        ix = slice(i, i + 2)
        normed[:, ix], confidence[:, ix] = follow_pair(normed[:, ix], confidence[:, ix], prior[:, ix])
    # Left/right assignments must agree along each whole leg during a split.
    order = normed[:, 10] - normed[:, 11]
    knees = normed[:, 8] - normed[:, 9]
    reliable = confidence[:, 8:12].min(1) > 0.05
    agree = smooth(np.clip(dot(order, knees), -0.23, 0.23) * reliable, 2.4)
    cross = agree < -0.018
    normed[cross, 8:10] = normed[cross, 8:10][:, ::-1]
    confidence[cross, 8:10] = confidence[cross, 8:10][:, ::-1]
    # Keep one high wrist when both detections collapse above the head.
    for j in (4, 5):
        h = normed[:, j, 1]
        overhead = (h < -0.48) & (confidence[:, j] > 0.06)
        confidence[overhead, j] = np.maximum(confidence[overhead, j], 0.70)
    return normed * scale[:, None, None] + xy[:, 23:24], confidence


def bridge_knee(q, active, fps):
    """Re-initialise a short wrong-depth solution between two consistent poses."""
    for j in (6, 7):
        hip = q[:, j]
        thigh = q[:, j + 2] - hip
        shin = q[:, j + 4] - q[:, j + 2]
        foot = thigh + shin
        length = norm(foot)
        folded = np.flatnonzero(active & (length < 0.222))
        if not len(folded):
            continue
        for group in np.split(folded, np.where(np.diff(folded) > 0.31 * fps)[0] + 1):
            lo, hi = group[0] - 3, group[-1] + 3
            if lo < 0 or hi >= len(q) or hi - lo > 0.63 * fps:
                continue
            if min(length[lo], length[hi]) < 0.245:
                continue
            if dot(unit(foot[lo]), unit(foot[hi])) < 0.60:
                continue
            rows = slice(lo, hi + 1)
            t = np.linspace(0, 1, hi - lo + 1)[:, None]
            if any(dot(unit(bone[lo]), unit(bone[hi])) < -0.96 for bone in (thigh, shin)):
                continue
            for bone in (thigh, shin):
                bone[rows] = unit((1 - t) * bone[lo] + t * bone[hi]) * norm(bone[rows])[:, None]
            q[rows, j + 2] = hip[rows] + thigh[rows]
            q[rows, j + 4] = q[rows, j + 2] + shin[rows]


def fit_joints(w, model, pair, cam, raw, frames, fps, gain, ball):
    p = w[:, :, :, 3]
    base = p[:, NODES]
    uv, confidence = evidence(cam, raw, p, frames)
    q = base.copy()
    n = len(w)
    skin = w[:, model.bones] @ model.inv
    floor = np.stack([shoe(skin, b)[:, 1].min(1) for b in pair], 1)
    total = np.tile(np.eye(3), (n, 1, 1))
    centre = base[:, 6:8].mean(1)
    low = ramp(0.57, 0.25, p[:, 23, 1])

    weight_bearing = ramp(0.67, 0.23, base[:, 10:, 1])
    # Infer a low split from the vertical image gap between pelvis and ankles.
    px0, j0 = projection(p, cam)
    lifted = (uv[:, 10:, 1].mean(1) - uv[:, 6:8, 1].mean(1)) / norm(j0[:, 23, 1]).clip(10)
    valid = confidence[:, 6:8].mean(1) * confidence[:, 10:12].mean(1)
    gap = smooth(valid * lifted, 1.8) / smooth(valid, 1.8).clip(0.05)
    split = ramp(0.39, 0.14, gap) * ramp(0.82, 0.43, p[:, 23, 1]) * ramp(0.025, 0.20, smooth(valid, 1.8))
    pressure = np.maximum(low, split)
    # Continue a roll while the pelvis remains low. Detect the side with
    # a free high arm using several frames, even if a wrist vanishes.
    ground = ramp(0.62, 0.31, p[:, 14, 1])
    roll = maximum_filter1d(ground, size=max(1, round(0.7 * fps)), origin=int(0.31 * fps), mode='nearest')
    roll = smooth(np.maximum(ground, roll) * ramp(0.44, 0.22, p[:, 23, 1]), 0.081 * fps)
    spread = (uv[:, 4, 1] - uv[:, 5, 1]) / norm(j0[:, 23, 1]).clip(10)
    cues = spread * confidence[:, 4:6].min(1) * roll
    near = 0 if cues.sum() > 0 else 1

    # Pose changes are tied together in time by a block-pentadiagonal system.
    prior = np.array([1.7, 1.7, 1.0, 1.0, 0.53, 0.53, 5.0, 5.0, 1.35, 1.35, 1.5, 1.5])
    dt = fps / 25
    acc = np.array([116, 116, 55, 55, 31, 31, 158, 158, 74, 74, 33, 33]) * dt**4
    ball_dist = norm(base[:, 10:] - ball[:, None])
    touch = ramp(0.36, 0.20, ball_dist)
    for step in range(40):
        if step == 26:
            bridge_knee(q, gain > 0.75, fps)
        jac = jacobian(q) * gain[:, None, None, None]
        diag = product(jac * prior[None, :, None, None], jac)
        b = -rhs(jac * prior[None, :, None, None], q - base)
        diag[:, np.arange(D), np.arange(D)] += np.array([0.15] * 3 + [0.30] * 3 + [0.62] * 16)
        one = np.zeros_like(diag[1:])
        two = np.zeros_like(diag[2:])
        xy, j = projection(q, cam)
        scale = norm(j[:, :, 1]).clip(10)
        error = (xy - uv) / scale[:, :, None]
        im = (j / scale[:, :, None, None]) @ jac
        reliability = confidence * (35 + 48 * ramp(0, 8, step))
        robust = reliability / np.sqrt(1 + (norm(error) / 0.26) ** 2)
        cost = im * robust[:, :, None, None]
        diag += product(cost, im)
        b -= rhs(cost, error)
        # Stabilise roll with the observed face even if one shoulder disappears.
        nose = p[:, 14] + 0.118 * skin[:, model.bones.index(14), :, 1] + 0.098 * skin[:, model.bones.index(14), :, 2]
        rel = apply(total, nose - centre)
        face = q[:, 6:8].mean(1) + rel
        face_jac = np.zeros_like(jac[:, :1])
        face_jac[:, 0, :, :3] = np.eye(3)
        face_jac[:, 0, :, 3:6] = cross_matrix(rel)
        face_jac *= gain[:, None, None, None]
        px, J = projection(face[:, None], cam)
        r = (px - raw[:, :1, :2]) / scale[:, :1, None]
        J = (J / scale[:, :1, None, None]) @ face_jac
        wf = 33 * ramp(0.28, 0.70, raw[:, 0, 2]) * (frames % 5 != 0) * ramp(0.65, 0.22, norm(r[:, 0]))
        diag += product(J * wf[:, None, None, None], J)
        b -= rhs(J * wf[:, None, None, None], r)
        difference(diag, one, two, b, jac, np.diff(q, 2, axis=0), acc[None, :, None], 2)
        difference(
            diag,
            one,
            two,
            b,
            jac,
            np.diff(q, axis=0),
            np.array([2, 2, 2, 2, 1.2, 1.2, 3, 3, 2, 2, 1.4, 1.4])[None, :, None] * dt**2,
            1,
        )
        rods = jac[:, ENDS] - jac[:, ENDS - 2]
        length = q[:, ENDS] - q[:, ENDS - 2]
        difference(
            diag,
            one,
            two,
            b,
            rods,
            np.diff(length, axis=0),
            np.array([3, 3, 3, 3, 6, 6, 5, 5])[None, :, None] * dt**2,
            1,
        )
        # Keep low boots in contact and prevent knees, wrists or hips from
        # crossing the ground. Use the actual shoe offset for each orientation.
        minimum = np.tile([0.115, 0.115, 0.094, 0.094, 0.097, 0.097, 0.109, 0.109, 0.109, 0.109, 0.1, 0.1], (n, 1))
        minimum[:, 10:] = base[:, 10:, 1] - floor + 0.002
        y = q[:, :, 1]
        height = y - minimum
        foot = ramp(0.105, 0.026, floor)
        weight = 3500.0 * (height < 0)
        weight[:, 10:] += 290 * np.maximum(foot, weight_bearing)
        weight[:, 8:10] += 280 * split[:, None] * ramp(0.62, 0.29, base[:, 8:10, 1])
        weight[:, 10:] += 560 * weight_bearing
        weight[:, 4:6] += 85 * ramp(0.165, 0.07, base[:, 4:6, 1])
        weight[:, 6:8] += 33 * ramp(0.30, 0.14, base[:, 6:8, 1])
        vy = jac[:, :, 1]
        diag += product(vy * weight[:, :, None], vy)
        b -= rhs(vy, weight * height)
        # Guide a sliding keeper onto the outside hip instead of hovering
        # on one ankle after the knees have already reached the floor.
        h = jac[:, 6:8, 1].mean(1)
        level = q[:, 6:8, 1].mean(1)
        desired = 0.138 + 0.038 * (1 - pressure)
        load = pressure * 1060
        diag += load[:, None, None] * h[:, :, None] * h[:, None, :]
        b -= h * (load * (level - desired))[:, None]
        for joint in (2, 3, 4, 5):
            axis = q[:, :2].mean(1) - q[:, 6:8].mean(1)
            u = q[:, joint] - q[:, 6:8].mean(1)
            frac = np.clip(dot(u, axis) / dot(axis, axis), 0.13, 1.05)
            sep = u - frac[:, None] * axis
            row = (
                jac[:, joint]
                - jac[:, 6:8].mean(1) * (1 - frac[:, None, None])
                - jac[:, :2].mean(1) * frac[:, None, None]
            )
            direction = (unit(sep)[:, None] @ row)[:, 0]
            push = np.minimum(0, norm(sep) - (0.23 if joint < 4 else 0.205))
            strength = 235.0 * (push < 0)
            diag += strength[:, None, None] * direction[:, :, None] * direction[:, None, :]
            b -= direction * (strength * push)[:, None]
        # Bring the supporting shoulder, elbow and outside hip
        # towards the floor during the roll, with the opposite arm free.
        for joint, goal, power in [
            (near, 0.126, 620),
            (1 - near, 0.315, 245),
            (near + 2, 0.113, 280),
            (near + 6, 0.128, 390),
        ]:
            row = jac[:, joint, 1]
            miss = q[:, joint, 1] - goal
            strength = power * roll
            diag += strength[:, None, None] * row[:, :, None] * row[:, None, :]
            b -= row * (strength * miss)[:, None]
        # Keep the trailing boot away from the hips and the other boot.
        for first, last, margin in [
            (6, 10, 0.316),
            (7, 11, 0.316),
            (6, 11, 0.265),
            (7, 10, 0.265),
            (10, 11, 0.188),
            (8, 9, 0.186),
        ]:
            gap = q[:, first] - q[:, last]
            row = (unit(gap)[:, None] @ (jac[:, first] - jac[:, last]))[:, 0]
            below = np.minimum(0, norm(gap) - margin)
            intensity = 320 * (below < 0)
            diag += intensity[:, None, None] * row[:, :, None] * row[:, None, :]
            b -= row * (intensity * below)[:, None]
        # An established boot contact is a constraint on the player,
        # regardless of changes to the torso.
        jboot = jac[:, 10:]
        cost = jboot * (touch * 485)[:, :, None, None]
        diag += product(cost, jboot)
        b -= rhs(cost, q[:, 10:] - base[:, 10:])
        gap = q[:, 10:] - ball[:, None]
        away = (unit(gap)[:, :, None, :] @ jboot)[:, :, 0]
        margin = np.minimum(0, norm(gap) - np.minimum(ball_dist, 0.29))
        diag += product(away * (margin < 0)[:, :, None] * 850, away)
        b -= rhs(away, margin * 850)
        # Soft hip-centre tether. No teleport towards the camera.
        jc = jac[:, 6:8].mean(1)
        err = q[:, 6:8].mean(1) - centre
        stiff = np.array([3, 2, 3])[None, :] + 60 * ramp(0.64, 1.10, norm(err))[:, None]
        diag += product(jc * stiff[:, :, None], jc)
        b -= rhs(jc, stiff * err)
        change = band_solve(diag, one, two, b) * gain[:, None]
        size = np.maximum(np.max(abs(change[:, 6:]), 1) / 0.091, norm(change[:, 3:6]) / 0.19)
        change *= (0.65 if step < 16 else 0.37) / np.maximum(1, size)[:, None]
        q, rotation = retract(q, change)
        total = rotation @ total
    result = rig(w, base, q, total)
    result[gain == 0] = w[gain == 0]
    return result


def soles(w, model, gain, fps):
    p = w[:, :, :, 3]
    for j, sign in ((1, 1), (5, -1)):
        prior = polar((w[:, j] @ model.inv[model.bones.index(j)])[:, :, :3])
        front = unit(np.cross(p[:, 3] - p[:, 7], UP))
        shin = unit(p[:, j + 1] - p[:, j])
        direction = unit(smooth(front * 0.74 + np.cross(UP, shin) * sign * 0.63, fps * 0.11))
        newup = unit(UP + shin * 0.66)
        side = unit(np.cross(newup, direction))
        aim = polar(np.stack((side, newup, np.cross(side, newup)), axis=2))
        rot = spin(logs(aim @ prior.swapaxes(1, 2)) * gain[:, None])
        w[:, [j, j - 1], :, :3] = rot[:, None] @ w[:, [j, j - 1], :, :3]
        p[:, j - 1] = p[:, j] + apply(rot, p[:, j - 1] - p[:, j])


def recover(w, meta, model, pair, mesh, ball, cam, raw, fps, bends):
    gain = falls(meta, w, fps)
    if not gain.any():
        return
    p = w[:, :, :, 3]
    dist = np.column_stack([norm(p[:, [j, j - 1]] - ball[:, None]).min(1) for j in (1, 5)])
    old = w.copy()
    if min(p[:, 23, 1]) > 0.47 or (gain > 0.5).sum() < 14:
        return
    soles(w, model, gain * ramp(0.19, 0.42, dist.min(1)), fps)
    q = fit_joints(w, model, pair, cam, raw, meta[:, 0], fps, gain, ball)
    untwist(q)
    clear_ground(q, model, pair, ball, fps, dist, mesh)
    land(q, model, mesh, bends, fps, dist, gain > 0)
    # Reject solutions with high residuals on the fitting observations.
    # No held-out landmarks enter the acceptance decision.
    test = (meta[:, 0] % 5 != 0)[:, None] & (gain[:, None] > 0.5) & (raw[:, 1:13, 2] > 0.53)
    if test.sum() < 24:
        w[:] = old
        return

    def cost(state):
        xy, _ = projection(state[:, :, :, 3][:, NODES], cam)
        return np.mean(np.minimum(46, norm(xy - raw[:, 1:13, :2])[test]))

    w[:] = q if cost(q) < cost(old) * 0.98 else old


def surface_heights(q, model, mesh, bends, groups):
    """Minimum height of the rendered vertices after finger deformation."""
    palette = q[:, model.bones] @ model.inv
    dominant = np.array(model.bones)[mesh[np.arange(len(mesh)), 9 + np.argmax(mesh[:, 13:17], axis=1)].astype(int)]
    heights = []
    for group in groups:
        a = mesh[np.isin(dominant, group)]
        y = np.zeros((len(q), len(a)))
        for j in range(4):
            value = palette[:, a[:, 9 + j].astype(int), 1]
            y += value[:, :, 3] * a[None, :, 13 + j]
            for k in range(3):
                coord = a[None, :, k] + bends @ a[:, 17 + k : 29 : 3].T
                y += value[:, :, k] * a[None, :, 13 + j] * coord
        heights.append(y.min(1))
    return np.stack(heights, axis=1)


def land(q, model, mesh, bends, fps, dist, active):
    from kit_axis import limit
    from native_palm import place_elbow

    # Small changes to the elbow can prevent the bent fingers from
    # crossing the ground, without translating the torso.
    ids = np.flatnonzero(active)
    if not len(ids):
        return
    for _ in range(2):
        palms = surface_heights(q[ids], model, mesh, bends[ids], [[8, 9], [16, 17]])
        for i, j in enumerate((8, 16)):
            offset = np.zeros(len(q))
            offset[ids] = np.maximum(0, 0.001 - palms[:, i])
            if not offset.any():
                continue
            local = np.where(active, np.maximum(offset, smooth(offset, 0.043 * fps) * 1.3), 0)
            rows = np.flatnonzero(local > 0.00015)
            part = q[rows]
            goal = part[:, j, :, 3].copy()
            goal[:, 1] += local[rows]
            pole = part[:, j + 1, :, 3] - part[:, j + 2, :, 3]
            place_elbow(part, (j + 2, j + 1, j), goal, pole)
            q[rows] = part
        limit(q, model, fps, dist)
    # A final, time-smoothed floor inequality checks the rest of the
    # skinned body, including the side of the knee and the heel.
    minimum = surface_heights(q[ids], model, mesh, bends[ids], [range(24)])[:, 0]
    offset = np.zeros(len(q))
    offset[ids] = np.maximum(0, -minimum + 0.0004)
    adjust = np.maximum(offset, smooth(offset, 0.055 * fps) * 1.35)
    q[:, :24, 1, 3] += adjust[:, None]
