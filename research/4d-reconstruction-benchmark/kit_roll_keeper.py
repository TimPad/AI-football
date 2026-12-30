"""Recover floor-supported play through missing views of a goalkeeper."""

import numpy as np
from kit_axis import clear_ground
from kit_balance import shoe
from kit_dive import land, surface_heights
from kit_motion import UP, XZ, apply, dot, norm, polar, ramp, smooth, swing, unit
from kit_motion import toward as blend_rotation
from kit_pose_solver import (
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
from kit_stride import untwist
from native_palm import place_elbow


def floor_phase(p, raw, fps):
    """Classify a hidden side fall or a diving reach followed by a roll."""
    low = np.flatnonzero(p[:, 23, 1] < 0.35)
    if len(low) < 0.44 * fps:
        return
    start, last = low[0], low[-1]
    between = p[start : last + 1, 23, 1]
    if len(between) < 0.7 * fps:
        return
    peak = start + np.argmax(between)
    # A missing person between two low poses can give a spurious stand-up.
    # Require a short gap with no evidence of an upright player.
    if 0.52 < between.max() < 0.9 and (peak - start) > 0.24 * fps:
        left = low[low < peak][-1]
        right = low[low > peak][0]
        if right - left < 1.15 * fps and (raw[left:right, 0, 2] < 0.29).mean() > 0.33:
            return 'side', start, last
    if between.max() > 0.48:
        return
    near = np.arange(max(0, start - round(0.42 * fps)), min(last, start + round(0.28 * fps)))
    reach = (p[near][:, [8, 16], 1] - p[near, 14:15, 1]).max()
    split = norm(p[near, 1] - p[near, 5]).max()
    if reach > 0.24 and split > 0.90 and min(p[start : last + 1, 14, 1]) < 0.43:
        return 'roll', start, last


def optimize(w, raw, cam, model, pair, fps, phase, ball):
    kind, start, last = phase
    side = kind == 'side'
    p = w[:, :, :, 3]
    n = len(p)
    base = p[:, NODES]
    q = base.copy()
    total = np.tile(np.eye(3), (n, 1, 1))
    centre = q[:, 6:8].mean(1)
    xy, j = projection(p, cam)
    scale = norm(j[:, 23, 1]).clip(10)
    right = unit(j[:, 23, 0] * XZ)
    toward = np.cross(right, UP)
    # Orient the view normal towards the camera (increasing projected y
    # at constant world height) for either end of the court.
    toward *= np.sign(dot(toward, j[:, 23, 1]))[:, None]
    t = (np.arange(n) - start) / fps
    gain = ramp(-0.245 if side else -0.177, -0.04 if side else -0.024, t) * ramp(
        0.42, 0.05, (np.arange(n) - last) / fps
    )
    low = ramp(-0.09, 0.21, t)
    skin = w[:, model.bones] @ model.inv
    floor = np.stack([shoe(skin, b)[:, 1].min(1) for b in pair], 1)
    off = (base[:, 10:, 1] - floor).clip(0.068, 0.22)
    targets = base.copy()
    strength = np.zeros_like(targets)
    # Estimate support side from the whole fall, not the wrist nearest the
    # floor on a single possibly occluded frame.
    support = np.argmin(np.median(base[start : last + 1, :2, 1], axis=0))
    free = 1 - support
    sign = (
        1
        if np.median(dot(base[start : last + 1, free] - base[start : last + 1, support], right[start : last + 1])) >= 0
        else -1
    )
    right = right * sign

    def mark(i, goal, weight):
        targets[:, i] = goal
        strength[:, i] = np.asarray(weight).reshape(-1, 1)

    def vector(dx, y, dz):
        return (
            right * np.broadcast_to(dx, (n,))[:, None]
            + toward * np.broadcast_to(dz, (n,))[:, None]
            + UP * np.broadcast_to(y, (n,))[:, None]
        )

    if side:
        # Keep the landing site across the occlusion. The outstretched legs
        # stay opposite the supporting forearm until a real push-off appears.
        rest = np.median(centre[start : start + max(2, round(0.32 * fps))], axis=0) * XZ
        anchor = rest + vector(-0.07, 0.145, -0.32 - 0.15 * ramp(0.55, 1.15, t))
        rise = ramp(0.23, 1.33, t)
        impact = ramp(-0.12, 0.19, t) * ramp(0.97, 0.2, t)
        weight = low * 180
        mark(support, anchor + vector(-0.335, 0.058 + 0.196 * rise, 0.11), weight)
        mark(free, anchor + vector(-0.102, 0.295 + 0.235 * rise, 0.21), weight * 0.8)
        mark(support + 2, anchor + vector(-0.32, -0.05, 0.072), weight * 1.1)
        mark(support + 4, anchor + vector(-0.34, -0.02, 0.195), weight * 1.72)
        mark(free + 2, anchor + vector(0.10, 0.09 + 0.105 * rise, 0.27), weight * 0.52)
        mark(free + 4, anchor + vector(0.015 + 0.24 * rise, -0.031 + 0.24 * rise, 0.47 - 0.35 * rise), weight * 0.52)
        for a in range(2):
            top = a == free
            k = 8 + a
            mark(
                k,
                anchor
                + vector(0.39 if top else 0.29, 0.038 + 0.106 * impact if top else -0.044, 0.046 if top else 0.182),
                weight * 0.87,
            )
            mark(
                k + 2,
                anchor
                + vector(
                    0.79 if top else 0.615, off[:, a] - 0.148 + (0.203 * impact if top else 0), -0.20 if top else 0.205
                ),
                weight * 0.96,
            )
        # Keep a hand out during descent, before the weight reaches the hip.
        sink = ramp(-0.27, -0.036, t) * ramp(0.11, -0.035, t)
        i = support + 4
        targets[:, i] += vector(-0.15 * sink, 0, 0)
        strength[:, i] += sink[:, None] * 70
        root_weight = low[:, None] * np.array([116.0, 920.0, 116.0])
        prior = np.array([1.2] * 6 + [2.1, 2.1] + [0.7] * 4)
    else:
        # One wrist makes the reach. The opposite one remains low to catch
        # the landing when the detector merges both wrists overhead.
        reach = ramp(-0.25, -0.081, t) * ramp(0.233, 0.06, t)
        hand = base[:, support].copy() + vector(-0.221, -0.298, -0.090)
        elbow = base[:, support].copy() + vector(-0.197, -0.125, -0.074)
        mark(4 + support, hand, reach * 310)
        mark(2 + support, elbow, reach * 180)
        settle = ramp(0.245, 0.525, t)
        finish = ramp(0.93, 1.47, t)
        anchor = centre.copy()
        anchor[:, 1] = 0.131
        root_weight = np.stack([settle * 225, settle * 2100, settle * 225], 1)
        # Roll weight from the elbow to the outer shoulder. The upper arm
        # follows the glove in the camera plane as the trunk continues down.
        for i, dx, h, z in [
            (support, -0.285, 0.314 - 0.293 * finish, -0.37),
            (free, -0.038 - 0.155 * finish, 0.488 - 0.291 * finish, -0.26),
        ]:
            mark(i, anchor + vector(dx, h - 0.158, z), settle * 508)
        b = 4 + support
        v = anchor + vector(-0.165 + 0.118 * finish, -0.047 + 0.026 * finish, -0.56)
        targets[:, b] = targets[:, b] * (1 - settle[:, None]) + v * settle[:, None]
        strength[:, b] += settle[:, None] * (141 + 935 * finish[:, None])
        v = anchor + vector(-0.344, -0.048, -0.57)
        targets[:, b - 2] = targets[:, b - 2] * (1 - settle[:, None]) + v * settle[:, None]
        strength[:, b - 2] += settle[:, None] * 170
        spread = ramp(0.46, 1.11, t)
        lift = ramp(0.79, 1.54, t)
        v = anchor + vector(
            0.296 + 0.155 * spread - 0.27 * lift, 0.074 + 0.235 * spread + 0.236 * lift, -0.43 + 0.146 * spread
        )
        mark(4 + free, v, settle * 96)
        mark(2 + free, anchor + vector(0.123 - 0.118 * lift, 0.15 + 0.108 * spread + 0.078 * lift, -0.31), settle * 98)
        prior = np.array([8.0] * 6 + [26.0, 26.0] + [163.0] * 4)
    # Keep measured shoulders and wrists. Downweight missing or merged
    # detections and preserve the original swing when the arm is hidden.
    uv = raw[:, 1:13, :2]
    conf = ramp(0.30, 0.73, raw[:, 1:13, 2])
    if side:
        conf[:, 6:] *= ramp(0.15, -0.045, t)[:, None]
        conf[:, :6] *= 1 + 1.93 * ramp(0.46, 1.28, t)[:, None]
        conf[:, :6] *= np.array([1.0, 1.0, 0.55, 0.65, 0.55, 1.0])
    else:
        conf[:, 6:] = 0
        conf[:, [support + 2, support + 4]] *= 1 - reach[:, None]
        conf[:, support + 4] *= 1 - 0.86 * finish
        conf[:, :2] *= 0.32
        conf[:, 2:6] *= 2.31
    face = (
        p[:, 14] + 0.105 * skin[:, model.bones.index(14), :, 1] + 0.077 * skin[:, model.bones.index(14), :, 2] - centre
    )
    centre_head = p[:, 14] + 0.102 * skin[:, model.bones.index(14), :, 1]
    head_goal = projection(centre_head[:, None], cam)[0][:, 0]
    dt = fps / 25
    for step in range(44):
        jac = jacobian(q) * gain[:, None, None, None]
        diag = product(jac * prior[None, :, None, None], jac)
        b = -rhs(jac * prior[None, :, None, None], q - base)
        diag[:, np.arange(D), np.arange(D)] += 0.5
        one = np.zeros_like(diag[1:])
        two = np.zeros_like(diag[2:])

        def residual(jacobian, error, weight, diag=diag, b=b):
            z = jacobian * weight[..., None]
            diag[:] += product(z, jacobian)
            b[:] -= rhs(z, error)

        residual(jac, q - targets, strength)
        jc = jac[:, 6:8].mean(1)
        c = q[:, 6:8].mean(1)
        residual(jc, c - anchor, root_weight)
        px, im = projection(q, cam)
        error = (px - uv) / scale[:, None, None]
        force = conf * 235 / np.sqrt(1 + (norm(error) / 0.195) ** 2)
        residual((im / scale[:, None, None, None]) @ jac, error, force[:, :, None])
        v = apply(total, face)
        nose, im = projection((v + c)[:, None], cam)
        jf = jc.copy()
        jf[:, :, 3:6] = cross_matrix(v) * gain[:, None, None]
        e = (nose[:, 0] - raw[:, 0, :2]) / scale[:, None]
        residual(
            (im[:, 0] / scale[:, None, None]) @ jf,
            e,
            (ramp(0.29, 0.64, raw[:, 0, 2]) * (188 if side else 43) / np.sqrt(1 + (norm(e) / 0.22) ** 2))[:, None],
        )
        if side:
            # Even if the reconstructed root pops up in depth, the tracked
            # head and glove often stay near the correct image coordinates.
            v = apply(total, p[:, 14] - centre)
            neck, im = projection((v + c + centre_head - p[:, 14])[:, None], cam)
            jf[:, :, 3:6] = cross_matrix(v) * gain[:, None, None]
            residual(
                (im[:, 0] / scale[:, None, None]) @ jf, (neck[:, 0] - head_goal) / scale[:, None], (low * 1520)[:, None]
            )
            image, _j = projection(q, cam)
            adjustment = (image - xy[:, NODES]) / scale[:, None, None]
            weight = np.zeros((n, 12))
            weight[:, free + 4] = ramp(0.26, 0.65, t) * ramp(1.02, 0.52, t) * 203 + ramp(1.27, 1.51, t) * 780
            weight[:, support + 4] = ramp(0.92, 1.41, t) * 950
            weight[:, [2, 3]] = ramp(1.1, 1.40, t)[:, None] * 447
            weight[:, :2] = ramp(0.52, 1.14, t)[:, None] * 620
            weight[:, free + 2] += ramp(0.82, 1.0, t) * 158
            residual((_j / scale[:, None, None, None]) @ jac, adjustment, weight[:, :, None])
        else:
            image, _j = projection(q, cam)
            adjustment = (image - xy[:, NODES]) / scale[:, None, None]
            weight = np.zeros((n, 12))
            weight[:, free + 4] = 1950
            weight[:, free + 2] = 540
            weight[:, 6:] = 618.0
            weight[:, support + 2] = slide_weight = ramp(0.175, 0.338, t) * 490.0
            weight[:, support + 4] = slide_weight * ramp(0.89, 1.43, t) * 0.07
            weight[:, :2] = ramp(0.34, -0.03, t)[:, None] * 230.0
            residual((_j / scale[:, None, None, None]) @ jac, adjustment, weight[:, :, None])
        acc = np.array([134, 134, 115, 115, 94, 94, 240, 240, 125, 125, 89, 89])
        difference(diag, one, two, b, jac, np.diff(q, 2, axis=0), acc[None, :, None] * dt**4, 2)
        difference(
            diag,
            one,
            two,
            b,
            jac,
            np.diff(q, axis=0),
            np.array([6, 6, 6, 6, 6, 6, 14, 14, 7, 7, 6, 6])[None, :, None] * dt**2,
            1,
        )
        levels = np.tile([0.113, 0.113, 0.096, 0.096, 0.096, 0.096, 0.11, 0.11, 0.105, 0.105, 0.12, 0.12], (n, 1))
        levels[:, 10:] = off + 0.001
        y = q[:, :, 1] - levels
        residual(jac[:, :, 1], y, 4500.0 * (y < 0))
        for a, d, margin in [(4, 5, 0.164), (8, 9, 0.163), (10, 11, 0.204), (6, 10, 0.29), (7, 11, 0.29)]:
            gap = q[:, a] - q[:, d]
            row = (unit(gap)[:, None] @ (jac[:, a] - jac[:, d]))[:, 0]
            below = np.minimum(0, norm(gap) - margin)
            residual(row, below, 590.0 * (below < 0))
        for i in [2, 3, 4, 5]:
            axis = q[:, :2].mean(1) - c
            fl = np.clip(dot(q[:, i] - c, axis) / dot(axis, axis), 0.05, 1)
            gap = q[:, i] - c - axis * fl[:, None]
            row = jac[:, i] - jc - fl[:, None, None] * (jac[:, :2].mean(1) - jc)
            row = (unit(gap)[:, None] @ row)[:, 0]
            below = np.minimum(0, norm(gap) - (0.25 if i >= 4 else 0.215))
            residual(row, below, (2200.0 if i >= 4 else 680.0) * (below < 0))
        prev = norm(base[:, 10:] - ball[:, None])
        residual(jac[:, 10:], q[:, 10:] - base[:, 10:], 1500 * ramp(0.39, 0.21, prev)[:, :, None])
        change = band_solve(diag, one, two, b) * gain[:, None]
        size = np.maximum(np.max(abs(change[:, 6:]), 1) / 0.095, norm(change[:, 3:6]) / 0.172)
        change *= (0.73 if step < 22 else 0.36) / np.maximum(1, size)[:, None]
        q, rotation = retract(q, change)
        total = rotation @ total
    result = rig(w, base, q, total)
    result[gain == 0] = w[gain == 0]
    # Let the head counter-rotate when the body lands on its side.
    if side:
        original = polar((w[:, 14] @ model.inv[model.bones.index(14)])[:, :, :3])
        cur = polar((result[:, 14] @ model.inv[model.bones.index(14)])[:, :, :3])
        flat = unit(original[:, :, 2] * XZ + 0.046 * UP)
        rot = swing(cur[:, :, 2], flat)
        weight = smooth(gain * ramp(-0.18, 0.16, t), 0.088 * fps)
        turn = blend_rotation(np.tile(np.eye(3), (n, 1, 1)), rot, weight)
        result[:, [14, 12, 13], :, :3] = turn[:, None] @ result[:, [14, 12, 13], :, :3]
        end = result[:, 14, :, 3]
        result[:, :, :, 3][:, [12, 13]] = end[:, None] + (
            result[:, :, :, 3][:, [12, 13]] - end[:, None]
        ) @ turn.swapaxes(1, 2)
        for foot in (1, 5):
            mats = polar((result[:, foot] @ model.inv[model.bones.index(foot)])[:, :, :3])
            leg = unit(result[:, foot + 1, :, 3] - result[:, foot, :, 3])
            normal = unit(smooth(leg + 0.47 * UP, 0.1 * fps))
            turn = blend_rotation(np.tile(np.eye(3), (n, 1, 1)), swing(mats[:, :, 1], normal), weight * 0.52)
            result[:, [foot, foot - 1], :, :3] = turn[:, None] @ result[:, [foot, foot - 1], :, :3]
            base = result[:, foot, :, 3]
            result[:, foot - 1, :, 3] = base + apply(turn, result[:, foot - 1, :, 3] - base)
    return result, gain


def brace(w, phase, gain, model, mesh, bends, fps):
    """Transfer weight to the visible surface, not the wrist joint centre."""
    kind, start, end = phase
    t = (np.arange(len(w)) - start) / fps
    side = kind == 'side'
    support = np.argmin(np.median(w[start:end, :, :, 3][:, [10, 18], 1], axis=0))
    j = 8 + 8 * support
    contact = ramp(-0.025, 0.14, t) if side else ramp(0.16, 0.29, t) * ramp(1.36, 0.74, t)
    span = gain * contact
    rows = np.flatnonzero(span > 0)
    if not len(rows):
        return
    part = w[rows].copy()
    for _ in range(2):
        hand = surface_heights(part, model, mesh, bends[rows], [[j]])[:, 0]
        goal = part[:, j, :, 3].copy()
        delta = smooth(np.clip(hand - 0.002, 0, 0.135), 0.029 * fps)
        goal[:, 1] -= delta * span[rows]
        # If the glove is out of reach, slide it back on the ground towards
        # the shoulder. Keep a little elbow flexion during weight transfer.
        upper = part[:, j + 2, :, 3]
        mid = part[:, j + 1, :, 3]
        reach = norm(mid - upper) + norm(part[:, j, :, 3] - mid) - 0.013
        max_xz = np.sqrt(np.maximum(0.001, reach**2 - (upper[:, 1] - goal[:, 1]) ** 2))
        d = (goal - upper) * XZ
        goal -= unit(d) * np.maximum(0, norm(d) - max_xz)[:, None] * span[rows, None]
        place_elbow(part, (j + 2, j + 1, j), goal, mid - upper)
    w[rows] = part


def refine_fall(w, raw, cam, model, pair, mesh, fps, ball, bends, dist):
    phase = floor_phase(w[:, :, :, 3], raw, fps)
    if not phase:
        return
    q, gain = optimize(w, raw, cam, model, pair, fps, phase, ball)
    untwist(q)
    clear_ground(q, model, pair, ball, fps, dist, mesh)
    brace(q, phase, gain, model, mesh, bends, fps)
    land(q, model, mesh, bends, fps, dist, gain > 0)
    w[:] = q
    return phase
