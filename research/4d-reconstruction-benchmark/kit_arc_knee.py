"""Filter knee acceleration in the directions allowed by each stance and swing."""

import numpy as np
from kit_balance import shoe
from kit_motion import apply, norm, ramp, segments, spin, swing, unit
from kit_pose_solver import projection
from kit_stride import patch_data
from scipy.linalg import solveh_banded


def bend(hip, knee, ankle, step):
    """Orbit the planted ankle axis first. Flex only if the ankle can move."""
    axis = unit(ankle - hip)
    lateral = np.cross(axis, knee - hip)
    angle = np.clip(step[:, 0] / norm(lateral).clip(1.0e-6), -0.14, 0.14)
    pivot = spin(axis * angle[:, None])
    u = knee - hip
    v = ankle - knee
    heading = apply(pivot, u)
    advance = unit(np.cross(unit(np.cross(ankle - hip, heading)), heading))
    mid = hip + unit(heading + step[:, 1, None] * advance) * norm(u)[:, None]
    end = mid + norm(v)[:, None] * unit(ankle - mid)
    end[step[:, 1] == 0] = ankle[step[:, 1] == 0]
    return mid, end


def adjust(w, foot, free, cam, fps, *, profile=None):
    p = w[:, :, :, 3]
    a, b, c = p[:, foot + 2], p[:, foot + 1], p[:, foot]
    u = b - a
    v = c - b
    n = len(p)
    side = unit(np.cross(c - a, u))
    across = unit(np.cross(side, u))
    radius = norm(np.cross(unit(c - a), u))
    # A nearly straight leg offers little lateral travel.
    lateral = ramp(0.008, 0.064, radius)
    axes = np.stack((side * lateral[:, None], across * free[:, None]), axis=2)
    ankle = unit(v)
    ankle_j = ankle[:, :, None] * (ankle[:, None, :] @ axes)
    _, jac = projection(p[:, [foot + 1, foot]], cam)
    # D2 over the actual clip only. There are no terms across tracker breaks.
    # A row has two unknowns in local directions. Solve the five lower diagonals.
    scale = (fps / 25) ** 4
    accel = np.diff(b, 2, axis=0)
    mag = norm(accel) * fps**2
    strength = scale * (2.5 + 5.0 * ramp(5.0, 17.0, mag))
    if profile is not None:
        # Keep small accelerations small as well. A bounded weight stops a
        # single hard landing from drawing the whole phase towards itself.
        base, peak, low, jerk_weight, gain = profile
        strength = scale * (base + peak * ramp(8.0, 18.0, mag) + low * ramp(7.0, 3.0, mag))
    band = np.zeros((8 if profile is not None else 6, 2 * n))
    rhs = np.zeros((n, 2))

    def block(row, col, mat):
        for j in (0, 1):
            for k in (0, 1):
                d = (row - col) * 2 + j - k
                if d >= 0:
                    band[d, 2 * col + k : 2 * (col + len(mat)) : 2] += mat[:, j, k]

    eye = np.broadcast_to(np.eye(2), (n, 2, 2))
    visible = jac @ np.stack([axes, ankle_j], axis=1)
    screen = np.einsum('tijk,tijl->tkl', visible, visible)
    block(0, 0, eye * 0.96 + 0.00075 * screen + 1.6 * (ankle_j.transpose(0, 2, 1) @ ankle_j))
    for j, f in enumerate((1.0, -2.0, 1.0)):
        part = axes[j : j + n - 2].transpose(0, 2, 1) * f * strength[:, None, None]
        rhs[j : j + n - 2] -= apply(part, accel)
        for k, r in enumerate((1.0, -2.0, 1.0)[: j + 1]):
            block(j, k, r * (part @ axes[k : k + n - 2]))
            block(
                j,
                k,
                r
                * f
                * scale
                * (0.55 * eye[: n - 2] + 1.8 * ankle_j[j : j + n - 2].transpose(0, 2, 1) @ ankle_j[k : k + n - 2]),
            )
    if profile is not None:
        jerk = np.diff(accel, axis=0)
        third = (-1.0, 3.0, -3.0, 1.0)
        for j, f in enumerate(third):
            part = axes[j : j + n - 3].transpose(0, 2, 1) * f * (fps / 25) ** 6 * jerk_weight
            rhs[j : j + n - 3] -= apply(part, jerk)
            for k, r in enumerate(third[: j + 1]):
                block(j, k, r * (part @ axes[k : k + n - 3]))
    local = solveh_banded(band, rhs.ravel(), lower=True).reshape(n, 2)
    step = np.column_stack((lateral * local[:, 0], free * local[:, 1]))
    step /= np.maximum(1.0, norm(step) / 0.031)[:, None]
    if profile is not None:
        step *= gain
    mid, end = bend(a, b, c, step)
    if np.sum(np.diff(mid, 2, axis=0) ** 2) > np.sum(accel**2):
        return
    for node, x, y in [(foot + 2, u, mid - a), (foot + 1, v, end - mid)]:
        w[:, node, :, :3] = swing(x, y) @ w[:, node, :, :3]
    p[:, foot - 1] += end - c
    p[:, foot + 1] = mid
    p[:, foot] = end


def ease(m, w, ball, cam, fps, model, pair, *, profile=None):
    q = w.copy()
    skin = w[:, model.bones] @ model.inv
    for foot, sole in zip((1, 5), pair, strict=True):
        height = shoe(skin, sole)[:, 1].min(1)
        p = w[:, foot, :, 3]
        gap = norm(p - ball[m[:, 0]])
        # Do not let a flex correction displace a boot that might touch the ball or floor.
        allowed = ramp(0.041, 0.087, height) * ramp(0.44, 0.80, np.nan_to_num(gap, nan=2.0))
        for g in segments(m, w):
            if len(g) < 5:
                continue
            block = q[g]
            adjust(block, foot, allowed[g], cam[m[g, 0]], fps, profile=profile)
            # Reject a whole leg segment when a planted sole would lift or a new spin appears.
            rot = block[:, foot + 1 : foot + 3, :, :3]
            rot = rot / np.linalg.norm(rot, axis=2, keepdims=True)
            if np.min((rot[1:] * rot[:-1]).sum((2, 3))) < 1 + 2 * np.cos(np.deg2rad(29.95)):
                continue
            old = shoe(skin[g], sole)
            new = shoe(block[:, model.bones] @ model.inv, sole)
            _, h1, d1 = patch_data(old)
            _, h2, d2 = patch_data(new)
            if np.any((h1 <= 0.02) != (h2 <= 0.02)) or np.any(
                (h1 <= 0.02) & (norm(d1) * fps <= 0.7) & (norm(d2) * fps > 0.7)
            ):
                continue
            q[g] = block
    return q


def motion_cost(q, groups, fps):
    scores = []
    for order in (2, 3):
        part = [norm(np.diff(q[g][:, :, :, 3][:, [2, 6]], n=order, axis=0)).ravel() for g in groups if len(g) > order]
        if part:
            v = np.concatenate(part) * fps**order
            scores.extend(np.percentile(v, [50, 95]))
        else:
            scores.extend([0.0, 0.0])
    return np.array(scores)


def balanced(m, w, ball, cam, fps, model, pair):
    """Balance acceleration and jerk without switching filters within a continuous track."""
    groups = list(segments(m, w))
    ref = motion_cost(w, groups, fps)
    best = w.copy()
    score = 0.0
    bank = [w]

    def change(q):
        return (motion_cost(q, groups, fps) - ref) / np.maximum(ref, 1.0e-6)

    def cost(delta):
        return delta @ np.array([0.22, 0.28, 0.18, 0.32]) + np.maximum(delta, 0.0).sum() * 3.0

    # Start with a simultaneous penalty on high acceleration and jerk.
    # If it redistributes the peaks, vary the balance and then back off.
    for profile in [
        (4.5, 12.0, 2.4, 3.0, 1.0),
        (4.0, 8.0, 5.0, 2.4, 1.0),
        (5.0, 14.0, 7.0, 4.0, 0.78),
        (3.0, 12.0, 2.0, 1.4, 0.62),
        (3.0, 8.0, 4.0, 1.2, 0.46),
        (4.0, 16.0, 6.0, 6.0, 0.4),
    ]:
        q = ease(m, w, ball, cam, fps, model, pair, profile=profile)
        bank.append(q)
        delta = change(q)
        if max(delta[1], delta[3]) > 1.0e-7:
            continue
        loss = cost(delta)
        if loss < score:
            best = q
            score = loss
            if delta.max() <= 0:
                return best
    # Long runs and short changes of direction can require different
    # damping. Swap whole track segments only, never individual frames.
    combined = best.copy()
    for g in sorted(groups, key=len, reverse=True):
        if len(g) < 5:
            continue
        choice = combined[g]
        for q in bank:
            combined[g] = q[g]
            delta = change(combined)
            loss = cost(delta)
            if loss < score and max(delta[1], delta[3]) <= 0:
                choice = q[g]
                score = loss
        combined[g] = choice
    return combined
