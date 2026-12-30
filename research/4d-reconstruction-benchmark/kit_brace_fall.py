"""Re-estimate an airborne swinging leg during a seated fall and retain the supporting palm."""

import numpy as np
from kit_axis import clear_ground, limit, reposition
from kit_balance import shoe
from kit_dive import surface_heights
from kit_glide import proximity
from kit_motion import UP, apply, dot, mix, norm, protect, ramp, smooth, swing, unit
from kit_pose_solver import NODES, D, band_solve, difference, jacobian, projection, retract, rig
from kit_relay import compatible
from kit_reproject import accumulate
from native_palm import place_elbow


def seated(p, fps):
    """Select a rapid drop with one elevated boot, a low seat and a bracing arm."""
    low = p[:, 23, 1] < 0.5
    for a, b in np.flatnonzero(np.diff(np.r_[False, low, False])).reshape(-1, 2):
        lead = max(0, a - round(0.44 * fps))
        end = min(b, a + round(0.60 * fps))
        if end - a < round(0.4 * fps) or a - lead < 6:
            continue
        if p[lead:a, 23, 1].max() < 0.75 or p[a:end, 23, 1].min() > 0.30:
            continue
        height = p[lead:end][:, [1, 5], 1].max(0)
        if height.max() < 0.42 or height.min() > 0.31 or p[a:end][:, [8, 16], 1].min() > 0.135:
            continue
        yield a, int(np.argmax(height))


def solve(w, cam, fit, fps, model, pair, mesh, bends, ball, a, side):
    p = w[:, :, :, 3]
    base = p[:, NODES]
    n = len(p)
    dist = proximity(w, ball, model, mesh)
    phase = (np.arange(n) - a) / fps
    active = ramp(-0.55, -0.21, phase) * ramp(0.53, 0.16, phase) * protect(dist.min(1) - 0.258, fps)
    support = 1 - side
    j = 10 + side
    palm = np.zeros((n, 2))
    ids = np.flatnonzero(active)
    if not len(ids):
        return w.copy()
    # Keep a planted forearm and its hand orientation fixed. Do not shift
    # either contact in time to compensate for the other leg.
    palm[ids] = surface_heights(w[ids], model, mesh, bends[ids], [[8, 9], [16, 17]])
    braced = (palm < 0.016) & (base[:, 4:6, 1] < 0.19)
    ground = np.column_stack([shoe(w[:, model.bones] @ model.inv, ps)[:, 1].min(1) for ps in pair])
    xy0, deriv = projection(base, cam)
    scale = norm(deriv[:, :, 1]).clip(10)
    r = (fit[:, :, :2] - xy0) / scale[:, :, None]
    trust = ramp(0.15, 0.55, fit[:, :, 2]) * ramp(0.97, 0.54, norm(r))
    trust *= ramp(0.45, 0.16, phase)[:, None]
    trust[:, 2:6] *= ramp(0.31, 0.09, phase)[:, None]
    if (trust[:, j] > 0.3).sum() < 5:
        return w.copy()
    focus = ramp(-0.42, -0.22, phase) * ramp(0.44, 0.16, phase)
    weight = trust * focus[:, None]
    # Median of the camera-scale residuals, retaining single-frame gaps
    # as low-confidence terms rather than new measurements.
    mass = smooth(weight, 0.038 * fps)
    delta = smooth(weight[:, :, None] * r, 0.038 * fps) / mass.clip(0.04)[:, :, None]
    expected = xy0 + delta * scale[:, :, None]
    obs_w = np.array([4500.0, 4500.0, 3000.0, 3000.0, 4050.0, 4050.0, 5000.0, 5000.0, 4900.0, 4900.0, 7900.0, 7900.0])
    obs_w[j] = 48900.0
    obs_w[j - 2] = 17400.0
    trust = (0.46 * weight + 0.54 * mass) * obs_w
    # Keep the swing in front of the planted side, with a soft limit on
    # the depth change under the monocular camera.
    q = base.copy()
    total = np.tile(np.eye(3), (n, 1, 1))
    coef = np.repeat([360.0, 190.0, 132.0, 840.0, 335.0, 480.0], 2)
    coef[j] = 110
    radius = np.repeat([0.20, 0.31, 0.41, 0.162, 0.26, 0.23], 2)
    radius[j] = 0.53
    accel = np.repeat([12300, 11000, 9600, 14900, 9200, 7400], 2) * (fps / 25) ** 4
    toes = p[:, 0] - p[:, 4]
    for it in range(22):
        jac = jacobian(q) * active[:, None, None, None]
        diag = np.tile(np.eye(D) * 8, (n, 1, 1))
        b = np.zeros((n, D))
        one = np.zeros_like(diag[1:])
        two = np.zeros_like(diag[2:])
        change = q - base
        accumulate(diag, b, jac, change, coef[None, :, None])
        excess = np.maximum(0, 1 - radius / norm(change).clip(0.00001))
        accumulate(diag, b, jac, change * excess[:, :, None], excess[:, :, None] * 15600.0)
        xy, der = projection(q, cam)
        residual = (xy - expected) / scale[:, :, None]
        robust = trust / np.sqrt(1 + (norm(residual) / 0.19) ** 2)
        accumulate(diag, b, (der / scale[:, :, None, None]) @ jac, residual, robust[:, :, None])
        difference(diag, one, two, b, jac, np.diff(change + 0.36 * base, 2, axis=0), accel[None, :, None], 2)
        difference(diag, one, two, b, jac, np.diff(change, axis=0), np.array(620.0 * (fps / 25) ** 2), 1)
        # Keep the chest upright enough for the hand to bear weight.
        hips = jac[:, 6:8].mean(1)
        shift = change[:, 6:8].mean(1)
        accumulate(
            diag,
            b,
            hips,
            shift,
            np.array([650, 5800, 650])[None] + ramp(0.41, 0.27, p[:, 23, 1])[:, None] * np.array([1800, 41000, 1800]),
        )
        collar = jac[:, :2].mean(1) - hips
        lean = change[:, :2].mean(1) - shift
        accumulate(diag, b, collar, lean, np.array([580, 1300, 580]))
        # Leave rigid hand frames fully attached once the palm touches.
        for hand in range(2):
            lock = braced[:, hand]
            for u in (2 + hand, 4 + hand):
                accumulate(diag, b, jac[:, u], change[:, u], 2.5e7 * lock[:, None])
            val = change[:, 4 + hand, 1] + palm[:, hand]
            accumulate(diag, b, jac[:, 4 + hand, 1:2], val[:, None] - 0.001, 1.0e6 * (val[:, None] < 0))
        leg = jac[:, 10:]
        y = ground + change[:, 10:, 1]
        accumulate(diag, b, leg[:, :, 1], y - 0.001, 2.1e6 * (y < 0.001))
        firm = ramp(0.073, 0.021, ground[:, support])
        accumulate(
            diag, b, leg[:, support], change[:, 10 + support], firm[:, None] * np.array([11000.0, 4.0e6, 11000.0])
        )
        joint = toes + change[:, 10] - change[:, 11]
        gap = norm(joint) - 0.142
        accumulate(diag, b, unit(joint)[:, None] @ (leg[:, 0] - leg[:, 1]), gap[:, None], 2.0e5 * (gap[:, None] < 0))
        dx = band_solve(diag, one, two, b) * active[:, None]
        dx *= 0.72 / np.maximum(1, np.max(abs(dx), axis=1) / 0.113)[:, None]
        q, turn = retract(q, dx)
        total = turn @ total
    result = rig(w, base, q, total)
    result[active == 0] = w[active == 0]
    clear_ground(result, model, pair, ball, fps, dist, mesh, pinned=active == 0)
    result[active == 0] = w[active == 0]
    # Carry the boot with the shin on the way up. Keep the sole
    # forward in the sagittal plane, not pointed along the tibia.
    j = 1 + 4 * side
    pos = result[:, :, :, 3]
    fw = unit((result[:, j] @ model.inv[model.bones.index(j)])[:, :, 2])
    tibia = unit(pos[:, j + 1] - pos[:, j])
    perpendicular = unit(UP - dot(UP, tibia)[:, None] * tibia)
    goal = unit(perpendicular - 0.12 * tibia)
    flight = ramp(0.12, 0.58, pos[:, j, 1]) * ramp(0.94, 0.49, abs(dot(UP, tibia)))
    gain = smooth(flight, 0.052 * fps) * active
    rotate = swing(fw, mix(fw, goal, gain))
    result[:, j - 1 : j + 1, :, :3] = rotate[:, None] @ result[:, j - 1 : j + 1, :, :3]
    pos[:, j - 1] = pos[:, j] + apply(rotate, pos[:, j - 1] - pos[:, j])
    limit(result, model, fps, dist, pinned=active == 0)
    result[active == 0] = w[active == 0]
    return result


def seat(w, original, model, pair, mesh, bends, ball, fps):
    # Compute the clearance on the actual mesh and distribute the
    # correction through the bent limbs without lifting the loaded palm.
    dist = proximity(w, ball, model, mesh)
    guard = protect(np.minimum(0.60 - w[:, 23, 1, 3], dist.min(1) - 0.253), fps)
    old = surface_heights(original, model, mesh, bends, [[8], [16]])
    for _ in range(3):
        h = surface_heights(w, model, mesh, bends, [[23, 3, 7, 22], [8], [16]])
        lift = np.maximum(0.001 - h[:, 0], 0) * guard
        lift = np.maximum(lift, smooth(lift, 0.045 * fps) * guard)
        w[:, :24, 1, 3] += lift[:, None]
        for s in range(2):
            j = 8 + s * 8
            locked = ramp(0.045, 0.009, old[:, s])
            needed = guard * np.maximum(0.001 - h[:, 1 + s] - lift, 0) - lift * locked
            diff = np.maximum(needed, smooth(needed, 0.029 * fps) * guard) * (1 - locked) + needed * locked
            ids = np.flatnonzero(abs(diff) > 1.0e-5)
            if len(ids):
                u = w[ids]
                wrist = u[:, j, :, 3] + diff[ids, None] * UP
                pole = u[:, j + 1, :, 3] - u[:, j + 2, :, 3]
                place_elbow(u, (j + 2, j + 1, j), wrist, pole)
                w[ids] = u
            foot = 1 + 4 * s
            y = shoe(w[:, model.bones] @ model.inv, pair[s])[:, 1].min(1)
            offset = np.maximum(0.0004 - y, -lift * ramp(0.092, 0.036, y))
            reposition(w, foot, UP * (guard * offset)[:, None])
        limit(w, model, fps, dist, pinned=guard == 0)
    return w


def recover(w, cam, fit, fps, model, pair, mesh, bends, ball):
    out = w.copy()
    for a, side in seated(w[:, :, :, 3], fps):
        idx = np.arange(max(0, a - round(0.7 * fps)), min(len(w), a + round(0.7 * fps)))
        q = solve(out[idx], cam[idx], fit[idx], fps, model, pair, mesh, bends[idx], ball[idx], a - idx[0], side)
        new = out.copy()
        new[idx] = q
        new = seat(new, w, model, pair, mesh, bends, ball, fps)
        if compatible(new, out, proximity(out, ball, model, mesh), ball, model, mesh):
            out = new
    return out
