"""Resolve a planted foot incorrectly assigned the moving leg's kick."""

import numpy as np
from kit_motion import UP, XZ, apply, norm, polar, ramp, spin, toward, unit
from kit_pose_solver import NODES, D, band_solve, difference, jacobian, product, projection, retract, rhs, rig


def candidates(w, cam, uv, good, ball, fps):
    """Find a burst of ball speed next to a foot stationary in the camera.

    Intersect each camera ray with the approximate ankle plane. Do not
    relabel a kick on an isolated detection or a moving support foot.
    """
    p = w[:, :, :, 3]
    for j in np.flatnonzero(ball[8:-9, 1] <= 0.22) + 8:
        vel = (ball[j + 1] - ball[j]) * fps
        dv = (ball[j - 1] - ball[j]) * fps + vel
        if not (9 < norm(vel) < 35 and 6 < norm(dv) < 65):
            continue
        side = int(np.argmin(norm(p[j, [1, 5]] - ball[j])))
        if norm(p[j, 1 + 4 * side] - ball[j]) > 0.32:
            continue
        ix = np.arange(j - 2, j + 4)
        ix = ix[good[ix, 10 + side]]
        if len(ix) < 4:
            continue
        mat = cam[ix, :2] - uv[ix, 10 + side, :, None] * cam[ix, 2:3]
        if np.any(abs(np.linalg.det(mat[:, :, [0, 2]])) < 1e-8):
            continue
        pt = np.linalg.solve(mat[:, :, [0, 2]], (-mat[:, :, 3] - 0.135 * mat[:, :, 1])[:, :, None])[:, :, 0]
        anchor = np.median(pt, axis=0)
        if norm(pt - anchor).max() > 0.22 or norm(ball[j, ::2] - anchor) > 0.58:
            continue
        if norm(p[j + 3, 1 + 4 * side, ::2] - anchor) < 0.50:
            continue
        if norm(ball[j, ::2] - anchor) <= 0.25:
            continue
        yield j, side, anchor


def boot_target(model, mesh, foot, basis, heading, ball):
    # Find the ankle at which the surface, rather than the ankle joint,
    # lies one ball radius from the ball centre.
    ankle = np.linalg.inv(model.inv[model.bones.index(foot)])[:3, 3]
    offset = mesh[:, :3] - ankle
    cloud = offset[(mesh[:, 1] < 0.128) & (np.sign(ankle[0]) * mesh[:, 0] > 0)] @ basis.T
    y = max(0.14, -cloud[:, 1].min() + 0.014)
    f = cloud @ heading
    lateral = cloud @ np.cross(UP, heading)
    disc = 0.105**2 - lateral**2 - (cloud[:, 1] + y - ball[1]) ** 2
    if not np.any(disc > 0):
        return None
    distance = (f[disc > 0] + np.sqrt(disc[disc > 0])).max()
    return ball * XZ - distance * heading + UP * y


def plant(w, cam, uv, good, ball, fps, model, mesh, *, events=None, delay=0.0):
    """Solve both legs together only when a reliable footprint contradicts the kick."""
    out = w.copy()
    last = -1
    if events is None:
        events = candidates(w, cam, uv, good, ball, fps)
    for j, s, anchor in events:
        ids = np.arange(max(0, j - round(0.42 * fps)), min(len(w), j + round(0.54 * fps) + 1))
        if ids[0] <= last:
            continue
        t = (ids - j - delay) / fps
        phase = (t >= -0.08) & (t <= 0.12)
        if delay:
            phase = (t >= -0.145) & (t <= 0.096)
        i = int(np.where(ids == j)[0][0])
        base = w[ids].copy()
        p = base[:, :, :, 3]
        ref = p[:, NODES]
        n = len(ids)
        gain = ramp(t[0], -0.15, t) * ramp(t[-1], 0.21, t)
        # Reconstruct stance about the centre of the measured support patch.
        origin = np.array([anchor[0], 0.0, anchor[1]])
        path = unit(XZ * (p[i + 2, 23] - p[i - 2, 23]))
        hit = unit(XZ * (ball[j] - p[i, 3 + 4 * (1 - s)]))
        if delay:
            hit = unit(hit + 0.66 * unit(XZ * (ball[j + 1] - ball[j])))
        if min(norm(path), norm(hit)) < 0.99:
            continue
        feet = []
        for r in range(2):
            c = 1 + 4 * r
            old = base[:, c] @ model.inv[model.bones.index(c)]
            direction = path if r == s else hit
            orient = np.stack((np.cross(UP, direction), UP, direction), axis=1)
            if delay and r != s:
                orient = orient @ spin(np.array([0.57, 0.0, 0.0]))
            u = ramp(-0.26, -0.085, t) * ramp(0.38, 0.115, t)
            if r != s:
                u = (
                    ramp(-0.17, -0.025, t) * ramp(0.37, 0.035, t)
                    if delay
                    else ramp(-0.17, -0.015, t) * ramp(0.28, 0.03, t)
                )
            u *= gain
            rot = toward(polar(old[:, :, :3]), orient, u)
            sc = norm(old[:, :, 0])
            ankle = np.linalg.inv(model.inv[model.bones.index(c)])[:3, 3]
            cloud = mesh[(mesh[:, 1] < 0.105) & (np.sign(ankle[0]) * mesh[:, 0] > 0), :3] - ankle
            floor = -(rot[:, 1] @ cloud.T).min(1) * sc
            feet.append((floor, rot, sc))
        target = boot_target(model, mesh, 1 + 4 * (1 - s), feet[1 - s][1][i] * feet[1 - s][2][i], hit, ball[j])
        if target is None:
            continue
        if delay:
            target -= 0.001 * hit
            # At impact the planted boot does not move. The other ankle
            # approaches through the interval between two recorded poses.
            velocity = unit(XZ * (p[i + 2, 1 + 4 * (1 - s)] - p[i - 2, 1 + 4 * (1 - s)]))
            span = velocity * min(0.34, 8.0 / fps)
            span[1] = 0.0
        rot = np.tile(np.eye(3), (n, 1, 1))
        q = ref.copy()
        for _ in range(30):
            jac = jacobian(q) * gain[:, None, None, None]
            weight = np.array([3, 3, 5, 5, 5, 5, 3, 3, 0.9, 0.9, 0.25, 0.25])
            diag = product(jac * weight[None, :, None, None], jac)
            b = -rhs(jac * weight[None, :, None, None], q - ref)
            one = np.zeros_like(diag[1:])
            two = np.zeros_like(diag[2:])
            diag[:, np.arange(D), np.arange(D)] += 0.18
            xy, J = projection(q, cam[ids])
            scale = np.maximum(norm(J[:, :, 1, :]), 10)
            error = (xy - uv[ids]) / scale[:, :, None]
            jxy = (J / scale[:, :, None, None]) @ jac
            imweight = good[ids] * np.array([6, 6, 6, 6, 6, 6, 8, 8, 22, 22, 16, 16]) / (1 + norm(error))
            Jw = jxy * imweight[:, :, None, None]
            diag += product(Jw, jxy)
            b -= rhs(Jw, error)
            difference(
                diag,
                one,
                two,
                b,
                jac,
                np.diff(q, 2, axis=0),
                np.array([26] * 6 + [40] * 2 + [78 if delay else 36] * 2 + [12] * 2)[None, :, None],
                2,
            )
            difference(
                diag,
                one,
                two,
                b,
                jac,
                np.diff(q - ref, axis=0),
                np.array([5] * 6 + [4] * 2 + [2] * 2 + [0.3] * 2)[None, :, None],
                1,
            )
            for r in range(2):
                foot = 10 + r
                floor = feet[r][0]
                target0 = np.zeros_like(q[:, foot])
                target0[:] = origin if r == s else target
                wgt = np.zeros_like(target0)
                if r == s:
                    target0[:, 1] = floor + 0.009
                    wgt[:] = (2500 * phase + 16 * ramp(-0.19, -0.09, t) * ramp(0.26, 0.13, t))[:, None]
                elif delay:
                    target0[i] = target - span * delay
                    target0[i + 1] = target + span * (1 - delay)
                    wgt[i : i + 2] = 18000
                else:
                    wgt[i] = 18000
                sub = q[:, foot] - target0
                below = q[:, foot, 1] < floor
                sub[below, 1] = q[below, foot, 1] - floor[below]
                wgt[below, 1] += 1200
                j0 = jac[:, foot]
                diag += product(j0 * wgt[:, :, None], j0)
                b -= rhs(j0 * wgt[:, :, None], sub)
                # Favour a knee pointing towards play, even in a long follow-through.
                bend = q[:, 8 + r] - 0.5 * (q[:, 6 + r] + q[:, 10 + r])
                v = jac[:, 8 + r] - 0.5 * (jac[:, 6 + r] + jac[:, 10 + r])
                refdir = unit(path + hit)
                off = np.minimum(bend @ refdir - 0.04, 0.0)
                dv = refdir @ v
                wt = 40 * (off < 0)
                diag += wt[:, None, None] * dv[:, :, None] * dv[:, None, :]
                b -= dv * (wt * off)[:, None]
            step = band_solve(diag, one, two, b) * gain[:, None]
            step *= min(0.76, 0.086 / max(0.01, abs(step).max()))
            q, R = retract(q, step)
            rot = R @ rot
        res = rig(base, ref, q, rot)
        for r in range(2):
            c = 1 + 4 * r
            turn = feet[r][1] @ polar((base[:, c] @ model.inv[model.bones.index(c)])[:, :, :3]).swapaxes(1, 2)
            res[:, c - 1 : c + 1, :, :3] = turn[:, None] @ base[:, c - 1 : c + 1, :, :3]
            res[:, c - 1, :, 3] = res[:, c, :, 3] + apply(turn, p[:, c - 1] - p[:, c])
        err = norm((1 - delay) * q[i, 11 - s] + delay * q[i + 1, 11 - s] - target)
        drift = norm(q[phase, 10 + s] * XZ - origin).max()
        if err < 0.035 and drift < 0.05:
            out[ids] = res
            last = ids[-1]
    return out
