"""Experimental articulated reconstruction of an upright football action from a single view.

The state variables are joint angles and one root translation. Positive knee
and elbow flexion have opposite signs in the two sagittal chains.
"""

import numpy as np
import torch as th
from kit_look import image_basis
from kit_motion import UP, XZ, dot, norm, polar, ramp, smooth, swing, unit
from kit_pose_solver import NODES


def tensor(a):
    return th.as_tensor(a, dtype=th.float64)


def rot(a, axis):
    c, s = a.cos(), a.sin()
    z = th.zeros_like(c)
    o = th.ones_like(c)
    mat = ((o, z, z, z, c, -s, z, s, c), (c, z, s, z, o, z, -s, z, c), (c, -s, z, s, c, z, z, z, o))[axis]
    return th.stack(mat, -1).reshape(*a.shape, 3, 3)


def move(r, v):
    return (r @ v[..., None])[..., 0]


def axis(r, i):
    return r[..., :, i]


class Chain:
    def __init__(self, w, model, pair):
        self.src = w
        self.model = model
        self.pair = pair
        p = w[:, :24, :, 3]
        parent = np.array([model.parent[k] for k in range(23)])
        self.parent = parent
        d = p[:, :23] - p[:, parent]
        self.length = tensor(norm(d))
        # Recover personal offsets in the bind pose, retaining scale and original weights.
        self.skin0 = polar((w[:, :24] @ model.inv[np.argsort(model.bones)])[:, :, :, :3])
        self.base = tensor(self.skin0.swapaxes(-1, -2) @ w[:, :24, :, :3])
        neutral = (self.skin0[:, parent].swapaxes(-1, -2) @ d[..., None])[..., 0]
        self.off = tensor(unit(np.median(neutral, axis=0)) * norm(d)[..., None])
        down = np.array([0.0, -1.0, 0.0])
        self.bind = {
            j: tensor(swing(self.off[:, j - 1].numpy(), np.broadcast_to(down, (len(p), 3))))
            for j in (3, 2, 7, 6, 10, 9, 18, 17)
        }
        self.sole = []
        for take, basis in pair:
            # Convert model-space sole samples to the local frames of the influencing joints.
            self.sole.append(
                (
                    [model.bones[x] for x in take],
                    tensor((model.inv[take] @ basis.reshape(-1, 4, basis.shape[1])).reshape(len(take) * 4, -1)),
                )
            )

    def fk(self, x):
        p = [None] * 24
        r = [None] * 24
        p[23] = x[:, :3]
        ry = rot(x[:, 3], 1)
        for j, t in [(23, 0.0), (22, 0.33), (21, 0.66), (20, 1.0)]:
            r[j] = ry @ rot(t * x[:, 6], 1) @ rot(x[:, 4] + t * x[:, 7], 0) @ rot(x[:, 5] + t * x[:, 8], 2)

        def attach(j):
            par = self.parent[j]
            p[j] = p[par] + move(r[par], self.off[:, j])

        for j in (22, 21, 20, 15):
            attach(j)
        for j, t in [(15, 0.42), (14, 1.0)]:
            r[j] = r[20] @ rot(t * x[:, 9], 1) @ rot(t * x[:, 10], 0) @ rot(t * x[:, 11], 2)
        r[12] = r[13] = r[14]
        for j in (14, 12, 13):
            attach(j)
        for side, sign in enumerate([1, -1]):
            a = 3 + side * 4
            i = 12 + side * 7
            attach(a)
            thigh = ry @ rot(x[:, i] * sign, 1) @ rot(sign * x[:, i + 1], 2) @ rot(-x[:, i + 2], 0)
            shin = thigh @ rot(x[:, i + 3], 0)
            r[a] = thigh @ self.bind[a]
            r[a - 1] = shin @ self.bind[a - 1]
            r[a - 2] = r[a - 3] = ry @ rot(x[:, i + 4] * sign, 1) @ rot(x[:, i + 5], 0) @ rot(x[:, i + 6], 2)
            for k in (a - 1, a - 2, a - 3):
                attach(k)
            a = 10 + side * 8
            i = 26 + side * 5
            r[a + 1] = r[20] @ rot(sign * x[:, i + 4], 2)
            attach(a + 1)
            attach(a)
            upper = r[20] @ rot(-x[:, i], 0) @ rot(x[:, i + 1] * sign, 2) @ rot(sign * x[:, i + 2], 1)
            lower = upper @ rot(-x[:, i + 3], 0)
            r[a] = upper @ self.bind[a]
            r[a - 1] = r[a - 2] = lower @ self.bind[a - 1]
            attach(a - 1)
            attach(a - 2)
        return th.stack(p, dim=1), th.stack(r, dim=1)

    def forward(self, p, r):
        return th.cat((r @ self.base, p[..., None]), -1)

    def shoe(self, w):
        return [w[:, ids].transpose(1, 2).reshape(len(w), 3, -1) @ basis for ids, basis in self.sole]


def evidence(w, cam, samples):
    """Estimates are image relative. A back-facing body has negative signed width."""
    obs = np.median(samples, axis=0)
    root = w[:, 23, :, 3]
    _, j = image_basis(cam, root)
    scale = norm(j[:, 0] * XZ).clip(8)
    right = unit(j[:, 0] * XZ)
    toward = np.cross(right, UP)
    front = np.arctan2(toward[:, 0], toward[:, 2])
    xy = obs[:, :, :2]
    spread = norm(samples[:, :, :, :2] - xy[None]).mean(0) / scale[:, None]
    trust = ramp(0.22, 0.62, obs[:, :, 2]) * ramp(0.18, 0.028, spread)
    u = xy[:, :, 0] / scale[:, None]
    wide = (u[:, 5] - u[:, 6]) / 0.365
    hips = (u[:, 11] - u[:, 12]) / 0.213
    toe = (u[:, [17, 20]] - u[:, [19, 22]]) / 0.226
    bent = (u[:, 13:15] - 0.5 * (u[:, 11:13] + u[:, 15:17])) / 0.16
    face = (u[:, 0] - u[:, 3:5].mean(1)) / 0.104
    rows = np.column_stack([wide, hips, toe, bent, face])
    weights = np.stack(
        [trust[:, ids].min(1) for ids in ([5, 6], [11, 12], [17, 19], [20, 22], [11, 13, 15], [12, 14, 16], [0, 3, 4])],
        1,
    )
    return obs, scale, right, front, trust, rows, weights


def pathway(front, rows, weights, fps):
    """Lowest cost continuous world yaw. Both depth signs compete at every frame."""
    grid = np.arange(96) * 2 * np.pi / 96
    phase = grid[None, :] - front[:, None]
    pred = np.stack([np.cos(phase)] * 2 + [np.sin(phase)] * 5, axis=-1)
    diff = pred - np.clip(rows, -1, 1)[:, None]
    costs = (np.sqrt(0.20 + diff * diff) * weights[:, None] * [1.4, 1.35, 0.86, 0.86, 0.58, 0.58, 0.44]).sum(-1)
    distance = np.abs((grid[None] - grid[:, None] + np.pi) % (2 * np.pi) - np.pi) * fps
    steps = 0.022 * distance**2 + 1.5 * np.maximum(distance - 5.8, 0) ** 2
    back = []
    score = costs[0]
    for cost in costs[1:]:
        c = score[:, None] + steps
        back.append(c.argmin(0))
        score = c.min(0) + cost
    path = [score.argmin()]
    for prev in reversed(back):
        path.append(prev[path[-1]])
    return smooth(np.unwrap(grid[path[::-1]]), fps * 0.055)


def regions(w, cam, samples, fps):
    """Find sustained contradictions before a fit. Suppress low bodies and isolated detections."""
    _, _, right, front, _, rows, weights = evidence(w, cam, samples)
    yaw = pathway(front, rows, weights, fps)
    p = w[:, :, :, 3]
    old = unit(np.cross(p[:, 3] - p[:, 7], UP))
    side = dot(old, right)
    cues = rows[:, 2:] * weights[:, 2:]
    sign = np.sign(np.sin(yaw - front))
    conflict = (side * sign < -0.23) & (np.sin(yaw - front) * sign > 0.36) & ((cues * sign[:, None] > 0.24).sum(1) >= 3)
    upright = (p[:, 23, 1] > 0.76) & (p[:, 14, 1] - p[:, 23, 1] > 0.35)
    active = np.flatnonzero(conflict & upright)
    if len(active):
        for part in np.split(active, np.flatnonzero(np.diff(active) > fps * 0.20) + 1):
            if len(part) < max(4, round(0.23 * fps)):
                continue
            a, b = part[0], part[-1]
            for _ in range(round(0.48 * fps)):
                if a > 0 and upright[a - 1]:
                    a -= 1
                if b + 1 < len(p) and upright[b + 1]:
                    b += 1
            if np.all(upright[a : b + 1]):
                yield a, b + 1


def screen(points, cam):
    pixels = points @ cam[:, :, :3].transpose(1, 2) + cam[:, None, :, 3]
    return pixels[:, :, :2] / pixels[:, :, 2:]


def reprojection(p, r, cam):
    axes = r[:, 14]
    mid = p[:, 14] + 0.126 * axis(axes, 1)
    nose = mid + 0.109 * axis(axes, 2) - 0.018 * axis(axes, 1)
    face = th.stack(
        [
            nose,
            *[mid + 0.091 * axis(axes, 2) + 0.014 * axis(axes, 1) + s * 0.031 * axis(axes, 0) for s in (1, -1)],
            *[mid + s * 0.075 * axis(axes, 0) for s in (1, -1)],
        ],
        1,
    )
    feet = []
    for a, s in [(1, 1), (5, -1)]:
        heel = p[:, a] - 0.098 * axis(r[:, a], 1) - 0.047 * axis(r[:, a], 2)
        toe = p[:, a] - 0.095 * axis(r[:, a], 1) + 0.188 * axis(r[:, a], 2) + 0.046 * s * axis(r[:, a], 0)
        feet.extend([toe - 0.033 * s * axis(r[:, a], 0), toe + 0.033 * s * axis(r[:, a], 0), heel])
    return screen(th.cat([face, p[:, NODES], th.stack(feet, 1)], 1), cam)


def optimize(w, model, pair, cam, samples, ball, fps, iterations=185, *, seed=None, initial_only=False, prior=None):
    from scipy.optimize import minimize

    obs, scale, right, front, trust, rows, weights = evidence(w, cam, samples)
    yaw = pathway(front, rows, weights, fps)
    chain = Chain(w, model, pair)
    # Units for angles below are radians. The boxes are a conservative
    # search space for upright reception and cutting, not limits for a dive.
    leg = [0.13, 0.14, 0.42, 0.71, -0.11, 0.05, 0.0]
    arm = [-0.32, 0.43, -0.24, 1.04, 0.02]
    init = np.zeros((len(w), 36))
    init[:, :3] = w[:, 23, :, 3]
    init[:, 3] = yaw
    init[:, 4:] = [0.09, 0, 0, 0.1, 0, 0, 0.15, 0] + leg * 2 + arm * 2
    leglo = [-0.56, -0.52, -0.72, 0.035, -1.23, -0.52, -0.45]
    leghi = [1.10, 1.22, 2.1, 2.4, 1.15, 1.20, 0.45]
    armlo = [-1.42, 0.015, -1.83, 0.07, -0.19]
    armhi = [2.19, 1.93, 1.36, 2.47, 0.26]
    lo = np.array(
        [-0.44, -0.44, -0.44, -1.06, -0.34, -0.33, -0.74, -0.24, -0.41, -1.25, -0.60, -0.43] + leglo * 2 + armlo * 2
    )
    hi = np.array([0.44, 0.27, 0.44, 1.06, 0.58, 0.33, 0.74, 0.57, 0.41, 1.25, 0.78, 0.43] + leghi * 2 + armhi * 2)
    std = tensor(
        [0.21, 0.17, 0.21, 0.38, 0.245, 0.21, 0.38, 0.27, 0.2, 0.6, 0.35, 0.2]
        + [0.43, 0.44, 0.74, 0.76, 0.53, 0.42, 0.24] * 2
        + [0.9, 0.63, 0.89, 0.87, 0.15] * 2
    )
    start = tensor(init)
    gain = np.array(
        [0.17, 0.16, 0.17, 0.48, 0.41, 0.42, 0.62, 0.48, 0.53, 1.1, 0.78, 0.74]
        + [0.84, 0.39, 0.39, 0.6, 1.12, 0.98, 0.98] * 2
        + [0.92, 0.81, 1.44, 1.21, 0.49] * 2
    )
    offset = np.zeros_like(init)
    offset[:, :4] = init[:, :4]
    tcam = tensor(cam)
    xy = tensor(obs[:, :, :2])
    inv = tensor(1 / scale[:, None, None])
    coeff = tensor(
        trust
        * np.array(
            [
                1.45,
                0.38,
                0.38,
                0.8,
                0.8,
                1.2,
                1.2,
                0.83,
                0.83,
                0.74,
                0.74,
                0.69,
                0.69,
                1.5,
                1.5,
                1.32,
                1.32,
                0.81,
                0.45,
                0.70,
                0.81,
                0.45,
                0.70,
            ]
        )
    )
    mask = tensor(weights[:, [6, 2, 3]])
    cues = tensor(np.clip(rows[:, [6, 2, 3]], -1, 1))
    stride = tensor(right)
    b = tensor(ball)
    rate = fps / 25
    # The arms are frequently foreshortened. Accept weak but consistent
    # vertical evidence independently of a disputed horizontal coordinate.
    armids = [7, 8, 9, 10]
    vspread = np.abs(samples[:, :, armids, 1] - obs[None, :, armids, 1]).mean(0) / scale[:, None]
    armtrust = tensor(ramp(0.18, 0.47, obs[:, armids, 2]) * ramp(0.16, 0.034, vspread))
    phase = None
    guidance = None

    def objective(z):
        x = tensor(z.reshape(len(w), -1) * gain).requires_grad_(True)
        p, r = chain.fk(x)
        pred = reprojection(p, r, tcam)
        error = (pred - xy) * inv

        def penalty(res):
            return res.square().sum()

        # Pseudo-Huber: downweight exchanged or hidden wrists without averaging the two arms.
        loss = (coeff * (th.sqrt(1 + error.square().sum(2) / 0.058**2) - 1) * 6.8).sum()
        loss += (armtrust * (th.sqrt(1 + (error[:, armids, 1] / 0.06).square()) - 1) * 6.7).sum()
        loss += penalty(th.relu(x[:, 4] + x[:, 7] + x[:, 10] - 0.73) * 7)
        aims = th.stack(
            [axis(r[:, 14], 2), *[axis(r[:, j], 2) + sign * 0.20 * axis(r[:, j], 0) for j, sign in [(1, 1), (5, -1)]]],
            1,
        )
        loss += penalty(((aims * stride[:, None]).sum(2) - cues) * mask) * 6.4
        loss += 0.46 * penalty((x - start) / std)
        loss += 0.8 * penalty((x[:, [12, 19]] - x[:, [16, 23]] - 0.20) / 0.32)
        # Limit the angle between the shank and the plane of the foot.
        pitch = x[:, [15, 22]] - x[:, [14, 21]] - x[:, [17, 24]]
        loss += penalty(th.relu(abs(pitch - 0.07) - 0.47) * 11)
        loss += penalty(th.relu(abs(x[:, [13, 20]]) - 0.57) * 5)
        loss += penalty(th.relu(abs(x[:, [8, 11]]) - 0.24) * 6)
        loss += penalty(th.relu(abs(x[:, 4] + x[:, 7] - 0.22) - 0.38) * 8)
        loss += penalty(th.relu(0.145 - th.linalg.vector_norm(p[:, 1] - p[:, 5], dim=1)) * 51)
        loss += penalty(th.relu(0.141 - th.linalg.vector_norm(p[:, 2] - p[:, 6], dim=1)) * 50)
        for elbow in (9, 17):
            for point in (p[:, elbow], p[:, elbow - 1], (p[:, elbow] + p[:, elbow - 1]) * 0.5):
                v = point - p[:, 20]
                lateral = (v * r[:, 20, :, 0]).sum(1)
                depth = (v * r[:, 20, :, 2]).sum(1)
                loss += penalty(th.relu(1 - (lateral / 0.235) ** 2 - (depth / 0.2) ** 2) * 6)
        # Smooth joint angles and actual hand paths. The original skeleton is
        # only a positional prior at the root and a weak prior at the ankles.
        loss += 0.23 * penalty(th.diff(x, dim=0) * rate / (std * 0.36))
        loss += 0.46 * penalty(th.diff(x, n=2, dim=0) * rate**2 / (std * 0.092))
        mobile = p[:, [8, 16, 2, 6, 1, 5, 14]]
        loss += penalty(th.diff(mobile, n=2, dim=0) * rate**2 / 0.054)
        skin = chain.forward(p, r)
        soles = chain.shoe(skin)
        height = th.stack([sole[:, 1].amin(1) for sole in soles], 1)
        loss += penalty(th.relu(0.003 - height) / 0.004)
        loss += penalty(height.amin(1) / (0.021 if phase is None else 0.011))
        loss += penalty(height / 0.125)
        for side, foot in enumerate(soles):
            nearest = (foot - b[:, :, None]).square().sum(1).amin(1).clamp(min=1e-8).sqrt()
            loss += penalty(th.relu(0.12 - nearest) / 0.005)
            v = th.maximum(foot[1:, 1], foot[:-1, 1])
            h, i = v.min(1)
            rows_ = th.arange(len(i))
            d = (foot[1:] - foot[:-1])[rows_, :, i]
            if phase is None:
                stance = th.sigmoid((0.033 - h.detach()) / 0.012)
                loss += (stance * th.log1p(d.square().sum(1) / 0.025**2) * 1.3).sum()
            else:
                plant, carry, contacts = phase
                d = (foot[1:] - foot[:-1])[rows_, :, contacts[side]]
                # One physical material point is compared across both frames.
                loss += penalty(d * plant[:, side, None] / 0.0057)
                loss += penalty((height[1:, side] - 0.002) * plant[:, side] / 0.005)
                loss += penalty(th.relu(carry[:, side] - height[:, side]) / 0.009)
        if phase is not None:
            loss += penalty(
                th.diff(p[:, [2, 6, 9, 17, 14]], n=2, dim=0)
                * rate**2
                / tensor([0.006, 0.006, 0.023, 0.023, 0.020])[None, :, None]
            )
            loss += penalty(th.diff(p[:, [8, 16, 14, 2, 6]], n=3, dim=0) * rate**3 / 0.017)
            loss += penalty(th.diff(x[:, :12], n=2, dim=0) * rate**2 / (std[:12] * 0.072))
        if guidance is not None:
            loss += guidance(p, height)
        loss.backward()
        return loss.item(), (x.grad.numpy() * gain).ravel()

    bounds = np.stack([(offset + lo) / gain, (offset + hi) / gain], -1).reshape(-1, 2)
    options = {'maxiter': iterations, 'maxcor': 18, 'maxls': 28, 'ftol': 1e-10}
    if seed is None:
        seed = minimize(objective, (init / gain).ravel(), method='L-BFGS-B', jac=True, bounds=bounds, options=options).x
    if seed.shape != (len(w) * 36,) or not np.isfinite(seed).all():
        raise ValueError('Bad initial fit')
    if initial_only:
        return seed
    initstate = seed.reshape(len(w), -1) * gain
    trial = chain.forward(*chain.fk(tensor(initstate)))
    phase = contact_plan(chain.shoe(trial), fps)
    if prior is not None:
        guidance = prior(trial.numpy(), phase)
    answer = minimize(
        objective,
        seed,
        method='L-BFGS-B',
        jac=True,
        bounds=bounds,
        options={'maxiter': iterations, 'maxcor': 18, 'maxls': 28, 'ftol': 1e-10},
    )
    state = answer.x.reshape(len(w), -1) * gain
    p, r = chain.fk(tensor(state))
    out = w.copy()
    out[:, :24] = chain.forward(p, r).numpy()
    return out, state, answer.nit, answer.fun


def contact_plan(soles, fps):
    from kit_stride import patch_data

    speeds = []
    heights = []
    contacts = []
    for sole in soles:
        vtx, high, step = patch_data(sole.numpy())
        contacts.append(th.as_tensor(vtx))
        speeds.append(norm(step) * fps)
        heights.append(high)
    v = np.stack(speeds, 1)
    h = np.stack(heights, 1)
    cost = v + np.minimum(h * 12, 1.35)
    near = ramp(0.125, 0.039, h)
    anchor = near * ramp(1.48, 0.67, v)
    support = ramp(3.2, 1.35, v) * ramp(-0.17, 0.54, cost[:, ::-1] - cost) * ramp(0.16, 0.05, h)
    grip = np.maximum(anchor, support)
    swing = (1 - ramp(0.36, 0.78, grip)) * ramp(0.86, 2.1, v) * ramp(-0.48, 0.46, cost - cost[:, ::-1])
    target = np.maximum(np.pad(swing, ((0, 1), (0, 0))), np.pad(swing, ((1, 0), (0, 0))))
    return tensor(grip), tensor(0.055 * smooth(target, 0.034 * fps)), contacts


def merged_windows(ranges):
    """Combine overlapping padded detections but never fill an unrelated gap."""
    start = stop = None
    for a, b in ranges:
        if start is not None and a > stop:
            yield start, stop
            start = stop = None
        if start is None:
            start = a
        stop = max(b, stop or b)
    if start is not None:
        yield start, stop


def pilot(local, poses, mesh, observations, key, out):
    """Save isolated review windows. No splice across a fall or a discontinuity."""
    import json

    from kit_balance import assets
    from kit_motion import read, segments

    model, pair, _ = assets(local, mesh)
    src = local / 'shadow57'
    meta = np.array(read(src / f'meta/{key}.json'))
    data = json.loads((src / f'data/{key}.js').read_bytes()[15:-2])
    w = np.fromfile(poses / f'{key}.bin', '<f4').reshape(len(meta), 26, 3, 4).astype(float)
    frames = meta[:, 0]
    ball = np.array([r.get('b') or [100, 100, 100] for r in data['frames']], float)[:, [0, 2, 1]]
    override = poses / f'{key}.ball.json'
    if override.exists():
        for i, v in read(override).items():
            ball[int(i)] = np.array(v)[[0, 2, 1]]
    with np.load(local / f'worldfit/observed/{key}.npz') as det:
        cam = det['P'][frames]
    with np.load(observations) as d:
        ids = d['idx']
        uv = d['uv']
        if (
            not np.array_equal(d['frames'], frames[ids])
            or len(set(meta[ids, 2])) != 1
            or uv.shape != (3, len(ids), 23, 3)
        ):
            raise ValueError('Track or detector mismatch')
        if not np.array_equal(ids, np.flatnonzero(meta[:, 2] == meta[ids[0], 2])):
            raise ValueError('Expected exactly one full local track')
        if 'scene' in d and d['scene'].item() != key:
            raise ValueError('Wrong scene')
    fps = data['fps']
    uv[:, frames[ids] % 5 == 0] = 0
    out.mkdir(parents=True, exist_ok=True)
    for part in segments(meta[ids], w[ids]):
        track = ids[part]
        if len(part) < max(5, int(fps * 0.23)):
            continue
        ranges = regions(w[track], cam[track], uv[:, part], fps)
        for a, b in merged_windows(ranges):
            selected = track[a:b]
            result, state, it, cost = optimize(
                w[selected], model, pair, cam[selected], uv[:, part[a:b]], ball[frames[selected]], fps
            )
            if not np.isfinite(result).all() or not np.isfinite(cost):
                raise ValueError('Failed pose fit')
            target = out / f'{key}-{meta[selected[0], 2]}-{frames[selected[0]]}.npz'
            with target.open('xb') as f:
                np.savez(f, idx=selected, frame=frames[selected], poses=result.astype('<f4'), state=state)
            print(target, len(result), it, cost)


if __name__ == '__main__':
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'poses', 'mesh', 'observations', 'out']:
        p.add_argument(name, type=Path)
    p.add_argument('key')
    th.set_num_threads(1)
    pilot(**vars(p.parse_args()))
