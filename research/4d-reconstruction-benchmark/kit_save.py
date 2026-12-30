"""Second pass for stance, head orientation and keeper motion in local replays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_axis import clear_ground, fit
from kit_balance import objective, shoe
from kit_dive import recover
from kit_look import direction, image_basis
from kit_motion import UP, XZ, apply, dot, norm, polar, protect, ramp, read, segments, smooth, spin, unit
from kit_pose_solver import NODES, retract, rig
from kit_stride import patch_data, untwist


def signed(a, b):
    return np.arctan2(np.cross(a, b)[:, 1], dot(a, b))


def turn_head(w, model, cam, face, fps):
    p = w[:, :, :, 3]
    target, drop, conf = direction(cam, face, p[:, 14])
    upright = ramp(0.23, 0.48, p[:, 14, 1] - p[:, 23, 1]) * ramp(0.42, 0.82, p[:, 23, 1])
    conf *= upright
    if not conf.any():
        return
    old = polar((w[:, 14] @ model.inv[model.bones.index(14)])[:, :, :3])
    base = unit(old[:, :, 2] * XZ)
    chest = unit(np.cross(p[:, 10] - p[:, 18], UP))
    side = np.cross(UP, chest)
    mean = smooth(conf[:, None] * target, 0.085 * fps)
    gain = ramp(0.065, 0.54, norm(mean)) * upright
    aim = unit(mean)
    _, jac = image_basis(cam, p[:, 14])
    right = unit(jac[:, 0] * XZ)
    observed = dot(aim, right)
    # A yaw and its reflected solution can project to the same horizontal
    # position. Compare candidates reachable by the neck and upper trunk.
    angles = np.deg2rad(np.arange(-110, 111, 5))
    candidates = np.cos(angles)[None, :, None] * chest[:, None] + np.sin(angles)[None, :, None] * side[:, None]
    horizontal = (candidates * right[:, None]).sum(2)
    wrong = np.maximum(0, -horizontal * observed[:, None])
    cost = 3.0 * (horizontal - observed[:, None]) ** 2 + 3.1 * wrong
    cost += 0.78 * (1 - (candidates * aim[:, None]).sum(2)) + 0.18 * (1 - (candidates * base[:, None]).sum(2))
    cost += 0.16 * np.maximum(abs(angles) - 1.21, 0) ** 2
    choice = angles[cost.argmin(1)]
    excess = np.sign(choice) * np.maximum(0, abs(choice) - 1.32)
    needs_turn = ramp(0.12, -0.12, observed * dot(base, right))
    twist = smooth(excess * gain * (0.28 + 0.72 * needs_turn), 0.11 * fps) * upright
    # Share a sustained correction across the spine. Keep limb lengths fixed.
    d = np.broadcast_to(np.eye(3), (len(w), 24, 3, 3)).copy()
    for nodes, fraction in [
        ([22], 0.32),
        ([21], 0.68),
        ([20, 11, 19], 1.0),
        ([15], 1.0),
        ([10, 18], 0.08),
        ([9, 17, 8, 16], 0.07),
    ]:
        d[:, nodes] = spin((twist * fraction)[:, None] * UP)[:, None]
    angle0 = signed(chest, base)
    theta = angle0 + gain * np.arctan2(np.sin(choice - angle0), np.cos(choice - angle0))
    relative = np.clip(theta - twist, -1.395, 1.395)
    az = angle0 + upright * (relative + twist - angle0)
    goal = chest * np.cos(az[:, None]) + side * np.sin(az[:, None])
    goal = unit(smooth(goal, 0.070 * fps))
    turn = signed(base, goal) * ramp(0.02, 0.42, smooth(gain, 0.10 * fps))
    turn = np.clip(turn, -1.58, 1.58)
    neck = unit(p[:, 14] - p[:, 15])
    d[:, 15] = d[:, 15] @ spin(neck * (0.43 * (turn - twist))[:, None])
    yaw = spin(turn[:, None] * UP)
    pitch = np.arcsin(np.clip(-old[:, 1, 2], -1, 1))
    dip = smooth(drop * conf, 0.12 * fps) / np.maximum(0.05, smooth(conf, 0.12 * fps))
    bend = spin(np.cross(UP, apply(yaw, base)) * smooth(gain * (dip - pitch) * 0.27, 0.09 * fps)[:, None])
    d[:, [14, 12, 13]] = (bend @ yaw)[:, None]
    before = p.copy()
    w[:, :24, :, :3] = d @ w[:, :24, :, :3]
    for j in [21, 20, 11, 19, 15, 14, 12, 13, 10, 9, 8, 18, 17, 16]:
        a = model.parent[j]
        p[:, j] = p[:, a] + apply(d[:, a], before[:, j] - before[:, a])


def sprint(w, model, pair, dist, obs, fps):
    p = w[:, :, :, 3]
    speed = norm(np.gradient(smooth(p[:, 23], 0.072 * fps), axis=0)) * fps
    active = smooth(ramp(1.45, 2.85, speed), fps * 0.15)
    active[active < 0.04] = 0
    safe = np.minimum.reduce(
        [dist.min(1) - 0.405, p[:, 23, 1] - 0.65, p[:, 14, 1] - p[:, 23, 1] - 0.30, p[:, [8, 16], 1].min(1) - 0.23]
    )
    gain = protect(safe, fps) * active
    if gain.max() < 0.08:
        return
    skin = w[:, model.bones] @ model.inv
    floor, shifts, weights = [], [], []
    for basis in pair:
        x = shoe(skin, basis)
        _, high, step = patch_data(x)
        v = norm(step) * fps
        low = ramp(0.035, 0.015, high)
        floor.append(x[:, 1].min(1))
        lock = 2600 * ramp(1.8, 0.66, v) ** 3 + 14 * ramp(2.7, 1.55, v)
        brake = 0.055 + 0.116 * ramp(3.2, 5.3, v)
        shifts.append(step)
        weights.append(low * (lock + brake))
    floor = np.stack(floor, 1)
    slides = np.stack(shifts, 1)
    contact = (floor, slides, np.stack(weights, 1), p[:, 0] - p[:, 4])
    base = p[:, NODES]
    targets = base[:, 10:].copy()
    rapid = norm(smooth(slides, 0.038 * fps)) * fps
    swing = ramp(2.4, 5.7, rapid)
    air = np.minimum(np.vstack([swing, np.zeros(2)]), np.vstack([np.zeros(2), swing]))
    height = 0.001 + 0.043 * smooth(air, 0.047 * fps)
    targets[:, :, 1] += np.maximum(0, height - floor)
    anchor = np.tile([19.0, 630.0, 19.0], (len(w), 2, 1))
    q = base.copy()
    total = np.tile(np.eye(3), (len(w), 1, 1))
    for scale in [0.46, 0.62, 0.62, 0.58, 0.52, 0.45, 0.4, 0.36, 0.44, 0.44, 0.49, 0.65, 0.76, 0.9]:
        step = objective(q, base, obs, contact, gain, fps, refine=True, foot_prior=(targets, anchor), running=True)
        step *= scale / np.maximum(1, np.max(abs(step[:, 6:]), 1) / 0.034)[:, None]
        q, turn = retract(q, step)
        total = turn @ total
    result = rig(w, base, q, total)
    w[gain > 0] = result[gain > 0]


def update(key, local, meta, w, model, pair, ball, fps, cam, face, uv, good, mesh):
    with np.load(local / f'restore/candidate/{key}.npz') as det:
        idx = det['idx']
    raw = np.zeros((len(w), 17, 3))
    with np.load(local / f'worldfit/observed/{key}.npz') as det:
        raw[idx] = det['uv']
    raw[meta[:, 0] % 5 == 0] = 0
    bends = np.fromfile(local / f'shadow57/palm/{key}.weights', '<f4').reshape(-1, 4)
    for ids in segments(meta, w):
        if len(ids) < 4:
            continue
        track = w[ids]
        p = track[:, :, :, 3]
        dist = np.column_stack([norm(p[:, [j, j - 1]] - ball[ids, None]).min(1) for j in (1, 5)])
        sprint(track, model, pair, dist, (cam[ids], uv[ids], good[ids]), fps)
        turn_head(track, model, cam[ids], face[ids], fps)
        untwist(track)
        clear_ground(track, model, pair, ball[ids], fps, dist, mesh)
        if (meta[ids, 3] == 2).any():
            recover(track, meta[ids], model, pair, mesh, ball[ids], cam[ids], raw[ids], fps, bends[ids])
        w[ids] = track


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'baseline', 'out', 'mesh', 'inputs']:
        parser.add_argument(name, type=Path)
    parser.add_argument('keys', nargs='*')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.out.resolve() == args.baseline.resolve():
        parser.error('Keep baseline separate')
    args.out.mkdir(parents=True, exist_ok=True)
    keys = args.keys or list(read(args.local / 'shadow57/index.json'))
    func = partial(
        fit,
        local=args.local,
        baseline=args.baseline,
        out=args.out,
        mesh=args.mesh,
        archive=read(args.inputs),
        process=update,
    )
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for record in pool.map(func, keys):
            print(*record, flush=True)
