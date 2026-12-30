"""Refine image alignment of fixed-length arms against the *input* skeleton.

Evaluation detections do not enter the wrist objective. The camera-depth component
remains weakly constrained and clearance is checked in the local torso frame.
"""

import time

import numpy as np
from native_fit import measure_data
from native_series import ROOT, groups, inputs, norm, run, save_matrices
from scipy.spatial.transform import Rotation


def dot(a, b):
    return np.sum(a * b, axis=-1, keepdims=True)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-9)


def cap(v, limit):
    return v * np.minimum(1, limit / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-9))


def turn_links(v, w):
    a = unit(v)
    b = unit(w)
    axis = np.cross(a, b)
    return Rotation.from_rotvec(unit(axis) * np.arctan2(norm(axis)[:, None], dot(a, b))).as_matrix()


def matrix_vec(m, v):
    return (m @ v[:, :, None])[:, :, 0]


def adjacent(meta, obs):
    candidates = groups(meta)
    a = np.concatenate([ix[:-1] for ix in candidates])
    b = np.concatenate([ix[1:] for ix in candidates])
    ok = (meta[b, 0] == meta[a, 0] + 1) & (norm(obs[b, 7] - obs[a, 7]) < 0.9)
    return a[ok], b[ok]


def refine(w, meta, obs, src, protected, P):
    camera = -np.linalg.solve(P[:, :, :3], P[:, :, 3:])[:, :, 0]
    a, b = adjacent(meta, obs)
    root = obs[:, 7:9].mean(1)
    up = unit(obs[:, 1:3].mean(1) - root)
    front = unit(np.cross(obs[:, 1] - obs[:, 2], up))
    side = np.cross(up, front)
    origin = w[:, 20, :3, 3]

    def image_error(x, goal):
        ray = unit(goal - camera)
        return (goal - x) - ray * dot(goal - x, ray)

    def ease(delta):
        smooth = delta.copy()
        vel = delta[b] - delta[a]
        smooth[a] += 0.22 * vel
        smooth[b] -= 0.22 * vel
        smooth[protected] = 0
        return smooth

    for s, ids in enumerate(([10, 9, 8], [18, 17, 16])):
        lateral = side * (1 - 2 * s)
        start, e0, h0 = [w[:, j, :3, 3].copy() for j in ids]
        u0 = e0 - start
        v0 = h0 - e0
        upper = norm(u0)[:, None]
        fore = norm(v0)[:, None]
        target_e = src[:, 3 + s]
        target_h = src[:, 5 + s]
        # The previous body's wrist may land behind the new torso. Use
        # camera rays and a per-link cylindrical exclusion zone, not its depth.
        e = e0.copy()
        h = h0.copy()
        for _ in range(5):
            eh = image_error(h, target_h)
            ee = image_error(e, target_e)
            e += 0.23 * ee + 0.15 * eh + 0.27 * (e0 - e)
            h += 0.39 * eh + 0.18 * (h0 - h)
            for fraction in (0.0, 0.55, 1.0, 1.30):
                q0 = e0 + fraction * v0
                q = e + fraction * (h - e)
                lat = dot(q0 - origin, lateral)
                depth = dot(q0 - origin, front)
                r = 0.275 if fraction < 1 else 0.27
                radius = np.sqrt((lat / r) ** 2 + (depth / 0.232) ** 2)
                normal = unit(lateral * lat / r**2 + front * depth / 0.232**2)
                margin = np.maximum(radius - 1, 0) * 0.20 + 0.002
                amt = np.maximum(-dot(q - q0, normal) - margin, 0)
                amt *= np.clip((0.09 - dot(q0 - origin, up)) / 0.08, 0, 1)
                e += max(0, 1 - fraction) * amt * normal
                h += min(1, fraction) * amt * normal
            e = start + unit(e - start) * upper
            h = e + unit(h - e) * fore
        # Keep the longer fingers from entering the shorts as the hand descends.
        # Blend toward the clearance pose in the hip corridor on both sides.
        down = dot(origin - h0, up)
        radius = np.hypot(dot(h0 - origin, side), dot(h0 - origin, front))
        low = np.clip((down - 0.345) / 0.095, 0, 1) * np.clip((0.38 - radius) / 0.068, 0, 1)
        gain = 1.0 - low * low * (3.0 - 2.0 * low)
        e = start + unit(e0 + gain * cap(ease(e - e0), 0.044) - start) * upper
        h = e + unit(h0 + gain * cap(ease(h - h0), 0.068) - e) * fore
        # Do not let a nearly straight elbow change bend direction.
        swing = turn_links(u0, e - start)
        rotated = matrix_vec(swing, v0)
        ref = unit(e - start)
        prev = rotated - ref * dot(rotated, ref)
        next_dir = h - e
        curr = next_dir - ref * dot(next_dir, ref)
        diff = dot(curr, unit(prev))
        next_dir += unit(prev) * np.maximum(0, np.minimum(0.022, norm(prev)[:, None]) - diff)
        h = e + unit(next_dir) * fore
        twist = turn_links(v0, h - e)
        w[:, ids[0], :3, :3] = swing @ w[:, ids[0], :3, :3]
        for j in ids[1:]:
            w[:, j, :3, :3] = twist @ w[:, j, :3, :3]
        w[:, ids[1], :3, 3] = e
        w[:, ids[2], :3, 3] = h
    return w


def solve(k):
    t = time.monotonic()
    meta, obs, _, _ = inputs(k)
    P, _, _, protected = measure_data(k, meta, obs)
    z = np.load(ROOT / f'candidate/{k}.npz')
    src = obs.copy()
    src[z['idx']] = z['p'][:, :13][:, :, [0, 2, 1]]
    world = np.load(f'final/{k}.npy')
    w = refine(world, meta, obs, src, protected, P)
    save_matrices('refined', k, w)
    return k, round(time.monotonic() - t, 2)


if __name__ == '__main__':
    run(solve)
