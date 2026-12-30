"""Refine Man Base arms using adjacent images and the deformed hand surface.

Run in a new local experiment directory with the previous three rig inputs.
Distances are metres. Positive world Y points away from the floor.
"""

import json
from pathlib import Path

import numpy as np
from native_arm_contact import UP, articulate, hand_cloud, length, lowest, neighbours, unit
from native_armspan import ARMS
from native_fit import measure_data, project
from native_lean import ramp
from native_rig import Model
from native_series import inputs, save_matrices
from scipy.spatial.transform import Rotation


def clipped(x, limit):
    return x * np.minimum(1, limit / np.maximum(length(x), 1e-10))


def cross_matrix(v):
    """Jacobian of a moving point with respect to world rotation at the joint."""
    return np.cross(np.eye(3)[None], v[:, None]).transpose(0, 2, 1)


def diffuse(values, links, steps):
    """Heat flow along an uninterrupted track. Links include only adjacent frames."""
    a, b = links
    result = values.copy()
    for _ in range(steps):
        change = 0.23 * (result[b] - result[a])
        result[a] += change
        result[b] -= change
    return result


def ease_arm(w, ids, links, delta, lever, gain):
    """Penalize rapid changes of the resulting positions, even at occlusions."""
    a, b = links
    nxt = np.full(len(w), -1)
    nxt[a] = b
    keep = nxt[b] >= 0
    start, mid, end = a[keep], b[keep], nxt[b[keep]]
    j = lever.reshape(len(w), 6, 4)
    jt = j.transpose(0, 2, 1)
    solve = np.linalg.solve(jt @ j + 0.085**2 * np.eye(4), jt)
    base = w[:, :, :3, 3][:, list(ids[1:])].reshape(-1, 6)
    for _ in range(5):
        points = base + (j @ delta[..., None])[..., 0]
        acc = points[start] + points[end] - 2 * points[mid]
        adj = (solve[mid] @ acc[..., None])[..., 0]
        delta[mid] += 0.21 * gain[mid] * clipped(adj, 0.12)
    return delta


def clearance(w, ids):
    """Leave room near the torso and avoid amplifying an existing wrist flip."""
    origin = w[:, 20, :3, 3]
    up = unit(origin - w[:, 23, :3, 3])
    e, h = [w[:, j, :3, 3] for j in ids[1:]]
    gain = np.ones((len(w), 1))
    for f, radius in ((0, 0.22), (0.5, 0.22), (1, 0.24), (1.25, 0.25)):
        d = e + f * (h - e) - origin
        level = np.sum(up * d, axis=1, keepdims=True)
        gap = length(d - up * level)
        gain = np.minimum(gain, np.maximum(ramp(level, 0.05, 0.16), ramp(gap, radius, radius + 0.07)))
    return gain


def align(w, ids, links, camera, targets, valid, protected):
    """Estimate a small shoulder rotation and elbow flexion from nearby observations."""
    s, e, h = ids
    shoulder, elbow, hand = [w[:, j, :3, 3] for j in ids]
    u, v = elbow - shoulder, hand - elbow
    axis = unit(np.cross(u, v))
    x = np.stack((elbow, hand), axis=1)
    uv = project(camera, x)
    depth = x @ camera[:, 2, :3, None] + camera[:, None, 2, 3:]
    jac = (camera[:, None, :2, :3] - uv[..., None] * camera[:, None, 2:3, :3]) / depth[..., None]
    lever = np.zeros((len(w), 2, 3, 4))
    lever[:, 0, :, :3] = cross_matrix(u)
    lever[:, 1, :, :3] = cross_matrix(u + v)
    lever[:, 1, :, 3] = np.cross(axis, v)
    residual = np.where(valid[..., None], targets - uv, 0)
    # Downweight outliers relative to projected player scale.
    scale = np.linalg.norm(jac, axis=(2, 3), keepdims=True) / np.sqrt(2)
    weight = (valid & ~protected[:, None])[..., None, None] / np.hypot(scale, length(residual)[..., None] / 0.12)
    j = ((jac @ lever) * weight).reshape(len(w), 4, 4)
    d = (residual * weight[..., 0]).reshape(len(w), 4, 1)
    jt = j.transpose(0, 2, 1)
    proposal = np.linalg.solve(jt @ j + np.diag([0.21, 0.21, 0.21, 0.14]) ** 2, jt @ d)[:, :, 0]
    delta = diffuse(clipped(proposal, 0.23), links, 10)
    gain = ramp(hand[:, 1:2], 0.30, 0.55) * (~protected[:, None])
    a, b = links
    if len(a):
        speed = Rotation.from_matrix(w[b, h, :3, :3] @ np.linalg.inv(w[a, h, :3, :3])).magnitude()
        stable = 1 - ramp(speed[:, None], 0.8, 1.55)
        gain[a] *= stable
        gain[b] *= stable
    gain *= clearance(w, ids)
    delta = ease_arm(w, ids, links, delta * gain, lever, gain)
    angles = np.zeros((len(w), 3, 3))
    angles[:, 0] = gain * clipped(delta[:, :3], np.deg2rad(4))
    flex = np.arctan2(length(np.cross(u, v)), np.sum(u * v, axis=1, keepdims=True))
    bend = np.clip(delta[:, 3:], -np.deg2rad(6), np.deg2rad(6))
    bend = np.clip(bend, np.minimum(0, 0.09 - flex), np.maximum(0, 2.56 - flex))
    angles[:, 1] = axis * gain * bend
    return articulate(w, ids, angles)


def lift_chain(w, ids, angles):
    """Clavicle elevation about its root, counter-rotated at the shoulder."""
    s = ids[0]
    c = s + 1
    v = w[:, s, :3, 3] - w[:, c, :3, 3]
    rotation = Rotation.from_rotvec(angles).as_matrix()
    w[:, c, :3, :3] = rotation @ w[:, c, :3, :3]
    dx = (rotation @ v[..., None])[..., 0] - v
    w[:, :, :3, 3][:, list(ids)] += dx[:, None]


def lean(w, rotation):
    # Flexion at the lower spine. Upper spine counters the tilt so that
    # the head and arms keep their world orientations.
    base = w[:, 22, :3, 3]
    rot = Rotation.from_rotvec(rotation).as_matrix()
    for j in (22, 21):
        w[:, j, :3, :3] = rot @ w[:, j, :3, :3]
    for j in (21, 20):
        v = w[:, j, :3, 3] - base
        delta = (rot @ v[..., None])[..., 0] - v
        if j == 21:
            w[:, j, :3, 3] += delta
        else:
            w[:, 8:21, :3, 3] += delta[:, None]


def solve_contact(w, ids, links, cloud, previous):
    """Smooth bounded corrections with a final projection back to contact."""
    s, e, h = ids
    start = lowest(w, cloud, h)[:, 1:2]
    goal = np.maximum(0.001, start + (0.001 - start) * (1 - ramp(previous, 0.010, 0.030)))
    if np.allclose(goal, start):
        return w
    a, b = links
    clavicle = w[:, s, :3, 3] - w[:, s + 1, :3, 3]
    axis = unit(np.cross(clavicle, UP))
    u = w[:, e, :3, 3] - w[:, s, :3, 3]
    v = w[:, h, :3, 3] - w[:, e, :3, 3]
    hinge = unit(np.cross(u, v))
    flex = np.arctan2(length(np.cross(u, v)), np.sum(u * v, axis=1, keepdims=True))
    # Move the trunk only when the opposite hand is clear of the court.
    other_hand = ARMS[1][2] if h == ARMS[0][2] else ARMS[0][2]
    free = ramp(w[:, other_hand, 1, 3:4], 0.37, 0.55)
    trunk = w[:, 20, :3, 3] - w[:, 22, :3, 3]
    lean_axis = unit(np.cross(trunk, UP))
    scale = np.tile(np.array([1.25, 0.8, 1.3, 1.6, 1.85])[:, None], (len(w), 1, 1))
    scale[:, 4] *= free
    limit = np.deg2rad([15, 7, 9, 17, 12])[:, None]
    angles = np.zeros((len(w), 5, 3))

    def pose():
        q = articulate(w, ids, angles[:, 1:4])
        lift_chain(q, ids, angles[:, 0])
        lean(q, angles[:, 4])
        return q

    for iteration in range(58):
        q = pose()
        tip = lowest(q, cloud, h)
        gradient = np.empty_like(angles)
        gradient[:, 1:4] = np.cross(tip[:, None] - q[:, :, :3, 3][:, list(ids)], UP)
        gradient[:, 4] = np.cross(q[:, 20, :3, 3] - q[:, 22, :3, 3], UP)
        gradient[:, 0] = np.cross(q[:, s, :3, 3] - q[:, s + 1, :3, 3], UP)
        gradient[:, 2] = hinge * np.sum(hinge * gradient[:, 2], axis=1, keepdims=True)
        residual = goal - tip[:, 1:2]
        weighted = gradient * scale**2
        denom = (weighted * gradient).sum((1, 2), keepdims=True) + 1e-5
        gain = np.where(tip[:, 1:2] < 0.001, 1, 1 - 0.96 * ramp(previous, 0.010, 0.075))
        angles += clipped(weighted * (gain * residual)[:, :, None] / denom, 0.16)
        # Diffuse across neighbouring poses, then satisfy the surface constraint.
        diff = 0.24 * max(0, min(1, (48 - iteration) / 6)) * (angles[b] - angles[a])
        speed = (
            Rotation.from_matrix(q[b, h, :3, :3] @ np.linalg.inv(q[a, h, :3, :3])).as_rotvec()
            if len(a)
            else np.zeros((0, 3))
        )
        weight = np.minimum(1, np.maximum(0, (48 - iteration) / 6))
        near = 1 - ramp(np.maximum(start[a], start[b]), 0.21, 0.62)
        diff[:, 3] = 0.18 * weight * (speed * (0.9 * near) + (angles[b, 3] - angles[a, 3]) * (1 - 0.9 * near))
        angles[a] += diff
        angles[b] -= diff
        angles = clipped(angles, limit)
        bend = np.sum(hinge * angles[:, 2], axis=1, keepdims=True)
        angles[:, 2] = hinge * np.clip(bend, np.minimum(0, 0.05 - flex), np.maximum(0, 2.60 - flex))
        angles[:, 0] = axis * np.sum(axis * angles[:, 0], axis=1, keepdims=True)
        angles[:, 4] = lean_axis * np.sum(lean_axis * angles[:, 4], axis=1, keepdims=True) * free
    return pose()


def hand_surfaces(base, model):
    x, y, _ = base.attrs['POSITION'].T
    for sign, ids in zip((1, -1), ARMS, strict=True):
        idx = np.flatnonzero((sign * x > 0.42) & (y < 0.99))
        yield [hand_cloud(g, idx, ids[2]) for g in (base, model)]


def solve(k, surfaces):
    meta, obs, _, _ = inputs(k)
    P, uv, valid, protected = measure_data(k, meta, obs)
    # Keep one frame in five out of this alignment stage for evaluation.
    valid[meta[:, 0] % 5 == 0] = False
    w = np.load(f'smooth/{k}.npy')
    prior = np.load(f'adjusted/{k}.npy')
    links = neighbours(meta)
    for side, (ids, clouds) in enumerate(zip(ARMS, surfaces, strict=True)):
        cols = [3 + side, 5 + side]
        w = align(w, ids, links, P, uv[:, cols], valid[:, cols], protected)
        h = ids[2]
        use = np.minimum(prior[:, h, 1, 3], w[:, h, 1, 3]) < 0.39
        if np.any(use):
            a, b = links
            for _ in range(5):
                add = use.copy()
                add[a] |= use[b]
                add[b] |= use[a]
                use = add
            previous = lowest(prior[use], clouds[0], h)[:, 1:2]
            w[use] = solve_contact(w[use], ids, neighbours(meta[use]), clouds[1], previous)
    save_matrices('final', k, w)


if __name__ == '__main__':
    surfaces = list(hand_surfaces(Model('balanced.glb'), Model('short.glb')))
    for k in json.loads(Path('../kitlite/list.json').read_text()):
        solve(k, surfaces)
