"""One constant Man Base skeleton per linked actor within a replay.

The registration uses no player names, shirt numbers or external matches. Input and
evaluation share the base tracker, so the temporal split tests only this fitting pass.
"""

import copy
import json
import time
from pathlib import Path

import numpy as np
from native_rig import LEFT, UP, unit
from native_series import ROOT, assets, groups, inputs, norm, run, save_matrices, solve_track

# Shoulder and pelvic width, trunk, humerus, radius/ulna, femur, tibia.
PRIOR = np.array([0.395, 0.223, 0.507, 0.299, 0.270, 0.441, 0.443])
BOUNDS = np.array([0.07, 0.08, 0.048, 0.067, 0.067, 0.052, 0.054])
SEGMENTS = (
    ((1, 2),),
    ((7, 8),),
    ((1, 7), (2, 8)),
    ((1, 3), (2, 4)),
    ((3, 5), (4, 6)),
    ((7, 9), (8, 10)),
    ((9, 11), (10, 12)),
)


def project(P, x):
    v = x @ P[:, :, :3].transpose(0, 2, 1) + P[:, None, :, 3]
    return v[:, :, :2] / v[:, :, 2:]


def split(frames):
    # Withhold entire 10-frame blocks, including several strides in the close-up.
    return (frames // 10) % 5 == 2


def location(values, prior, strength):
    x = values[np.isfinite(values)]
    if not len(x):
        return prior, 0
    m = np.median(x)
    keep = x[abs(x - m) < max(0.012, 3.5 * np.median(abs(x - m)))]
    if len(keep) < 4:
        return prior, len(keep)
    return (len(keep) * np.median(keep) + strength * prior) / (len(keep) + strength), len(keep)


def fit_lengths(obs, pixel, uv, good, train):
    dimensions = []
    counts = []
    for j, pairs in enumerate(SEGMENTS):
        measurements = []
        for a, b in pairs:
            length = norm(obs[:, a] - obs[:, b])
            ab = pixel[:, a] - pixel[:, b]
            image = uv[:, a] - uv[:, b]
            size = norm(ab)
            ratio = np.sum(image * ab, axis=1) / np.maximum(size**2, 1e-8)
            # Turn projected scale into a weak measurement along the existing
            # 3D direction. Discard foreshortening, swaps and extreme residuals.
            usable = (
                train
                & good[:, a]
                & good[:, b]
                & (size > 12)
                & (size > 0.53 * norm(pixel[:, 1] - pixel[:, 7]) * PRIOR[j] / PRIOR[2])
                & (ratio > 0.67)
                & (ratio < 1.33)
                & (abs(length / PRIOR[j] - 1) < 0.23)
            )
            measurements.append(length[usable] * (1 + 0.42 * (ratio[usable] - 1)))
        data = np.concatenate(measurements)
        prior = PRIOR[j]
        if j == 2:
            # The trunk is the midline, slightly shorter than the outer edges.
            data = data * 0.988
        value, c = location(data, prior, 16)
        dimensions.append(np.clip(value, prior * (1 - BOUNDS[j]), prior * (1 + BOUNDS[j])))
        counts.append(c)
    return np.array(dimensions), counts


def customize(ref, dims):
    """Fit pivots and lengths once in bind space. No changes to skin weights or IBMs."""
    solver = copy.copy(ref)
    g = copy.copy(ref.g)
    solver.g = g
    solver.prev = {}
    g.local = g.local.copy()
    g.world = g.world.copy()
    p = ref.p.copy()
    scale = ref.scale
    shoulders, hips, height, arm, fore, thigh, shin = dims / scale
    # The native ankle pivot is higher above the floor than the capture landmark.
    thigh -= 0.006 / scale
    shin -= 0.023 / scale
    hip0 = p[[3, 7]].mean(0)
    chest0 = p[[10, 18]].mean(0)
    chest = hip0 + height * UP
    spine_shift = (chest - chest0) * UP
    for j, w in [(22, 0.31), (21, 0.65), (20, 1.0)]:
        p[j] += spine_shift * w
    for j in [11, 19]:
        p[j] += spine_shift
    # Spread the head-centre residual through the neck while retaining its rest axes.
    p[15] += spine_shift - 0.012 * UP
    p[12:15] += spine_shift - 0.033 * UP
    for s, (a, b, c, t, u, e, h) in enumerate([(3, 2, 1, 0, 10, 9, 8), (7, 6, 5, 4, 18, 17, 16)]):
        sign = 1 - 2 * s
        p[a] = hip0 + sign * LEFT * hips / 2
        p[b] = p[a] + unit(ref.p[b] - ref.p[a]) * thigh
        p[c] = p[b] + unit(ref.p[c] - ref.p[b]) * shin
        p[t] = p[c] + ref.p[t] - ref.p[c]
        p[u] = chest + sign * LEFT * shoulders / 2
        p[e] = p[u] + unit(ref.p[e] - ref.p[u]) * arm
        p[h] = p[e] + unit(ref.p[h] - ref.p[e]) * fore
    for j in g.bones:
        par = g.parent[j]
        g.local[j, :3, 3] = np.linalg.solve(g.world[par, :3, :3], p[j] - p[par])
        g.world[j, :3, 3] = p[j]
    solver.p = g.world[:, :3, 3]
    solver.feet = [ref.feet[s] + (p[b] - ref.p[b]) for s, b in enumerate((1, 5))]
    solver.root_bias = 0.0
    # This constant per-link transform distributes a change in length over
    # the whole segment instead of stretching a strip of vertices at the elbow.
    rest_map = np.broadcast_to(np.eye(3), (26, 3, 3)).copy()
    for a, b in [
        (3, 2),
        (2, 1),
        (7, 6),
        (6, 5),
        (10, 9),
        (9, 8),
        (18, 17),
        (17, 16),
        (22, 21),
        (21, 20),
        (11, 10),
        (19, 18),
    ]:
        initial = ref.g.local[b, :3, 3]
        delta = g.local[b, :3, 3] - initial
        rest_map[a] += np.outer(delta, initial) / (initial @ initial)
    if np.min(np.linalg.det(rest_map)) < 0.5:
        raise ValueError('Degenerate rest segment')
    return solver, rest_map


def measure_data(k, meta, obs):
    z = np.load(ROOT / f'candidate/{k}.npz')
    d = np.load(f'../worldfit/observed/{k}.npz')
    ix = z['idx']
    ids = d['ids']
    if not np.array_equal(ids[:, :2], meta[ix, :2]):
        raise ValueError('Unmatched pose')
    valid = np.zeros((len(meta), 13), bool)
    valid[ix] = d['valid'][:, :13] & ~d['rejected'][:, None]
    protected = np.ones(len(meta), bool)
    protected[ix] = z['protected']
    uv = np.zeros((len(meta), 13, 2))
    uv[ix] = d['uv'][:, :13, :2]
    P = d['P'][meta[:, 0]]
    return P, uv, valid, protected


def after(k):
    t = time.monotonic()
    _, _, _, _, ref = assets()
    meta, obs, old, sole = inputs(k)
    P, uv, valid, protected = measure_data(k, meta, obs)
    pixel = project(P, obs)
    train = ~(split(meta[:, 0]) | protected)
    groups_info = []
    w = np.empty((len(meta), 26, 4, 4))
    for ix in groups(meta):
        dims, counts = fit_lengths(obs[ix], pixel[ix], uv[ix], valid[ix], train[ix])
        solver, rest_map = customize(ref, dims)
        track = solve_track(solver, ix, meta, obs, old, sole)
        # Affine factors are fixed at calibration. Pose rotations and original
        # inverse binds are otherwise identical to the native skinning path.
        track[:, :, :3, :3] = track[:, :, :3, :3] @ rest_map
        w[ix] = track
        groups_info.append(
            dict(
                actor=int(meta[ix[0], 2]),
                team=int(meta[ix[0], 3]),
                rows=len(ix),
                measurements=counts,
                metres=dims.tolist(),
                local=solver.g.local[:24, :3, 3].tolist(),
            )
        )
    Path(f'profiles/{k}.json').write_text(json.dumps(groups_info, separators=(',', ':'), allow_nan=False))
    save_matrices('after', k, w)
    return k, len(meta), round(time.monotonic() - t, 2)


if __name__ == '__main__':
    run(after)
