"""Keep a shortened arm close to the floor when its previous pose provided support."""

import json
from pathlib import Path

import numpy as np
from native_armspan import ARMS
from native_lean import ramp
from native_rig import Model
from native_series import groups, save_matrices
from scipy.spatial.transform import Rotation

UP = np.array([0.0, 1.0, 0.0])
LIMIT = np.deg2rad([5.0, 6.0, 38.0])[None, :, None]


def length(x):
    return np.linalg.norm(x, axis=-1, keepdims=True)


def unit(x):
    return x / np.maximum(length(x), 1.0e-10)


def hand_cloud(model, ids, hand):
    p = np.column_stack([model.attrs['POSITION'][ids], np.ones(len(ids))])
    entries = []
    for j in (hand, hand + 1):
        bone = model.bones.index(j)
        weight = (model.w[ids] * (model.j[ids] == bone)).sum(1)
        entries.append((p @ model.inv[bone].T) * weight[:, None])
    v = np.hstack(entries)
    return v.T.copy(), 1 - v[:, 3::4].sum(1)


def lowest(w, cloud, hand):
    points, correction = cloud
    mats = w[:, [hand, hand + 1]][:, :, :3, :].transpose(0, 2, 1, 3).reshape(len(w), 3, 8)
    heights = mats[:, 1] @ points + w[:, 24, 1, 3, None] * correction
    idx = heights.argmin(1)
    tip = np.einsum('ijk,ki->ij', mats, points[:, idx]) + w[:, 24, :3, 3] * correction[idx, None]
    return tip


def articulate(world, ids, angles):
    out = world.copy()
    for i, j in enumerate(ids):
        mat = Rotation.from_rotvec(angles[:, i]).as_matrix()
        anchor = out[:, j, :3, 3:].copy()
        chain = out[:, list(ids[i:])].copy()
        chain[:, :, :3, 3:] -= anchor[:, None]
        chain[:, :, :3, :] = mat[:, None] @ chain[:, :, :3, :]
        chain[:, :, :3, 3:] += anchor[:, None]
        out[:, list(ids[i:])] = chain
    return out


def neighbours(meta):
    pairs = []
    for seq in groups(meta):
        ok = np.diff(meta[seq, 0]) == 1
        pairs.append(np.column_stack([seq[:-1][ok], seq[1:][ok]]))
    return np.vstack(pairs).T


def restore(before, world, meta, ids, clouds):
    s, e, h = ids
    tip0 = lowest(before, clouds[0], h)
    start = lowest(world, clouds[1], h)[:, 1:2]
    prev = tip0[:, 1:2]
    # Prior contact fades smoothly into flight. Do not copy a penetration.
    goal = np.maximum(0.002, start + (0.002 - start) * (1 - ramp(prev, 0.008, 0.042)))
    shift = np.zeros((len(world), 3, 3))
    a, b = neighbours(meta)
    lever = np.array([0.78, 0.74, 2.1])[:, None]
    hinge = unit(np.cross(world[:, e, :3, 3] - world[:, s, :3, 3], world[:, h, :3, 3] - world[:, e, :3, 3]))
    for it in range(16):
        cur = articulate(world, ids, shift)
        tip = lowest(cur, clouds[1], h)
        gradient = np.cross(tip[:, None] - cur[:, :, :3, 3][:, list(ids)], UP)
        gradient[:, 1] = hinge * np.sum(hinge * gradient[:, 1], axis=1, keepdims=True)
        residual = goal - tip[:, 1:2]
        weighted = gradient * lever**2
        denom = (weighted * gradient).sum((1, 2), keepdims=True) + 0.002
        # Relax the correction over adjacent frames while the hand is airborne.
        weight = np.where(residual < 0, 1.0, 1 - 0.96 * ramp(prev, 0.01, 0.054))
        step = 0.79 * weight[:, :, None] * weighted * (residual[:, :, None] / denom)
        shift += step * np.minimum(1, 0.125 / np.maximum(length(step), 1.0e-10))
        vel = shift[b] - shift[a]
        shift[a] += 0.24 * vel
        shift[b] -= 0.24 * vel
        shift *= np.minimum(1, LIMIT / np.maximum(length(shift), 1.0e-10))
    for repeat in range(12):
        vel = shift[b] - shift[a]
        step = 0.23 * vel
        # Damp abrupt releases with more weight on moving wrists.
        gain = ramp(length(vel), 0.036, 0.19)
        step *= gain
        shift[a] += step
        shift[b] -= step
    return articulate(world, ids, shift), shift


def main():
    base = Model('balanced.glb')
    short = Model('short.glb')
    x, y, _ = base.attrs['POSITION'].T
    clouds = []
    for sign, ids in zip((1, -1), ARMS, strict=True):
        j = np.flatnonzero((sign * x > 0.42) & (y < 0.99))
        clouds.append([hand_cloud(m, j, ids[2]) for m in (base, short)])
    changes = []
    for k in json.loads(Path('../kitlite/list.json').read_text()):
        meta = np.array(json.loads(Path(f'meta/{k}.json').read_text()))
        prev = np.load(f'adjusted/{k}.npy')
        w = np.load(f'shorter/{k}.npy')
        count = 0
        for ids, cloud in zip(ARMS, clouds, strict=True):
            use = np.minimum(prev[:, ids[2], 1, 3], w[:, ids[2], 1, 3]) < 0.39
            if not np.any(use):
                continue
            w[use], shift = restore(prev[use], w[use], meta[use], ids, cloud)
            count += int((length(shift).max(axis=1) > 1.0e-5).sum())
        save_matrices('smooth', k, w)
        if count:
            print(k, count, flush=True)
            changes.append(k)
    Path('report/support.json').write_text(json.dumps(changes))


if __name__ == '__main__':
    main()
