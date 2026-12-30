"""Paired measures of visible sole velocity, joint projection and knee acceleration."""

import argparse
import csv
from pathlib import Path

import numpy as np
from kit_balance import shoe, surface_basis
from kit_motion import norm, read, segments
from kit_pose_solver import NODES, projection
from native_rig import Model


def sole_speed(before, after, ids, fps, *, original_only=False):
    """Match one vertex on the same foot across both versions and both frames."""
    i, j = ids
    surfaces = (before,) if original_only else (before, after)
    high = np.maximum.reduce([s[k, 1] for s in surfaces for k in (i, j)])
    use = np.flatnonzero(high.min(1) <= 0.02)
    v = high.argmin(1)[use]
    return np.array([fps * norm((s[j[use], :, v] - s[i[use], :, v])[:, [0, 2]]) for s in (before, after)])


def compare(key, fps, local, baseline, output, asset, soles):
    meta = np.array(read(local / f'shadow57/meta/{key}.json'))
    pair = [np.fromfile(folder / f'{key}.bin', '<f4').reshape(len(meta), 26, 3, 4) for folder in (baseline, output)]
    groups = list(segments(meta, pair[0]))
    ids = np.concatenate([np.array([g[:-1], g[1:]]) for g in groups], axis=1)
    ids3 = np.concatenate([np.array([g[:-2], g[1:-1], g[2:]]) for g in groups], axis=1)
    with np.load(local / f'restore/candidate/{key}.npz') as det:
        idx = det['idx']
    with np.load(local / f'worldfit/observed/{key}.npz') as det:
        if not np.array_equal(det['ids'][:, :2], meta[idx, :2]):
            raise ValueError('Observation order mismatch')
        frame = meta[idx, 0]
        cam = det['P'][frame]
        uv = det['uv'][:, 1:13, :2]
        mask = det['valid'][:, 1:13] & ~det['rejected'][:, None] & (frame % 5 == 0)[:, None]
    skin = [w[:, asset.bones] @ asset.inv for w in pair]
    surfaces = [tuple(shoe(m, sole) for m in skin) for sole in soles]
    v = np.concatenate([sole_speed(*feet, ids, fps) for feet in surfaces], axis=1)
    fixed = np.concatenate([sole_speed(*feet, ids, fps, original_only=True) for feet in surfaces], axis=1)
    if not mask.any() or not v.shape[1] or not ids3.shape[1]:
        raise ValueError(f'No paired measurements for {key}')
    row = dict(scene=key, frames=np.unique(frame[mask.any(1)]).size, joints=mask.sum(), contacts=v.shape[1])
    row['original_contacts'] = fixed.shape[1]
    i, j, k = ids3
    for side, w, speed, initial in zip(('before', 'after'), pair, v, fixed, strict=True):
        xyz = w[:, :, :, 3].astype(float)
        xy, _ = projection(xyz[idx][:, NODES], cam)
        knee = xyz[:, [2, 6]]
        acceleration = norm(knee[k] + knee[i] - 2 * knee[j]) * fps**2
        row[f'{side}_px'] = np.median(norm(xy - uv)[mask])
        row[f'{side}_knee_p95'] = np.percentile(acceleration, 95)
        row[f'{side}_sole_m_s'] = np.median(speed)
        row[f'{side}_original_sole_m_s'] = np.median(initial)
        row[f'{side}_fast'] = int(np.sum(initial > 0.70))
        orientation = w[:, :24, :, :3].astype(float)
        orientation /= np.linalg.norm(orientation, axis=2, keepdims=True)
        a, b = ids
        trace = (orientation[a] * orientation[b]).sum((2, 3))
        row[f'{side}_over30'] = int(np.sum((trace - 1) * 0.5 < np.cos(np.deg2rad(30))))
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'baseline_poses', 'new_poses', 'mesh', 'report']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    model = Model(args.local / 'shadow57/short.glb')
    soles = surface_basis(args.mesh)
    index = read(args.local / 'shadow57/index.json')
    rows = [
        compare(k, fps, args.local, args.baseline_poses, args.new_poses, model, soles)
        for k, (_, fps, _) in index.items()
    ]
    with args.report.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for metric in ['px', 'knee_p95', 'sole_m_s']:
        a, b = np.array([[r[f'before_{metric}'], r[f'after_{metric}']] for r in rows]).T
        print(metric, a.mean(), b.mean(), 'improved', sum(b < a), 'of', len(rows))
