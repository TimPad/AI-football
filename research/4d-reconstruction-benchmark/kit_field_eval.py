"""Paired direction warnings, landmark residuals, accelerations and two support tests."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from kit_balance import assets, shoe
from kit_glide_eval import events
from kit_look import image_basis, landmarks
from kit_motion import UP, XZ, dot, norm, read, segments, unit
from kit_pose_solver import NODES, projection


def signals(m, w, cam, idx, uv, good, face, kp):
    p = w[:, :, :, 3]
    screen = image_basis(cam, p[:, 23])[1][:, 0] * XZ
    right = unit(screen)
    scale = norm(screen).clip(1.0e-6)
    offset = (face[:, 0, 0] - face[:, 3:5, 0].mean(1)) / scale
    reliable = (
        (abs(offset) > 0.047)
        & (face[:, [0, 3, 4], 2].min(1) > 0.55)
        & (p[:, 23, 1] > 0.76)
        & (p[:, 14, 1] - p[:, 23, 1] > 0.33)
    )
    knees = uv[:, 9:11, 0] - 0.5 * (uv[:, 7:9, 0] + uv[:, 11:13, 0])
    both = (knees * np.sign(offset[idx, None]) > 0.052 * scale[idx, None]) & good[:, 7:13].reshape(-1, 3, 2).all(1)
    agree = np.zeros(len(m), bool)
    agree[idx] = both.all(1)
    check = m[:, 0] % 5 == 0
    nose = kp[:, 0, 0] - kp[:, 3:5, 0].mean(1)
    head = check & (abs(nose) > 0.045 * scale) & (kp[:, [0, 3, 4], 2].min(1) > 0.55)
    return right, np.sign(offset), reliable & agree, nose, head, check


def measure(k, local, base, work, out, archive, model, pair, fps):
    m = np.asarray(read(local / f'shadow57/meta/{k}.json'))
    w, q = [np.fromfile(path / f'{k}.bin', '<f4').reshape(len(m), 26, 3, 4).astype(float) for path in [base, out]]
    with np.load(local / f'restore/candidate/{k}.npz') as det:
        idx = det['idx']
    with np.load(local / f'worldfit/observed/{k}.npz') as det:
        uv = det['uv']
        good = det['valid'] & ~det['rejected'][:, None]
        cam = det['P'][m[:, 0]]
    with np.load(work / 'obs' / f'{k}.npz') as det:
        kp = det['uv']
        if not np.array_equal(det['meta'], m) or det['fit'][:, m[:, 0] % 5 == 0].any():
            raise ValueError(f'{k}: wrong scene or holdout leakage')
    _, face = landmarks(local, archive, k, m)
    right, sign, agree, nose, head, check = signals(m, w, cam, idx, uv, good, face, kp)
    tracks = [g for g in segments(m, w) if len(g) >= 2]
    i, j = np.concatenate([np.stack([g[:-1], g[1:]]) for g in tracks], axis=1)
    a, b, c = np.concatenate([np.stack([g[:-2], g[1:-1], g[2:]]) for g in tracks], axis=1)
    row = dict(
        scene=k, n=len(m), tracks=len(np.unique(m[:, 2])), nc=agree.sum(), nh=(agree & check).sum(), nhd=head.sum()
    )
    values = {}
    for tag, pose in [('b', w), ('a', q)]:
        p = pose[:, :, :, 3]
        hip = unit(np.cross(p[:, 3] - p[:, 7], UP))
        chest = unit(np.cross(p[:, 10] - p[:, 18], UP))
        direction = unit((pose[:, 14] @ model.inv[model.bones.index(14)])[:, :, 2] * XZ)
        flag = agree & (sign * dot(hip, right) < -0.25) & (sign * dot(chest, right) < -0.25)
        wrong = head & (dot(direction, right) * nose <= 0)
        error = norm(projection(p[idx][:, NODES], cam[idx])[0] - uv[:, 1:13, :2])[good[:, 1:13] & check[idx, None]]
        accel = norm(p[a] - 2 * p[b] + p[c]) * fps**2
        rot = pose[:, :24, :, :3] / np.linalg.norm(pose[:, :24, :, :3], axis=2, keepdims=True)
        spin = ((rot[i] * rot[j]).sum((2, 3)) - 1) * 0.5 < np.cos(np.deg2rad(30))
        row.update(
            {
                tag + 'c': flag.sum(),
                tag + 'c5': (check & flag).sum(),
                tag + 'head': wrong.sum(),
                tag + 'spin': spin.sum(),
            }
        )
        for measure, arr in [('px', error), ('k', accel[:, [2, 6]]), ('wr', accel[:, [8, 16]])]:
            values[tag + measure] = arr.ravel()
            row[tag + measure] = np.percentile(arr, 50 if measure == 'px' else 95)
    pairs = Counter()
    for sole in pair:
        old, new = [shoe(x[:, model.bones] @ model.inv, sole) for x in (w, q)]
        for g in tracks:
            run = norm(np.diff(w[g, 23, :, 3], axis=0)) * fps
            pairs.update(events(old[g], new[g], run, fps))
    row.update(pairs)
    return row, values


def evaluate(local, base, mesh, inputs, work, out, report):
    model, pair, _ = assets(local, mesh)
    archive = read(inputs)
    index = read(local / 'shadow57/index.json')
    rows, values = zip(
        *(measure(k, local, base, work, out, archive, model, pair, fps) for k, (_, fps, _) in index.items()),
        strict=True,
    )
    with report.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for k in (
        'nc',
        'bc',
        'ac',
        'nh',
        'bc5',
        'ac5',
        'nhd',
        'bhead',
        'ahead',
        'before_slide',
        'after_slide',
        'same_vertex_over',
    ):
        print(k, sum(r[k] for r in rows))
    for k in values[0]:
        all_values = np.concatenate([v[k] for v in values])
        print(k, len(all_values), np.percentile(all_values, 50 if k.endswith('px') else 95))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('local', 'base', 'mesh', 'inputs', 'work', 'out', 'report'):
        parser.add_argument(name, type=Path)
    evaluate(**vars(parser.parse_args()))
