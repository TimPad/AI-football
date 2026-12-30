"""Paired checks on the baseline sole patches, running frames and held-out heads."""

import argparse
import csv
from pathlib import Path

import numpy as np
from kit_balance import shoe, surface_basis
from kit_balance_eval import compare
from kit_look import direction, image_basis, landmarks
from kit_motion import norm, read, segments
from native_rig import Model


def ground_samples(old, new, ix, speed, fps):
    a, b = ix
    height = np.maximum(old[a, 1], old[b, 1])
    i = np.flatnonzero(height.min(1) <= 0.02)
    patch = height[i].argmin(1)
    result = []
    for surface in (old, new):
        move = surface[b[i], :, patch] - surface[a[i], :, patch]
        result.append(norm(move[:, [0, 2]]) * fps)
    return np.column_stack((*result, speed[i]))


def check_faces(meta, camera, face, pair, model):
    head = pair[0][:, 14, :, 3]
    _, jac = image_basis(camera, head)
    _, _, reliable = direction(camera, face, head)
    displacement = face[:, 0, 0] - face[:, 3:5, 0].mean(1)
    test = (meta[:, 0] % 5 == 0) & (reliable >= 0.6) & (abs(displacement) > 0.035 * norm(jac[:, 0]))
    measures = []
    for w in pair:
        front = (w[:, 14] @ model.inv[model.bones.index(14)])[:, :, 2]
        projected = (jac[:, 0] * front).sum(1)
        measures.append(projected[test] * displacement[test] <= 0)
    return np.column_stack(measures)


def summarize(k, local, baseline, output, mesh, model, archive, fps):
    meta = np.array(read(local / f'shadow57/meta/{k}.json'))
    pair = [
        np.fromfile(folder / f'{k}.bin', '<f4').reshape(len(meta), 26, 3, 4).astype(float)
        for folder in (baseline, output)
    ]
    cam, face = landmarks(local, archive, k, meta)
    mismatch = check_faces(meta, cam, face, pair, model)
    frames = np.concatenate([np.array([g[:-1], g[1:]]) for g in segments(meta, pair[0])], axis=1)
    a, b = frames
    speed = norm(pair[0][b, 23, :, 3] - pair[0][a, 23, :, 3]) * fps
    skins = [w[:, model.bones] @ model.inv for w in pair]
    samples = np.concatenate(
        [ground_samples(*(shoe(skin, sole) for skin in skins), frames, speed, fps) for sole in mesh]
    )
    row = compare(k, fps, local, baseline, output, model, mesh)
    run = samples[:, 2] >= 3
    row.update(head_samples=len(mismatch), running_samples=int(run.sum()))
    for i, side in enumerate(('before', 'after')):
        row[f'{side}_wrong_side'] = int(mismatch[:, i].sum())
        row[f'{side}_sole_p90'] = float(np.percentile(samples[:, i], 90))
        row[f'{side}_run_p90'] = float(np.percentile(samples[run, i], 90)) if run.any() else ''
        row[f'{side}_run_fast'] = int((samples[run, i] > 0.7).sum())
    return row, samples


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'baseline', 'output', 'mesh', 'inputs', 'report']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    model = Model(args.local / 'shadow57/short.glb')
    mesh = surface_basis(args.mesh)
    archive = read(args.inputs)
    index = read(args.local / 'shadow57/index.json')
    results = [
        summarize(k, args.local, args.baseline, args.output, mesh, model, archive, fps)
        for k, (_, fps, _) in index.items()
    ]
    rows = [r[0] for r in results]
    with args.report.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    samples = np.concatenate([r[1] for r in results])
    for part in (samples, samples[samples[:, 2] >= 3]):
        print(len(part), 'P90', np.percentile(part[:, :2], 90, axis=0), 'over 0.7', (part[:, :2] > 0.7).sum(0))
    for k in ['head_samples', 'before_wrong_side', 'after_wrong_side', 'before_over30', 'after_over30']:
        print(k, sum(r[k] for r in rows))
