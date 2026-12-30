"""Paired replay evaluation on a fixed reference and on low keeper tracks."""

import argparse
import csv
from pathlib import Path

import numpy as np
from kit_axis_eval import check_faces
from kit_balance import shoe, surface_basis
from kit_dive import falls
from kit_look import landmarks
from kit_motion import norm, read, segments
from kit_pose_solver import NODES, projection
from native_rig import Model


def running(poses, soles, ids, fps):
    """Select the same patch for all versions using the reference alone.

    Require the same vertex near the floor across four frames for the
    persistent subset. Report whether it is still low in both versions.
    """
    ref = poses[2]
    x, y, z = soles
    i, j = ids[:-1], ids[1:]
    run = norm(ref[i, 23, :, 3] - ref[j, 23, :, 3]) * fps >= 3
    high = np.maximum(z[i, 1], z[j, 1])
    patch = high.argmin(axis=1)
    choose = run & (high.min(1) <= 0.02)
    stable = np.zeros(len(i), bool)
    stable[1:-1] = (z[i[:-2], 1, patch[1:-1]] <= 0.02) & (z[j[2:], 1, patch[1:-1]] <= 0.02)
    measures = [norm((s[i, :, patch] - s[j, :, patch])[:, [0, 2]]) * fps for s in (x, y)]
    retained = [np.maximum(s[i, 1, patch], s[j, 1, patch]) <= 0.02 for s in (x, y)]
    return np.column_stack((*measures, stable, *retained))[choose]


def keeper_errors(k, meta, idx, poses, fps, cam, valid, uv):
    old = poses[0]
    strength = falls(meta[idx], old[idx], fps)
    a = idx[strength > 0.5]
    if not len(a):
        return
    sample = (meta[a, 0] % 5 == 0)[:, None] & valid[a]
    low = float(old[a, 23, 1, 3].min())
    row = [k, int(meta[idx[0], 2]), int(meta[a[0], 0]), int(meta[a[-1], 0]), int(sample.sum()), low]
    both = []
    for w in poses[:2]:
        xy, _ = projection(w[a][:, :, :, 3][:, NODES], cam[a])
        err = norm(xy - uv[a])[sample]
        both.append(err)
        row.extend(
            [round(float(f(err)), 3) for f in (np.median, np.mean, lambda v: np.percentile(v, 90))]
            if len(err)
            else [''] * 3
        )
    return row, np.column_stack(both), low < 0.47


def evaluate(local, baseline, output, reference, mesh, inputs, report):
    model = Model(local / 'shadow57/short.glb')
    archive = read(inputs)
    pair = surface_basis(mesh)
    rows, steps, dives, heads = [], [], [], []
    for key, (_, fps, _) in read(local / 'shadow57/index.json').items():
        meta = np.array(read(local / f'shadow57/meta/{key}.json'))
        poses = [
            np.fromfile(folder / f'{key}.bin', '<f4').reshape(len(meta), 26, 3, 4).astype(float)
            for folder in (baseline, output, reference)
        ]
        cam, face = landmarks(local, archive, key, meta)
        heads.append(check_faces(meta, cam, face, [poses[2], *poses[:2]], model)[:, 1:])
        skins = [w[:, model.bones] @ model.inv for w in poses]
        groups = list(segments(meta, poses[2]))
        for basis in pair:
            xyz = [shoe(s, basis) for s in skins]
            for ids in groups:
                if len(ids) > 1:
                    steps.append(running(poses, xyz, ids, fps))
        uv = np.zeros((len(meta), 12, 2))
        good = np.zeros((len(meta), 12), bool)
        with np.load(local / f'restore/candidate/{key}.npz') as det:
            index = det['idx']
        with np.load(local / f'worldfit/observed/{key}.npz') as obs:
            uv[index] = obs['uv'][:, 1:13, :2]
            good[index] = obs['valid'][:, 1:13] & ~obs['rejected'][:, None]
        for ids in segments(meta, poses[0]):
            result = keeper_errors(key, meta, ids, poses, fps, cam, good, uv)
            if result is None:
                continue
            row, errors, deep = result
            rows.append(row)
            if deep and len(errors):
                dives.append(errors)
    with report.open('x', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(
            ['k', 'track', 'start', 'end', 'valid', 'min_root_y', 'px', 'mean', 'p90', 'px2', 'mean2', 'p902']
        )
        writer.writerows(rows)
    face = np.concatenate(heads)
    print('head', len(face), face.sum(0))
    if steps:
        all_steps = np.concatenate(steps)
        persistent = all_steps[all_steps[:, 2] > 0]
        shared = persistent[persistent[:, 3:].all(axis=1)]
        retained = all_steps[all_steps[:, 3:].all(axis=1)]
        for key, x in [('running', all_steps), ('persistent', persistent), ('shared', shared), ('retained', retained)]:
            if len(x):
                before, after = x[:, :2].T > 0.7
                print(
                    key,
                    len(x),
                    'p50, p90',
                    np.percentile(x[:, :2], [50, 90], axis=0),
                    'over 0.7',
                    (x[:, :2] > 0.7).sum(0),
                    'still low',
                    x[:, 3:].sum(0),
                    'resolved',
                    int(np.count_nonzero(before & ~after)),
                    'new',
                    int(np.count_nonzero(~before & after)),
                )
    if dives:
        errors = np.concatenate(dives)
        print('keeper segments', len(dives), 'joints', len(errors), 'p50, p90', np.percentile(errors, [50, 90], axis=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'baseline', 'output', 'reference', 'mesh', 'inputs', 'report']:
        parser.add_argument(name, type=Path)
    evaluate(**vars(parser.parse_args()))
