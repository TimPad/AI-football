"""Paired sliding and torso rotation measurements using original tracks and vertices."""

import argparse
import csv
from pathlib import Path

import numpy as np
from kit_balance import shoe, surface_basis
from kit_motion import read, segments
from kit_save_eval import running
from kit_surge import heading, sweeps
from native_rig import Model


def turns(p, fps):
    yaw = heading(p)
    rate = np.abs(np.diff(yaw)) * fps
    hip = np.abs(np.diff(heading(p, 3, 7))) * fps
    return np.array([np.sum(rate > 2 * np.pi), np.sum(hip > 2 * np.pi), len(sweeps(yaw, fps)) if len(yaw) >= 5 else 0])


def summarize(rows, angles):
    n = len(rows)
    out = {'running_pairs': n}
    both = rows[:, 3:].all(axis=1)
    old = rows[:, 0] > 0.7
    new = rows[:, 1] > 0.7
    out.update(resolved=int(np.sum(old & ~new)), new=int(np.sum(~old & new)))
    for i, side in enumerate(('before', 'after')):
        stats = dict(zip(('shoulder_fast', 'hip_fast', 'sweeps'), angles[i], strict=True))
        stats['near_floor'] = int(rows[:, 3 + i].sum())
        for part, mask in [
            ('run', np.ones(n, bool)),
            ('persistent', rows[:, 2] > 0),
            ('shared', (rows[:, 2] > 0) & both),
        ]:
            speed = rows[mask, i]
            stats[part + '_count'] = len(speed)
            stats[part + '_over'] = int(np.sum(speed > 0.7))
            stats[part + '_mean'] = np.mean(speed) if len(speed) else ''
            stats[part + '_p90'] = np.percentile(speed, 90) if len(speed) else ''
        out.update({side + '_' + name: value for name, value in stats.items()})
    return out


def evaluate(local, baseline, candidate, mesh, report):
    model = Model(local / 'shadow57/short.glb')
    pair = surface_basis(mesh)
    all_steps = []
    angles = np.zeros((2, 3), int)
    records = []
    for key, (_, fps, _) in read(local / 'shadow57/index.json').items():
        meta = np.asarray(read(local / f'shadow57/meta/{key}.json'))
        w, q = [
            np.fromfile(source / f'{key}.bin', '<f4').reshape(len(meta), 26, 3, 4).astype(float)
            for source in (baseline, candidate)
        ]
        groups = [g for g in segments(meta, w) if len(g) >= 2]
        if not groups:
            raise ValueError(f'No continuous tracks in {key}')
        yaw = np.stack([sum(turns(x[g, :, :, 3], fps) for g in groups) for x in (w, q)])
        steps = []
        for basis in pair:
            x, y = [shoe(t[:, model.bones] @ model.inv, basis) for t in (w, q)]
            steps.extend(running((w, q, w), (x, y, x), g, fps) for g in groups)
        block = np.concatenate(steps)
        angles += yaw
        all_steps.append(block)
        records.append(dict(scene=key, **summarize(block, yaw)))
    with report.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(summarize(np.concatenate(all_steps), angles))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'baseline', 'candidate', 'mesh', 'report']:
        parser.add_argument(name, type=Path)
    evaluate(**vars(parser.parse_args()))
