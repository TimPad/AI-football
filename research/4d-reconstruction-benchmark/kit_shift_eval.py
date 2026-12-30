"""Paired knee derivatives and refitted balance on shared, loaded support frames."""

import argparse
import csv
from pathlib import Path

import numpy as np
from kit_balance import assets
from kit_brace import centre, contacts, transfer
from kit_motion import dot, norm, read, segments, unit


def derivatives(p, fps):
    knee = p[:, [2, 6]]
    angle = np.rad2deg(np.arccos(np.clip(dot(unit(knee - p[:, [3, 7]]), unit(p[:, [1, 5]] - knee)), -1, 1)))
    accel = abs(np.diff(angle, 2, axis=0)) * fps**2
    jerk = norm(np.diff(knee, 3, axis=0)) * fps**3
    return accel, jerk


def compare(w, q, model, pair, fps):
    angles = []
    jerks = []
    support = []
    for src in (w, q):
        p = src[:, :, :, 3]
        _, height, step, point = contacts(src, model, pair)
        _, err, pressure, turn = transfer(p, step, height, point, fps)
        support.append((err, turn, pressure, centre(p)))
        a, j = derivatives(p, fps)
        angles.append(a)
        jerks.append(j)
    a, turn, pressure, old = support[0]
    b, _, new_pressure, new = support[1]
    # Keep the original turn clock, but evaluate pressure, support point,
    # heading and acceleration independently in each reconstruction.
    active = (turn[:-1] >= 0.50) & (pressure > 0.24) & (new_pressure > 0.24)
    balance = np.column_stack([abs(a[active]), abs(b[active]), norm((old - new)[:-1][active])]) * 100
    return balance, np.stack(angles, axis=-1).reshape(-1, 2), np.stack(jerks, axis=-1).reshape(-1, 2)


def evaluate(local, base, mesh, out, report):
    model, pair, _ = assets(local, mesh)
    rows = []
    for k, (_, fps, _) in read(local / 'shadow57/index.json').items():
        m = np.asarray(read(local / f'shadow57/meta/{k}.json'))
        w, q = [np.fromfile(path / f'{k}.bin', '<f4').reshape(len(m), 26, 3, 4).astype(float) for path in (base, out)]
        entries = [compare(w[g], q[g], model, pair, fps) for g in segments(m, w) if len(g) >= 5]
        if not entries:
            raise ValueError(f'No continuous tracks in {k}')
        rows.append((k, *(np.concatenate(x) for x in zip(*entries, strict=True))))
    with report.open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(
            ['scene', 'n_common', 'recalc0', 'recalc1', 'com', 'knee_angle0', 'knee_angle1', 'knee_jerk0', 'knee_jerk1']
        )
        for k, e, h, d in rows:
            writer.writerow(
                [
                    k,
                    len(e),
                    *(np.mean(e, axis=0) if len(e) else [None] * 3),
                    *np.percentile(h, 95, axis=0),
                    *np.percentile(d, 95, axis=0),
                ]
            )
    for i, name in enumerate(('balance_cm', 'angular_accel_deg_s2', 'jerk_m_s3'), 1):
        values = np.concatenate([row[i] for row in rows])
        if len(values):
            print(name, len(values), np.mean(values, axis=0) if i == 1 else np.percentile(values, 95, axis=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('local', 'base', 'mesh', 'out', 'report'):
        parser.add_argument(name, type=Path)
    evaluate(**vars(parser.parse_args()))
