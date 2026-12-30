"""Paired sliding samples on the unmodified timeline, with and without keeper falls."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from kit_balance import assets, shoe
from kit_brace_eval import drift
from kit_dive import falls
from kit_motion import norm, read, segments


def intervals(meta, previous, fps):
    p = previous[:, :, :, 3]
    fast = norm(np.diff(p[:, 23], axis=0)) * fps >= 3.0
    diving = falls(meta, previous, fps) > 0
    run = fast & ~(diving[:-1] | diving[1:])
    upright = (p[:, 23, 1] > 0.59) & (p[:, 14, 1] - p[:, 23, 1] > 0.23) & (p[:, [8, 16], 1].min(1) > 0.215)
    return dict(run=run, stand=run & upright[:-1] & upright[1:], all=fast)


def evaluate(local, base, mesh, out, report):
    model, pair, _ = assets(local, mesh)
    rows = []
    totals = Counter()
    for k, (_, fps, _) in read(local / 'shadow57/index.json').items():
        meta = np.asarray(read(local / f'shadow57/meta/{k}.json'))
        w, q = [
            np.fromfile(path / f'{k}.bin', '<f4').reshape(len(meta), 26, 3, 4).astype(float) for path in (base, out)
        ]
        if not np.isfinite(w).all() or not np.isfinite(q).all():
            raise ValueError(k)
        stats = Counter()
        for g in segments(meta, w):
            if len(g) < 2:
                continue
            masks = intervals(meta[g], w[g], fps)
            for ps in pair:
                previous, current = [shoe(src[g][:, model.bones] @ model.inv, ps) for src in (w, q)]
                for group, mask in masks.items():
                    result = drift(previous, current, mask, fps)
                    stats.update({group + '_' + field: value for field, value in result.items()})
        rows.append(dict(scene=k, **stats))
        totals.update(stats)
    with report.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for group in ('run', 'stand', 'all'):
        print(
            group,
            {
                field: int(totals[group + '_' + field])
                for field in ('old', 'new', 'paired', 'fixed_low', 'released', 'added', 'quiet_lost')
            },
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('local', 'base', 'mesh', 'out', 'report'):
        parser.add_argument(name, type=Path)
    evaluate(**vars(parser.parse_args()))
