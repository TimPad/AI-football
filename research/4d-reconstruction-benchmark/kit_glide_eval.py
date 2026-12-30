"""Paired horizontal drift and support changes on the rendered Man Base mesh."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from kit_balance import shoe, surface_basis
from kit_motion import norm, read, segments
from kit_stride import patch_data
from native_rig import Model


def events(old, new, run, fps):
    """Count low slides under fixed timing, distinguishing toe-off from braking."""
    keep = run >= 3
    vertex, high, step = patch_data(old)
    _, new_high, new_step = patch_data(new)
    i = np.arange(len(vertex))
    paired = norm((new[i + 1, :, vertex] - new[i, :, vertex])[:, [0, 2]]) * fps
    a = high <= 0.02
    b = new_high <= 0.02
    slide = a & (norm(step) * fps > 0.7)
    now = b & (norm(new_step) * fps > 0.7)
    masks = {
        'steps': keep,
        'before_low': a,
        'after_low': b,
        'before_slide': slide,
        'after_slide': now,
        'resolved_on_ground': slide & b & ~now,
        'resolved_off_ground': slide & ~b,
        'new_slide': ~slide & now,
        'lost_quiet': a & ~slide & ~b,
        'same_vertex_over': a & (paired > 0.7),
        'both_low': a & b,
    }
    return Counter({name: int((mask & keep).sum()) for name, mask in masks.items()})


def evaluate(local, baseline, candidate, mesh, report):
    model = Model(local / 'shadow57/short.glb')
    pair = surface_basis(mesh)
    rows = []
    for key, (_, fps, _) in read(local / 'shadow57/index.json').items():
        meta = np.array(read(local / f'shadow57/meta/{key}.json'))
        w, q = [
            np.fromfile(p / f'{key}.bin', '<f4').reshape(len(meta), 26, 3, 4).astype(float)
            for p in (baseline, candidate)
        ]
        surfaces = [[shoe(x[:, model.bones] @ model.inv, sole) for sole in pair] for x in (w, q)]
        sums = Counter()
        for ids in segments(meta, w):
            if len(ids) < 2:
                continue
            run = norm(np.diff(w[ids, 23, :, 3], axis=0)) * fps
            for x, y in zip(*surfaces, strict=True):
                sums.update(events(x[ids], y[ids], run, fps))
        rows.append(dict(scene=key, **sums))
    with report.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print({k: sum(r[k] for r in rows) for k in rows[0] if k != 'scene'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'baseline', 'candidate', 'mesh', 'report']:
        parser.add_argument(name, type=Path)
    evaluate(**vars(parser.parse_args()))
