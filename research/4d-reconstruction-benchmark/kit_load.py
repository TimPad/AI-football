"""Refine a Man Base sequence with paired stance, fall and torso constraints."""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from kit_balance import assets
from kit_brace import contacts
from kit_dive import falls
from kit_field_fit import scene
from kit_glide import proximity
from kit_load_fall import cushion
from kit_load_step import resolve
from kit_load_turn import steer
from kit_motion import norm, protect, read, segments
from kit_relay import compatible, swivel


def process(k, local, base, mesh, work, out):
    model, pair, vertices = assets(local, mesh)
    m, w, cam, samples, ball, fps = scene(local, base, work, k)
    fit = np.median(samples, axis=0)
    result = w.copy()
    for g in segments(m, w):
        if len(g) < 8:
            continue
        trial = steer(w[g], m[g], cam[g], fit[g], ball[g], fps, model, vertices)
        trial = resolve(trial, m[g], ball[g], fps, model, pair, vertices, w[g])
        if np.max(abs(trial - w[g])) > 1.0e-6:
            p = w[g, :, :, 3]
            guard = protect(
                np.minimum.reduce(
                    [
                        p[:, 23, 1] - 0.65,
                        p[:, 14, 1] - p[:, 23, 1] - 0.28,
                        p[:, [8, 16], 1].min(1) - 0.28,
                        1.0e-12 - falls(m[g], w[g], fps),
                    ]
                ),
                fps,
            )
            adjusted = trial.copy()
            swivel(adjusted, 0.65 * guard, fps)
            z, h, s, _ = contacts(trial, model, pair)
            zz, hh, ss, _ = contacts(adjusted, model, pair)
            changed = ((hh <= 0.02) != (h <= 0.02)) | ((h <= 0.02) & ((norm(ss) * fps > 0.7) != (norm(s) * fps > 0.7)))
            if (
                not changed.any()
                and zz.min() > -0.0049
                and compatible(adjusted, trial, proximity(trial, ball[g], model, vertices), ball[g], model, vertices)
            ):
                trial = adjusted
        trial = cushion(trial, cam[g], ball[g], fps, model, pair, vertices)
        result[g] = trial
    assert np.isfinite(result).all()
    result.astype('<f4').tofile(out / f'{k}.bin')
    shutil.copyfile(base / f'{k}.ball.json', out / f'{k}.ball.json')
    print(k, len(m), int((abs(w - result).max((1, 2, 3)) > 1.0e-6).sum()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'base', 'mesh', 'work', 'out']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--keys', nargs='+')
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    if args.base.resolve() == args.out.resolve():
        parser.error('Keep source poses separate')
    args.out.mkdir(exist_ok=True, parents=True)
    keys = args.keys or list(read(args.local / 'shadow57/index.json'))
    if len(set(keys)) != len(keys) or set(keys) - set(read(args.local / 'shadow57/index.json')):
        parser.error('Unknown or duplicate scene')
    if any((args.out / f'{k}.{ext}').exists() for k in keys for ext in ('bin', 'ball.json')):
        parser.error('Select an unused output path')
    job = partial(process, local=args.local, base=args.base, mesh=args.mesh, work=args.work, out=args.out)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(job, keys))
