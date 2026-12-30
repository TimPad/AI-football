"""Local all-player Man Base fitting with HuMoR and the football motion graph."""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from kit_balance import assets
from kit_field_finish import finish
from kit_field_fit import scene, start
from kit_field_join import compose
from kit_field_obs import prepare
from kit_motion import read, segments


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def compile_track(local, base, work, mesh, k, out):
    model, pair, vertices = assets(local, mesh)
    m, w, cam, samples, ball, fps = scene(local, base, work, k)
    with np.load(work / 'prior' / f'{k}.npz') as det:
        q = det['w'].astype(float)
        valid = det['valid']
        contact = det['contact']
    if q.shape != w.shape or valid.shape != (len(w),) or contact.shape != (len(w), 9):
        raise ValueError(f'{k}: wrong prior dimensions')
    fit = np.median(samples[:, :, 5:17].astype('f'), axis=0)
    result = w.copy()
    for g in segments(m, w):
        result[g] = compose(w[g], q[g], m[g], valid[g], ball[g], fps, model, pair, vertices, contact[g], cam[g], fit[g])
    if not np.isfinite(result).all():
        raise ValueError(f'{k}: nonfinite pose')
    changes = base / f'{k}.ball.json'
    if changes.exists():
        shutil.copyfile(changes, out / changes.name)
    else:
        (out / changes.name).write_text('{}')
    result.astype('<f4').tofile(out / f'{k}.tmp')
    (out / f'{k}.tmp').replace(out / f'{k}.bin')
    return k, len(m), int(valid.sum()), int((np.abs(result - w).max(axis=(1, 2, 3)) > 1.0e-6).sum())


def process(k, local, base, work, mesh, archive, dense, index, out, compose_only):
    if not compose_only:
        data = prepare(local, base, archive, k, index[k][1], dense.get(k))
        np.savez(work / 'obs' / f'{k}.npz', **data)
        start(local, base, work, mesh, k)
        finish(local, base, work, mesh, k)
    return compile_track(local, base, work, mesh, k, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('local', 'base', 'mesh', 'inputs', 'work', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--dense', action='append', default=[], metavar='SCENE=FILE')
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--keys', nargs='+')
    parser.add_argument(
        '--compose-only', action='store_true', help='Use matched observation and prior caches from this run'
    )
    args = parser.parse_args()
    index = read(args.local / 'shadow57/index.json')
    keys = args.keys or list(index)
    dense = dict(item.split('=', 1) for item in args.dense)
    if set(keys) - set(index) or set(dense) - set(keys) or len(set(keys)) != len(keys):
        parser.error('Invalid or duplicate scene')
    if args.out.resolve() == args.base.resolve() or any(
        (args.out / f'{k}.{ext}').exists() for k in keys for ext in ('bin', 'ball.json')
    ):
        parser.error('Choose an unused output directory separate from the baseline')
    if not args.compose_only:
        if not (args.work / 'best.pth').is_file():
            parser.error('Provide HuMoR best.pth in the private work directory')
        for d in ['work', 'obs', 'prior']:
            if any((args.work / d / f'{k}.npz').exists() for k in keys):
                parser.error('Use a clean work directory for a new fit')
            (args.work / d).mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    job = partial(
        process,
        local=args.local,
        base=args.base,
        mesh=args.mesh,
        archive=read(args.inputs),
        work=args.work,
        out=args.out,
        dense=dense,
        index=index,
        compose_only=args.compose_only,
    )
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup) as pool:
        for record in pool.map(job, keys):
            print(*record, flush=True)


if __name__ == '__main__':
    main()
