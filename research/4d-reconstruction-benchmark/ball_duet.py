"""Rebuild paired Man Base and ball motion from a frozen pack. No publication."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from ball_benchmark import turn
from ball_bridge import recover
from ball_flight import low_ball, norm, project
from ball_guard import free_motion, refine_intervals, separate
from ball_joint import correct_surface, pose_update, solve
from ball_link import disambiguate, infer, shoes
from ball_modes_eval import evidence
from kit_balance import assets
from kit_motion import read


def secondary(src, k):
    log = read(src / 'report' / f'{k}.json')
    return [(int(i), np.array(log['hits'][str(i)][:2]), 0.65) for i in log['confirmed']]


def collect(local, archive, base, k):
    src = local / 'shadow57'
    data, cam, uv = evidence(local, archive, k)
    fps = data['fps']
    m = np.asarray(read(src / 'meta' / f'{k}.json'))
    w = np.fromfile(base / f'{k}.bin', '<f4').reshape(len(m), 26, 3, 4).astype(float)
    frames = data['frames']
    x = np.array([r['b'] or [np.nan] * 3 for r in frames], float)
    flags = np.array([r['st'] for r in frames])
    changes = read(base / f'{k}.ball.json')
    for key, point in changes.items():
        x[int(key)] = point
    return m, w, fps, cam, uv, x, flags, changes


def warnings(x, y, st, old_gap, fps):
    open_play = low_ball(x, st) & (old_gap >= 0.5)
    fast = norm(np.diff(x[:, :2], axis=0)) * fps > 1.2
    mask = open_play[:-2] & open_play[1:-1] & open_play[2:] & fast[:-1] & fast[1:]
    angle = turn(y)
    zig = (angle[1:] * angle[:-1] < 0) & (np.minimum(abs(angle[1:]), abs(angle[:-1])) > 5)
    return mask & (abs(angle) > 20), zig & mask[:-1] & mask[1:]


def summary(x, y, cam, uv, st, boots, other, events, gap, fps):
    low = boots.closest(x)[0]
    high = other.closest(y)[0]
    a, b = warnings(x, y, st, gap, fps)
    valid = np.isfinite(uv).all(1) & (st == 2)
    err = norm(project(cam[valid], y[valid]) - uv[valid])
    dist = high[list(events.values())]
    return dict(
        pen=int((high < -0.005).sum()),
        depth=float(np.maximum(-high, 0).sum()),
        lost=int(((low < 0.015) & (high >= 0.02)).sum()),
        new=int(((low >= -0.005) & (high < -0.005)).sum()),
        touch=int((abs(dist) < 0.02).sum()),
        gap=abs(dist).tolist(),
        err=err.tolist(),
        sharp=int(a.sum()),
        zig=int(b.sum()),
    )


def process(k, local, archive, base, mesh, out):
    src = local / 'shadow57'
    model, pair, vertices = assets(local, mesh)
    m, w, fps, cam, uv, x, st, changes = collect(local, archive, base, k)
    boots = shoes(m, w, x, fps, model, vertices)
    mode, events, gap = infer(x, st, boots, fps)
    events, ambiguous = disambiguate(x, cam, boots, events, mode, fps)
    extra = secondary(src, k)
    prior, confidence, bridges = recover(x, st, cam, uv, mode, gap, fps)
    protected = gap.copy()
    protected[list(events)] = 0.0
    # A straight line between frames is only a risk estimate. If enforcing
    # it breaks an actual plant or contact, privilege sampled geometry.
    for factor in (1.0, 0.0):
        y, legs = solve(x, cam, uv, st, w, fps, model, pair, boots, mode, events, prior, confidence, extra, factor)
        q = pose_update(w, legs, model, pair, fps)
        current = shoes(m, q, x, fps, model, vertices, reference=w)
        y = correct_surface(x, y, cam, st, boots, current, events, factor)
        y = separate(x, y, st, cam, boots, current)
        y = refine_intervals(x, y, st, cam, boots, current, events, fps)
        y = free_motion(x, y, st, protected, fps)
        errors = summary(x, y, cam, uv, st, boots, current, events, gap, fps)
        if not (errors['lost'] or errors['pen'] or errors['new']):
            break
    before = summary(x, x, cam, uv, st, boots, boots, events, gap, fps)
    after = summary(x, y, cam, uv, st, boots, current, events, gap, fps)
    old = boots.closest(x)[0]
    new = current.closest(y)[0]
    report = dict(
        scene=k,
        mode=mode.tolist(),
        flags=st.tolist(),
        bridges=bridges,
        ambiguous=ambiguous,
        before=before,
        after=after,
        events=[
            dict(frame=t, track=int(boots.track[j]), side=int(boots.side[j]), old=float(old[j]), new=float(new[j]))
            for t, j in events.items()
        ],
        dx=float(np.nanmax(norm(y - x))),
        dw=float(np.max(norm((q - w)[:, :, :, 3]))),
        poses=int((abs(q - w).max((1, 2, 3)) > 1.0e-6).sum()),
    )
    assert np.isfinite(q).all() and np.array_equal(np.isnan(x), np.isnan(y))
    for i in np.flatnonzero(norm(y - x) > 1e-6):
        changes[str(i)] = np.round(y[i], 6).tolist()
    q.astype('<f4').tofile(out / f'{k}.bin')
    (out / f'{k}.ball.json').write_text(json.dumps(changes, allow_nan=False))
    (out / f'{k}.report.json').write_text(json.dumps(report, allow_nan=False))
    print(
        k,
        before['pen'],
        after['pen'],
        after['lost'],
        after['new'],
        before['touch'],
        after['touch'],
        round(report['dx'], 3),
        round(report['dw'], 3),
        flush=True,
    )


def run(local, archive, base, mesh, out, keys, workers):
    index = read(local / 'shadow57/index.json')
    keys = keys or list(index)
    if set(keys) - index.keys() or len(keys) != len(set(keys)):
        raise ValueError('Unknown or repeated scenes')
    out.mkdir(parents=True, exist_ok=False)
    work = partial(process, local=local, archive=archive, base=base, mesh=mesh, out=out)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, keys))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local', 'archive', 'base', 'mesh', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--keys', nargs='+')
    parser.add_argument('--workers', type=int, default=4)
    run(**vars(parser.parse_args()))
