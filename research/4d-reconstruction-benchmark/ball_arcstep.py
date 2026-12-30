"""Paired passes on saved replay exports and their parents. Always write to a fresh directory."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from ball_continuous import packing_margin, resolve
from ball_duet import collect
from ball_duet_audit import turn_masks, turns
from ball_link import shoes
from ball_sweep import sweep
from kit_arc_knee import ease
from kit_balance import assets
from kit_motion import norm, read


def contact_ids(boots, events):
    rows = []
    for event in events:
        idx = np.flatnonzero(
            (boots.t == event['frame']) & (boots.track == event['track']) & (boots.side == event['side'])
        )
        if len(idx) != 1:
            raise ValueError('Contact is not uniquely mapped to a boot')
        rows.append(int(idx[0]))
    return rows


def process(k, local, archive, parent, base, mesh, out, *, strike=False, touch=False, limits=()):
    model, pair, surface = assets(local, mesh)
    m, w, fps, cam, uv, x, st, changes = collect(local, archive, base, k)
    parent_data = collect(local, archive, parent, k)
    ref = parent_data[5]
    history = read(base / f'{k}.report.json')
    active = np.zeros(len(x), bool)

    def geometry(p):
        return shoes(m, p, x, fps, model, surface, reference=w, radius=1.85)

    source = geometry(w)
    start = source.closest(x)[0]
    ids = contact_ids(source, history['events'])
    important = start < 0.015
    important[ids] = True
    if touch:
        from ball_touch import refine

        if not np.array_equal(parent_data[0], m) or parent_data[1].shape != w.shape:
            raise ValueError(f'Parent pose mismatch for {k}')
        y, q = refine(m, parent_data[1], w, x, cam, fps, model, pair, mesh, history, limits)
        coupled = False
    elif strike:
        from ball_strike import refine

        y, q, guide = refine(m, w, x, st, ref, cam, uv, model, pair, geometry, source, important, ids, fps)
        coupled = False
    else:
        # Only flag corners that the preceding fit introduced into open play.
        previous, _, current, _ = turn_masks(local, k, ref, x, st, fps)
        active[1:-1] = current & ~previous
        points = x[:, [0, 2, 1]]
        cameras = cam[:, :, [0, 2, 1, 3]]
        q = ease(m, w, points, cameras, fps, model, pair)
        boots = geometry(q)

        def fit(b, pose=None):
            return resolve(x, st, cam, uv, b, important, active, fps, pose)

        y = fit(boots)
        coupled = bool((sweep(boots, y)[2] < -0.0005).any() or (boots.closest(y)[0][important] >= 0.02).any())
        if coupled:
            fit(boots, q)
            boots = geometry(q)
            y = fit(boots)
    q = q.astype('<f4')
    boots = geometry(q.astype(float))
    if not touch:
        y = np.round(packing_margin(y, boots), 6)
    if strike:
        from ball_surface import protect, tighten

        y = tighten(m, w, q, model, x, y, mesh, history['events'])
        y = protect(m, q, model, y, mesh)
    gap = boots.closest(y)[0]
    old = sweep(source, x)[2]
    new = sweep(boots, y)[2]
    stat = turns(local, k, x, y, st, fps)
    delta = norm(q[:, :, :, 3] - w[:, :, :, 3])
    print(
        k,
        'risks',
        sum(old < -0.005),
        sum(new < -0.005),
        'worst',
        round(1000 * new.min(initial=0), 2),
        'contacts',
        sum(important & (gap >= 0.02)),
        'turns',
        stat['new_turn_frames'],
        'coupled',
        coupled,
        flush=True,
    )
    report = dict(
        scene=k,
        flags=st.tolist(),
        mode=history['mode'],
        bridges=[],
        ambiguous=history['ambiguous'],
        events=[
            dict(frame=e['frame'], side=e['side'], track=e['track'], old=float(start[i]), new=float(gap[i]))
            for e, i in zip(history['events'], ids, strict=True)
        ],
        coupled=coupled,
        corrected_turns=np.flatnonzero(active).tolist(),
        worst=float(new.min(initial=0)),
        poses=int((delta.max(1) > 1.0e-6).sum()),
        maximum=float(delta.max()),
    )
    if strike or touch:
        if (new < 0).any() or (gap < 0).any() or (gap[important] >= 0.02).any():
            raise ValueError(f'Boot intersection or lost contact in {k}')
        if stat['new_turns'] or stat['zig_after'] > stat['zig_before']:
            raise ValueError(f'New direction change in {k}')
        report['height_prior'] = history.get('height_prior', []) if touch else np.flatnonzero(guide.strength).tolist()
        report['min_gap'] = float(new.min(initial=1.0))
        report['lost'] = int(sum(important & (gap >= 0.02)))
        report['new_turns'] = int(stat['new_turns'])
        report['max_shift'] = float(np.nanmax(norm(x - y)))
    if not np.isfinite(q).all() or not np.array_equal(np.isnan(x), np.isnan(y)):
        raise ValueError(f'Invalid output for {k}')
    for t in np.flatnonzero(norm(y - x) > 1.0e-7):
        changes[str(t)] = y[t].tolist()
    q.tofile(out / f'{k}.bin')
    (out / f'{k}.ball.json').write_text(json.dumps(changes, allow_nan=False))
    (out / f'{k}.report.json').write_text(json.dumps(report, allow_nan=False))


def run(local, archive, parent, base, mesh, out, keys, workers, strike=False, touch=False):
    if touch and strike:
        raise ValueError('Select exactly one refinement stage')
    index = read(local / 'shadow57/index.json')
    keys = keys or list(index)
    if set(keys) - index.keys() or len(keys) != len(set(keys)):
        raise ValueError('Unknown or repeated scenes')
    limits = ()
    if touch:
        from kit_touch_knee import thresholds

        limits = thresholds(local, base, index)
    out.mkdir(parents=True, exist_ok=False)
    work = partial(
        process,
        local=local,
        archive=archive,
        parent=parent,
        base=base,
        mesh=mesh,
        out=out,
        strike=strike,
        touch=touch,
        limits=limits,
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, keys))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local', 'archive', 'parent', 'base', 'mesh', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--keys', nargs='+')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument(
        '--strike',
        action='store_true',
        help='Refine existing Arcstep contacts using the low-ball source track as parent',
    )
    parser.add_argument(
        '--touch',
        action='store_true',
        help='Use Strike poses as input and their Arcstep parent for knee regression detection',
    )
    run(**vars(parser.parse_args()))
