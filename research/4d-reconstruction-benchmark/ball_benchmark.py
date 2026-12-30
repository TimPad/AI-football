"""Compare a frozen replay set with ball-only reconstruction, offline."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ball_flight import arrays, low_ball, norm, project, refine
from ball_observations import retrack
from heading_film import source_frames


def turn(z):
    v = np.diff(z[:, :2], axis=0)
    return np.degrees(np.arctan2(v[:-1, 0] * v[1:, 1] - v[:-1, 1] * v[1:, 0], (v[:-1] * v[1:]).sum(1)))


def deviation(path):
    v = path[-1, :2] - path[0, :2]
    off = (path[:, :2] - path[0, :2]) @ np.array([v[1], -v[0]])
    return float(np.max(np.abs(off)) / max(norm(v), 1e-8))


def evaluate(x, y, st, P, uv, dist, fps, arcs, repairs):
    # All comparisons use the same original frames, including rejections.
    seen = (st == 2) & np.isfinite(uv).all(1) & np.isfinite(x).all(1)
    air = np.zeros(len(y), bool)
    rejected = air.copy()
    for r in arcs:
        sl = slice(r['a'], r['b'] + 1)
        air[r['a'] : r.get('down', r['b']) + 1] = True
        r['max_offset'] = [deviation(z[sl]) for z in (x, y)]
        r['peak_before'] = float(np.max(x[sl, 2]))
    for r in repairs:
        rejected[r['first'] : r['last'] + 1] = True
    open_play = low_ball(x, st) & (dist >= 0.5)
    fast = norm(np.diff(x[:, :2], axis=0)) * fps > 1.2
    triple = open_play[:-2] & open_play[1:-1] & open_play[2:] & fast[:-1] & fast[1:]
    ground = triple & ~(air[:-2] | air[1:-1] | air[2:])

    def score(z):
        angles = turn(z)
        rev = (angles[1:] * angles[:-1] < 0) & (np.minimum(abs(angles[1:]), abs(angles[:-1])) > 5)
        err = norm(project(P, z) - uv)
        return dict(
            zigzags=(np.flatnonzero(rev & ground[1:] & ground[:-1]) + 1).tolist(),
            turns=abs(angles[ground]),
            acceleration=norm(np.diff(z[:, :2], n=2, axis=0))[ground] * fps**2,
            px=err[seen],
            px_kept=err[seen & ~rejected],
            px_air=err[seen & air],
            px_rejected=err[seen & rejected],
            sharp=int((abs(angles[ground]) > 20).sum()),
        )

    return score(x), score(y)


def summarize(rows):
    out = {}
    for side in ['before', 'after']:
        scores = [row[side] for row in rows]
        m = {'zigzags': sum(len(z['zigzags']) for z in scores), 'sharp': sum(z['sharp'] for z in scores)}
        for key in ['turns', 'acceleration', 'px', 'px_kept', 'px_air', 'px_rejected']:
            arr = np.concatenate([s[key] for s in scores])
            if len(arr):
                m[key] = dict(
                    n=len(arr),
                    mean=float(arr.mean()),
                    median=float(np.median(arr)),
                    p95=float(np.quantile(arr, 0.95)),
                    worst=float(np.max(arr)),
                )
        out[side] = m
    return out


def process(root, base, key, index, output):
    src = (base / f'{key}.js').read_bytes()
    n, fps, sha = index[key]
    if hashlib.sha256(src).hexdigest() != sha:
        raise ValueError('Baseline changed: ' + key)
    data = json.loads(src[15:-2])
    raw = json.loads((root / f'flight-impacts/raw/{key}.json').read_text())
    x, st, P, uv, dist, f = arrays(data, raw)
    if len(x) != n or f != fps or len(uv) != n or raw['fps'] != fps or data['key'] != key:
        raise ValueError('Clock mismatch: ' + key)

    def gray(a, b):
        return [frame.to_ndarray(format='gray') for _, frame in source_frames(root, key, data, a, b)]

    track, flags, hits, fixes = retrack(x, st, P, uv, dist, f, gray)
    people = [np.asarray([row[3:] for row in w['people']]).reshape(-1, 3) / 1000 for w in data['frames']]
    proximity = dist.copy()
    for fix in fixes:
        for i in range(fix['source'], fix['next']):
            proximity[i] = norm(people[i] - track[i]).min(initial=np.inf)
    result, arcs, lock = refine(track, flags, P, hits, proximity, f, people)
    if not np.array_equal(np.isnan(result), np.isnan(x)):
        raise ValueError('Missing observation changed')
    if not np.array_equal(result[x[:, 2] >= 0.29], x[x[:, 2] >= 0.29]):
        raise ValueError('Existing aerial path changed')
    changed = norm(result - x) > 1e-7
    for i in np.flatnonzero(changed):
        data['frames'][i]['b'] = result[i].round(6).tolist()
    y = np.array([r['b'] or [np.nan] * 3 for r in data['frames']])
    if not np.isfinite(y[changed]).all() or np.any(y[changed, 2] < 0.10499):
        raise ValueError('Bad ball coordinates: ' + key)
    left, right = evaluate(x, y, st, P, uv, dist, f, arcs, fixes)
    row = dict(
        key=key,
        n=n,
        fps=f,
        missing=int(np.isnan(y[:, 0]).sum()),
        changed=int(changed.sum()),
        arcs=arcs,
        repairs=fixes,
        before=left,
        after=right,
    )
    info = summarize([row])
    info.update(
        dict(key=key, changed=row['changed'], arcs=arcs, repairs=fixes, zigzags=[left['zigzags'], right['zigzags']])
    )
    (output / 'report' / f'{key}.json').write_text(json.dumps(info, indent=2, allow_nan=False))
    (output / 'data' / f'{key}.js').write_bytes(
        src[:15] + json.dumps(data, separators=(',', ':'), allow_nan=False).encode() + src[-2:]
    )
    return row


def run(root, base, index_file, output):
    index = json.loads(index_file.read_text())
    if base.resolve() == (output / 'data').resolve():
        raise ValueError('Output must be separate from the baseline')
    for folder in ['report', 'data']:
        (output / folder).mkdir(exist_ok=True, parents=True)
    stats = []
    for key in index:
        stats.append(process(root, base, key, index, output))
    summary = summarize(stats)
    delta = np.array([len(row['after']['zigzags']) - len(row['before']['zigzags']) for row in stats])
    summary.update(
        dict(
            clips=len(stats),
            frames=sum(z['n'] for z in stats),
            missing=sum(z['missing'] for z in stats),
            changed=sum(z['changed'] for z in stats),
            better=int(sum(delta < 0)),
            same=int(sum(delta == 0)),
            worse=int(sum(delta > 0)),
            arcs={z['key']: z['arcs'] for z in stats if z['arcs']},
            repairs={z['key']: z['repairs'] for z in stats if z['repairs']},
        )
    )
    (output / 'report' / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'base', 'index', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.base, args.index, args.output), indent=2))
