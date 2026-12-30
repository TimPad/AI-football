"""Reproduce the second-pass comparison with the original frozen metric mask."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ball_benchmark import evaluate, summarize
from ball_flight import norm, project
from ball_light_fit import ease_bounces, refine_light
from ball_reacquire import fit_lob
from ball_rescan import load_clip
from ball_second_pass import associates, corroborate, regularize, repeat_mask, use_observations


def read(path):
    return json.loads(path.read_text())


def detections(data):
    return {int(i): np.array(v).reshape(-1, 5) for i, v in data.items()}


def compare(key, root, previous, out, idx, checks):
    base = previous / 'data'
    scene, (x, st, p, u, d, f) = load_clip(root, base, key)
    _, (original, flags, cam, _, dist, fps) = load_clip(root, previous / 'base', key)
    old = read(previous / 'report' / f'{key}.json')
    meta = read(out / 'det' / f'{key}.json')
    measure = read(out / 'spots' / f'{key}.json')
    extra = out / 'extra' / f'{key}.json'
    if not (idx[key][2] == meta['sha'] == hashlib.sha256((base / f'{key}.js').read_bytes()).hexdigest()):
        raise ValueError(f'Input revision changed: {key}')
    if not (len(x) == idx[key][0] and fps == f == idx[key][1] and np.array_equal(flags, st) and np.array_equal(cam, p)):
        raise ValueError('Different source clocks or projections')
    obs = detections(meta['detections'])
    more = detections(read(extra)) if extra.exists() else {}
    dup = repeat_mask(measure, len(x))
    hits = associates(x, st, p, u, d, f, obs, dup)
    y, light = refine_light(x, st, p, u, d, f, measure, old['arcs'])
    y, lobs = fit_lob(y, st, p, d, f, obs, more, dup)
    y = ease_bounces(y, light + lobs, f)
    blocked = np.zeros(len(y), bool)
    for r in light + lobs:
        blocked[max(0, r.get('start', r['a']) - 5) : r.get('c', r['b']) + 6] = True
    for r in old['arcs']:
        blocked[max(0, r['a'] - 2) : r.get('down', r['b']) + 3] = True
    y = regularize(y, st, p, u, d, f, dup, blocked)
    confirmed = corroborate(hits, [v[key] for v in checks])
    y, used = use_observations(y, st, p, confirmed, blocked, f)
    if not np.array_equal(np.isnan(x), np.isnan(y)):
        raise ValueError('Changed missing track')
    changed = norm(y - x) > 1e-7
    if not np.isfinite(y[changed]).all() or np.any(y[changed, 2] < 0.10499):
        raise ValueError('Invalid position')
    y[changed] = np.round(y[changed], 6)
    for i in np.flatnonzero(changed):
        scene['frames'][i]['b'] = y[i].tolist()

    # Do NOT reclassify the newly recovered flights out of the denominator.
    def score(position):
        return evaluate(original, position, st, p, u, dist, f, old['arcs'], old['repairs'])[1]

    before, after = score(x), score(y)
    if before['zigzags'] != old['zigzags'][1] or before['sharp'] != old['after']['sharp']:
        raise ValueError('Baseline mismatch')
    row = {'before': before, 'after': after}
    scorecard = summarize([row])
    # Motion near the player's projected body can indicate partial occlusion,
    # including contacts where no trustworthy metric-depth estimate exists.
    proximity = []
    for i in used:
        pts = np.asarray([q[3:] for q in scene['frames'][i]['people']]).reshape(-1, 3) / 1000

        if len(pts):
            uv = project(p[i], pts).reshape(-1, 17, 2)
            diameter = norm(project(p[i], x[i] + [0, 0, 0.21]) - project(p[i], x[i]))
            point = np.array(hits[i][:2])
            A = uv[:, [1, 2, 1, 2, 7, 8, 7, 8, 9, 10, 3, 4, 5, 6, 11, 12, 11, 12, 0, 0]]
            B = uv[:, [2, 8, 7, 4, 8, 10, 9, 7, 11, 12, 1, 2, 3, 4, 13, 14, 15, 16, 1, 2]]
            v = B - A
            t = np.clip(((point - A) * v).sum(2) / np.maximum(1e-6, (v * v).sum(2)), 0, 1)
            if np.min(norm(point - (A + t[:, :, None] * v))) < 1.6 * diameter:
                proximity.append(int(i))
    scorecard.update(
        key=key,
        n=len(y),
        fps=f,
        missing=int(np.sum(st == 0)),
        changed=int(changed.sum()),
        scan=len(obs),
        extra=len(more),
        rescanned_gaps=int(np.sum(st == 1)),
        repeated=int(dup.sum()),
        zigzags=[before['zigzags'], after['zigzags']],
        duplicate_zigs=sum(int(dup[i : i + 3].any()) for i in before['zigzags']),
        hits=hits,
        confirmed=list(confirmed),
        used=used,
        near=proximity,
        light=light,
        lobs=lobs,
    )
    if used:
        ix = np.array(used)
        target = np.array([hits[i][:2] for i in used])
        scorecard['fit'] = [norm(project(p[ix], q[ix]) - target).tolist() for q in [x, y]]
    (out / 'report' / f'{key}.json').write_text(json.dumps(scorecard, allow_nan=False, indent=2))
    (out / 'data' / f'{key}.js').write_text(
        'window.EPISODE=' + json.dumps(scene, separators=(',', ':'), allow_nan=False) + ';\n'
    )
    return scorecard, row


def run(root, previous, out):
    if (out / 'data').resolve() == (previous / 'data').resolve():
        raise ValueError('Would overwrite previous data')
    for folder in ['report', 'data']:
        (out / folder).mkdir(exist_ok=True, parents=True)
    index = read(out / 'index.json')
    checks = [read(out / name) for name in ['cross.json', 'cross416.json']]
    reports = []
    scores = []
    for k in index:
        rep, row = compare(k, root, previous, out, index, checks)
        reports.append(rep)
        scores.append(row)
        if rep['after']['zigzags'] or rep['before']['sharp'] != rep['after']['sharp'] or rep['lobs'] or rep['light']:
            print(
                k,
                rep['zigzags'],
                rep['before']['sharp'],
                rep['after']['sharp'],
                len(rep['light']),
                len(rep['lobs']),
                flush=True,
            )
    s = summarize(scores)
    for key in ['n', 'scan', 'extra', 'missing', 'rescanned_gaps', 'changed', 'repeated', 'duplicate_zigs']:
        s[key] = sum(r[key] for r in reports)
    for key in ['hits', 'confirmed', 'used', 'near', 'light', 'lobs']:
        s[key] = sum(len(r[key]) for r in reports)
    s['used_clips'] = sum(bool(r['used']) for r in reports)
    s['near_clips'] = sum(bool(r['near']) for r in reports)
    if s['used']:
        s['fit'] = [float(np.median([v for r in reports if 'fit' in r for v in r['fit'][j]])) for j in [0, 1]]
    s['clips'] = len(index)
    (out / 'report' / 'summary.json').write_text(json.dumps(s, indent=2, allow_nan=False))
    print(json.dumps(s, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'previous', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.root, args.previous, args.output)
