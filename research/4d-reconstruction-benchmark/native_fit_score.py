"""Paired image residuals, measured on the very same samples in both renders."""

import csv
import json
from pathlib import Path

import numpy as np
from native_clearance import feet, floor
from native_fit import measure_data, project, split
from native_series import groups, inputs, norm, read
from player_reel import NAMES, timeline

J = [10, 18, 9, 17, 8, 16, 3, 7, 2, 6, 1, 5]
GROUPS = ['shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle']


def adjacent(meta, obs):
    candidates = groups(meta)
    a = np.concatenate([ix[:-1] for ix in candidates])
    b = np.concatenate([ix[1:] for ix in candidates])
    valid = (meta[b, 0] == meta[a, 0] + 1) & (norm(obs[b, 7] - obs[a, 7]) < 1)
    return a[valid], b[valid]


def slip(variants, a, b, fps):
    # The same sample of one physical surface is used at both times and
    # in both variants. Select a contact vertex by height, not speed.
    result = []
    for bones, points in feet():
        sample = points[:, ::53].copy()
        xyz = np.stack(
            [(w[:, bones, :, :].transpose(0, 2, 1, 3)[:, :3].reshape(-1, 3, len(bones) * 4) @ sample) for w in variants]
        )
        dist = np.maximum(np.abs(xyz[:, a, 1]), np.abs(xyz[:, b, 1])).max(0)
        j = dist.argmin(1)
        ok = dist[np.arange(len(j)), j] <= 0.02
        coords = xyz.transpose(0, 1, 3, 2)[:, :, :, [0, 2]]
        result.append(np.stack([norm(x[a, j] - x[b, j])[ok] * fps for x in coords]))
    return np.concatenate(result, axis=1)


def compare(k, n, fps):
    meta, obs, _, _ = inputs(k)
    P, uv, good, protected = measure_data(k, meta, obs)
    ok = good[:, 1:13]
    mask = ok & split(meta[:, 0])[:, None]
    variants = [np.load(f'{label}/{k}.npy') for label in ('before', 'refined')]
    paired = np.stack([w[:, :, :3, 3][:, J] for w in variants])
    lens = norm(paired[:, :, [0, 2, 1, 3, 6, 8, 7, 9]] - paired[:, :, [2, 4, 3, 5, 8, 10, 9, 11]])
    span = np.max([np.ptp(lens[:, ix], axis=1).max(1) for ix in groups(meta)], axis=0) * 1000
    pred = np.stack([project(P, x) for x in paired])
    target = uv[:, 1:13]
    err = norm(pred - target)
    a, b = adjacent(meta, obs)
    motion = norm((pred[:, b] - pred[:, a]) - (target[b] - target[a]))
    values = {
        'all_px': err[:, ok],
        'test_px': err[:, mask],
        'legs_px': err[:, :, 8:][:, ok[:, 8:]],
        'delta_px': motion[:, ok[b] & ok[a]],
        'slip_m_s': slip(variants, a, b, fps),
    }
    for j, key in enumerate(GROUPS):
        sl = slice(2 * j, 2 * j + 2)
        values[key + '_px'] = err[:, :, sl][:, ok[:, sl]]
    profiles = read(f'profiles/{k}.json')
    assert all(np.isfinite(v).all() for v in values.values())
    assert len(profiles) == len(groups(meta)) and sum(p['rows'] for p in profiles) == len(meta)
    low = np.stack([floor(variants[0]), np.load(f'stats/{k}_floor.npy')])
    res = dict(
        key=k,
        match=NAMES[k[:2]],
        replay=int(k[2:]),
        frames=n,
        fps=fps,
        poses=len(meta),
        groups=len(profiles),
        prior=sum(max(p['measurements']) < 4 for p in profiles),
        prior_rows=sum(p['rows'] for p in profiles if max(p['measurements']) < 4),
    )
    for label, metric in [
        ('below_5mm', (low < -0.005).sum((1, 2))),
        ('above_20mm', (low.min(2) > 0.02).sum(1)),
        ('length_range_mm', span),
    ]:
        res[label + '_before'], res[label + '_after'] = metric.tolist()
    for name, p in values.items():
        res[name + '_count'] = p.shape[1]
        res[name + '_before'], res[name + '_after'] = np.median(p, axis=1).tolist()
    return res, values


def main():
    index = read('../kitlite/list.json')
    keys, chapters = timeline(index)
    rows = []
    collected = {}
    for k, c in zip(keys, chapters, strict=True):
        n, fps, _ = index[k]
        row, values = compare(k, n, fps)
        row['time_s'] = c['start'] / 90000
        rows.append(row)
        for name, p in values.items():
            collected.setdefault(name, []).append(p)
        print(k, row['all_px_before'], row['all_px_after'], row['test_px_before'], row['test_px_after'], flush=True)
    stats = {
        key: sum(r[key] for r in rows)
        for key in [
            'frames',
            'poses',
            'groups',
            'prior',
            'prior_rows',
            'below_5mm_before',
            'below_5mm_after',
            'above_20mm_before',
            'above_20mm_after',
        ]
    }
    stats['max_range_mm'] = [max(r['length_range_mm_' + tag] for r in rows) for tag in ['before', 'after']]
    for name, data in collected.items():
        joined = np.concatenate(data, axis=1)
        med = np.array([np.median(a, axis=1) for a in data])
        stats[name] = dict(
            count=joined.shape[1],
            pooled_px_or_m_s=np.median(joined, axis=1).tolist(),
            p90=np.percentile(joined, 90, axis=1).tolist(),
            better=int((med[:, 0] > med[:, 1]).sum()),
            worse=[keys[i] for i in np.flatnonzero(med[:, 1] > med[:, 0])],
        )
    with Path('report/results.csv').open('w', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    Path('report/summary.json').write_text(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
