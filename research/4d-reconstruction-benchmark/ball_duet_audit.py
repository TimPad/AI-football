"""Recheck the serialized pose and ball files against the frozen comparison masks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ball_duet import collect, warnings
from ball_flight import arrays, norm, project
from ball_link import shoes
from ball_sweep import sweep
from kit_balance import assets
from kit_motion import read


def turn_masks(local, k, x, y, st, fps):
    source = local / 'ball57'
    data = json.loads((source / f'base/{k}.js').read_bytes()[15:-2])
    z, _, _, _, d, _ = arrays(data, {'frames': [{}] * len(x)})
    for r in read(source / f'report/{k}.json')['arcs']:
        d[r['a'] : r.get('down', r['b']) + 1] = -1
    a, b = warnings(z, x, st, d, fps)
    c, e = warnings(z, y, st, d, fps)
    return a, b, c, e


def turns(local, k, x, y, st, fps):
    a, b, c, e = turn_masks(local, k, x, y, st, fps)
    return dict(
        turns_before=a.sum(),
        turns_after=c.sum(),
        new_turns=(c & ~a).sum(),
        new_turn_frames=' '.join(map(str, np.flatnonzero(c & ~a) + 1)),
        zig_before=b.sum(),
        zig_after=e.sum(),
    )


def audit(local, archive, base, mesh, poses, out, selection=None, radius=1.12):
    model, _, surface = assets(local, mesh)
    rows, contacts, risks, intervals = [], [], [], []
    errors = []
    for k in read(local / 'shadow57/index.json'):
        m, w, fps, cam, uv, x, st, _ = collect(local, archive, base, k)
        _, q, _, _, _, y, _, _ = collect(local, archive, poses, k)
        report = read(poses / f'{k}.report.json')
        assert report['flags'] == st.tolist() and np.array_equal(np.isnan(x), np.isnan(y))
        ref, center = w, x
        if selection is not None:
            _, ref, _, _, _, center, _, _ = collect(local, archive, selection, k)
        near = shoes(m, w, center, fps, model, surface, reference=ref, radius=radius)
        final = shoes(m, q, center, fps, model, surface, reference=ref, radius=radius)
        g, h = near.closest(x)[0], final.closest(y)[0]
        i, j, old, phase, _ = sweep(near, x)
        ii, jj, new, fraction, _ = sweep(final, y)
        assert np.array_equal(i, ii) and np.array_equal(j, jj)
        for t in np.flatnonzero((old < 0) | (new < 0)):
            a = i[t]
            intervals.append(
                dict(
                    scene=k,
                    frame=near.t[a],
                    track=near.track[a],
                    side=near.side[a],
                    old_fraction=phase[t],
                    new_fraction=fraction[t],
                    old_mm=old[t] * 1000,
                    new_mm=new[t] * 1000,
                )
            )
        for t in np.flatnonzero(new < -0.005):
            a = i[t]
            risks.append(
                dict(
                    scene=k,
                    frame=near.t[a],
                    track=near.track[a],
                    side=near.side[a],
                    fraction=fraction[t],
                    old_mm=old[t] * 1000,
                    new_mm=new[t] * 1000,
                )
            )
        for event in report['events']:
            idx = (near.t == event['frame']) & (near.track == event['track']) & (near.side == event['side'])
            assert idx.sum() == 1
            contacts.append(
                dict(
                    scene=k,
                    frame=event['frame'],
                    track=event['track'],
                    side=event['side'],
                    alternative_tracks='',
                    used=1,
                    old_mm=g[idx][0] * 1000,
                    new_mm=h[idx][0] * 1000,
                )
            )
        for event in report['ambiguous']:
            contacts.append(
                dict(
                    scene=k,
                    frame=event['frame'],
                    track=event['near'],
                    side='',
                    alternative_tracks=' '.join(map(str, event['alternatives'])),
                    used=0,
                    old_mm='',
                    new_mm='',
                )
            )
        obs = np.isfinite(uv).all(1) & (st == 2)
        err = np.array([norm(project(cam[obs], path[obs]) - uv[obs]) for path in (x, y)])
        errors.append(err)
        rows.append(
            dict(
                scene=k,
                frames=len(st),
                observations=obs.sum(),
                missing=(st == 0).sum(),
                evaluated=len(report['bridges']),
                used=sum(r['used'] for r in report['bridges']),
                contacts=len(report['events']),
                ambiguous=len(report['ambiguous']),
                before=(g < -0.005).sum(),
                after=(h < -0.005).sum(),
                lost=((g < 0.015) & (h >= 0.02)).sum(),
                max_after_mm=max(0.0, -h.min(initial=0.0) * 1000),
                pairs=len(i),
                minimum_mm=new.min(initial=np.inf) * 1000,
                swept_below_zero=(new < 0).sum(),
                swept_before=(old < -0.005).sum(),
                swept_after=(new < -0.005).sum(),
                new_swept=((old >= -0.005) & (new < -0.005)).sum(),
                **turns(local, k, x, y, st, fps),
            )
        )
    out.mkdir(parents=True, exist_ok=False)
    for name, records, fields in [
        ('comparison', rows, rows[0].keys()),
        (
            'intervals',
            intervals,
            ['scene', 'frame', 'track', 'side', 'old_fraction', 'new_fraction', 'old_mm', 'new_mm'],
        ),
        ('risks', risks, ['scene', 'frame', 'track', 'side', 'fraction', 'old_mm', 'new_mm']),
        ('contacts', contacts, ['scene', 'frame', 'track', 'side', 'alternative_tracks', 'used', 'old_mm', 'new_mm']),
    ]:
        with (out / f'{name}.csv').open('x') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    print(
        len(rows),
        {
            key: sum(r[key] for r in rows)
            for key in rows[0]
            if key not in ('scene', 'new_turn_frames', 'max_after_mm', 'minimum_mm')
        },
    )
    print('minimum swept gap, mm', min(r['minimum_mm'] for r in rows))
    print('max penetration, mm', max(r['max_after_mm'] for r in rows))
    print('fit residuals P50 P90 P99', np.percentile(np.concatenate(errors, axis=1), [50, 90, 99], axis=1))
    print(
        'contact residuals, mm',
        np.median([[abs(r['old_mm']), abs(r['new_mm'])] for r in contacts if r['used']], axis=0),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local', 'archive', 'base', 'mesh', 'poses', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--selection', type=Path, help='Freeze broad-phase candidates from an earlier version')
    parser.add_argument('--radius', type=float, default=1.12)
    audit(**vars(parser.parse_args()))
