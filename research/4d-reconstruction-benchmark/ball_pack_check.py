"""Exhaustive boot-vertex check on decoded viewer matrices. No ankle-distance prefilter."""

import argparse
import base64
import csv
from pathlib import Path

import numpy as np
from ball_flight import RADIUS, norm
from ball_sweep import chord
from kit_balance import shoe, surface_basis
from kit_motion import read


def decode(scene, meta):
    n = len(meta)
    lookup = {(t, s): i for i, (t, s, *_) in enumerate(meta)}
    origin = []
    order = []
    frames = scene['frames']
    for i, frame in enumerate(frames):
        for row in frame['people']:
            order.append(lookup[i, row[0]])
            origin.append([(row[j] + row[j + 3]) * 0.0005 for j in (24, 26, 25)])
    if sorted(order) != list(range(n)):
        raise ValueError('Pose indices differ between export and metadata')
    bits = np.frombuffer(base64.b64decode(scene['motion'], validate=True), 'u1').reshape(576, n)
    skin = bits.T.copy().view('<i2').reshape(n, 24, 3, 4) / 8192.0
    skin[:, :, :, 3] += np.asarray(origin)[:, None]
    xyz = np.array([f['b'] or [np.nan] * 3 for f in frames])[:, [0, 2, 1]]
    return skin[np.argsort(order)].astype('f'), xyz


def distances(meta, skin, ball, sole):
    lookup = {(t, k): i for i, (t, _, k, *_) in enumerate(meta)}
    if len(lookup) != len(meta):
        raise ValueError('A track occurs twice in the same frame')
    t = meta[:, 0]
    observed = np.isfinite(ball).all(1)[t]
    points = np.flatnonzero(observed)
    nxt = np.array([lookup.get((s + 1, k), -1) for s, _, k, *_ in meta])
    use = observed & (nxt >= 0) & observed[nxt]
    gap = np.full(len(meta), np.nan)
    sweep = np.full(len(meta), np.nan)
    for start in range(0, len(points), 192):
        group = points[start : start + 192]
        delta = ball[t[group], None] - shoe(skin[group], sole).transpose(0, 2, 1)
        gap[group] = norm(delta).min(1) - RADIUS
        ids = group[use[group]]
        if not len(ids):
            continue
        dest = nxt[ids]
        other = ball[t[dest], None] - shoe(skin[dest], sole).transpose(0, 2, 1)
        sweep[ids] = chord(delta[use[group]], other)[0]
    return gap, sweep


def audit(local, mesh, base, candidate, out, events=None, triangles=False):
    faces = []
    surface = surface_basis(mesh, height=0.14)
    contacts = []
    totals = []
    details = []
    for k in read(local / 'shadow57/index.json'):
        meta = np.array(read(local / f'shadow57/meta/{k}.json'))
        scenes = [read(next(folder.glob(k[:2] + '*/' + k[2:] + '.json'))) for folder in (base, candidate)]
        (w, x), (q, y) = [decode(scene, meta) for scene in scenes]
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            raise ValueError(f'Visibility mismatch for {k}')
        selected = read(events / f'{k}.report.json')['events'] if events is not None else []
        if triangles:
            from ball_surface import inspect

            for version, skin, ball in [('before', w, x), ('after', q, y)]:
                for t, track, side, moving, gap, phase, _ in inspect(meta, skin, ball, mesh, margin=0.021):
                    faces.append([k, version, t, track, side, moving, gap * 1000, phase])
        for side, sole in enumerate(surface):
            g, a = distances(meta, w, x, sole)
            h, b = distances(meta, q, y, sole)
            for e in selected:
                if e['side'] != side:
                    continue
                (i,) = np.flatnonzero((meta[:, 0] == e['frame']) & (meta[:, 2] == e['track']))
                if not np.isfinite(g[i] + h[i]):
                    raise ValueError(f'No visible ball for {k} at {e["frame"]}')
                contacts.append([k, e['frame'], e['track'], side, g[i] * 1000, h[i] * 1000])
            for i in np.flatnonzero((a < -0.005) | (b < 0.0)):
                details.append([k, meta[i, 0], meta[i, 2], side, 1000 * a[i], 1000 * b[i]])
            totals.append(
                [
                    k,
                    side,
                    np.isfinite(a).sum(),
                    (a < -0.005).sum(),
                    (b < -0.005).sum(),
                    (b < 0).sum(),
                    (g < -0.005).sum(),
                    (h < -0.005).sum(),
                    np.nanmin(b, initial=np.inf) * 1000,
                    np.nanmin(h, initial=np.inf) * 1000,
                ]
            )
    out.mkdir(exist_ok=False, parents=True)
    for name, rows, cols in [
        (
            'packed',
            totals,
            'scene side intervals before after below_zero sampled_before sampled_after minimum_mm sampled_minimum_mm',
        ),
        ('detail', details, 'scene frame track side old_mm new_mm'),
        ('contacts', contacts, 'scene frame track side old_mm new_mm'),
    ]:
        with (out / f'{name}.csv').open('x') as stream:
            writer = csv.writer(stream)
            writer.writerow(cols.split())
            writer.writerows(rows)
    if triangles:
        with (out / 'surfaces.csv').open('x') as stream:
            writer = csv.writer(stream)
            writer.writerow('scene version frame track side moving gap_mm phase'.split())
            writer.writerows(faces)
        for version in ('before', 'after'):
            for mode in (0, 1):
                gaps = [r[6] for r in faces if r[1] == version and r[5] == mode]
                print(
                    'Boot surface',
                    version,
                    'interval' if mode else 'frame',
                    'below zero',
                    sum(x < 0 for x in gaps),
                    'min mm',
                    min(gaps, default=None),
                )
    print(
        'Counts',
        np.array([r[2:-2] for r in totals]).sum(0),
        'minimum mm',
        min(r[-2] for r in totals),
        'sampled mm',
        min(r[-1] for r in totals),
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('local', 'mesh', 'base', 'candidate', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--events', type=Path, help='Reports from the baseline with fixed contact identities')
    parser.add_argument(
        '--triangles', action='store_true', help='Also check the boot triangle interiors on the exported mesh'
    )
    audit(**vars(parser.parse_args()))
