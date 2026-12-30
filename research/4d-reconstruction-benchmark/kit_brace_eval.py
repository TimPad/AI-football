"""Paired material-point checks, using one reference clock even after a change of gait."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from kit_balance import assets, shoe
from kit_brace import centre, contacts, course, transfer
from kit_motion import XZ, dot, norm, read, segments
from kit_stride import patch_data


def drift(old, new, mask, fps):
    v, h, step = patch_data(old)
    _, new_h, new_step = patch_data(new)
    rows = np.arange(len(v))
    changed = (new[rows + 1, :, v] - new[rows, :, v]) * XZ
    a = norm(step) * fps
    b = norm(changed) * fps
    low = mask & (h <= 0.02)
    now = mask & (new_h <= 0.02)
    before = low & (a > 0.7)
    after = now & (norm(new_step) * fps > 0.7)
    return dict(
        pairs=mask.sum(),
        low=low.sum(),
        new_low=now.sum(),
        old=before.sum(),
        new=after.sum(),
        paired=(low & (b > 0.7)).sum(),
        old_sum=a[low].sum(),
        paired_sum=b[low].sum(),
        fixed_low=(before & now & ~after).sum(),
        released=(before & ~now).sum(),
        added=(after & ~before).sum(),
        quiet_lost=(low & ~before & ~now).sum(),
        both=(low & now).sum(),
        switched=(low & ~before & (b > 0.7)).sum(),
    )


def evaluate_segment(w, q, ref, model, pair, fps):
    run = norm(np.diff(w[:, 23, :, 3], axis=0)) * fps
    previous = norm(np.diff(ref[:, 23, :, 3], axis=0)) * fps
    p = w[:, :, :, 3]
    _, _, turn = course(p, fps)
    # gate of 0.5 corresponds to a heading change of 18 degrees in
    # approximately .32 s above 1.9 m/s, with a higher bar near rest.
    shift = turn[:-1] >= 0.50
    result = Counter()
    for ps in pair:
        a, b = [shoe(x[:, model.bones] @ model.inv, ps) for x in (w, q)]
        for label, mask in [('run', run >= 3), ('glide', previous >= 3), ('turn', shift)]:
            result.update({label + '_' + k: v for k, v in drift(a, b, mask, fps).items()})
    _, h, step, point = contacts(w, model, pair)
    lateral, e, load, _ = transfer(p, step, h, point, fps)
    before = centre(p)
    after = centre(q[:, :, :, 3])
    paired = e - dot((after - before)[:-1], lateral[:-1])
    active = shift & (load > 0.24)
    result.update(weight_n=active.sum(), balance_old=abs(e[active]).sum(), balance_new=abs(paired[active]).sum())
    return result


def evaluate(local, base, mesh, reference, out, report):
    model, pair, _ = assets(local, mesh)
    rows = []
    for k, (_, fps, _) in read(local / 'shadow57/index.json').items():
        if not (out / f'{k}.bin').exists():
            continue
        m = np.asarray(read(local / f'shadow57/meta/{k}.json'))
        w, q, r = [
            np.fromfile(path / f'{k}.bin', '<f4').reshape(len(m), 26, 3, 4).astype(float)
            for path in (base, out, reference)
        ]
        acc = Counter()
        for g in segments(m, w):
            if len(g) >= 3:
                acc.update(evaluate_segment(w[g], q[g], r[g], model, pair, fps))
        rows.append(dict(scene=k, **acc))
    with report.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    total = {k: sum(r[k] for r in rows) for k in rows[0] if k != 'scene'}
    for t in (total, *[r for r in rows if r['scene'] in ('aa3', 'd710')]):
        print(
            t.get('scene', 'all'),
            len(rows),
            'balance',
            t['weight_n'],
            *[round(t['balance_' + tag] * 100 / max(1, t['weight_n']), 3) for tag in ('old', 'new')],
        )
        for label in ('run', 'glide', 'turn'):
            print(
                label,
                *(
                    round(t[label + '_' + tag], 2)
                    for tag in [
                        'pairs',
                        'low',
                        'new_low',
                        'old',
                        'new',
                        'paired',
                        'fixed_low',
                        'released',
                        'added',
                        'quiet_lost',
                    ]
                ),
                'cm/s',
                *[
                    round(t[label + '_' + tag] * 100 / max(1, t[label + '_low']), 3)
                    for tag in ('old_sum', 'paired_sum')
                ],
            )
    for key in ('run', 'glide', 'turn'):
        for field in ('new', 'paired', 'paired_sum'):
            old = key + ('_old_sum' if field.endswith('sum') else '_old')
            d = np.array([r[key + '_' + field] - r[old] for r in rows])
            print(key, field, int(sum(d < -1.0e-6)), int(sum(d > 1.0e-6)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('local', 'base', 'mesh', 'reference', 'out', 'report'):
        parser.add_argument(name, type=Path)
    evaluate(**vars(parser.parse_args()))
