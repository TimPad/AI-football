"""Second pass. Test whether the old box lost the mask before the new box appeared."""

import json
from pathlib import Path

import numpy as np
from data18 import E, box, result, unit, views
from visual import overlap


def marks(n):
    e = E[n - 1]
    z = result(n)
    f = e['frames']
    s = e['target']
    v = views(n)
    start = z['seed']
    pre = [k for k, a in enumerate(f) if -0.95 <= a['t'] <= -0.3 and box(a, s)]
    proto = unit(np.mean([v[k, s] for k in pre], axis=0)) if pre else v[start, s]
    old = [k for k, a in enumerate(f) if 0 <= a['t'] <= 1.05 and box(a, s)]
    vals = [z['forward'].get(str(k), {}).get(str(s), 0.0) for k in old]
    app = [float(v[k, s] @ proto) for k in old]
    partners = []
    for m, o in enumerate(E, 1):
        if n == m or e['id'][0] != o['id'][0] or s == o['target']:
            continue
        t = int(e['id'].split('-')[1]) - int(o['id'].split('-')[1])
        if abs(t) > 6:
            continue
        other = result(m)
        if not other['rank'] or not z['rank']:
            continue
        alt = other['rank'][0][0]
        if alt in (o['target'], z['rank'][0][0]):
            continue
        meet = max(
            [
                overlap(box(a, s), box(a, o['target']))
                for a in f
                if abs(a['t']) <= 0.55 and box(a, s) and box(a, o['target'])
            ]
            or [0]
        )
        if meet >= 0.18:
            partners.append((m, other['rank'][0][1]))
    out = dict(
        duo=max([v for _, v in partners], default=0),
        partners=[m for m, _ in partners],
        oldlast=vals[-1] if vals else 1,
        oldlow=min(vals, default=1),
        lost25=sum(x < 0.25 for x in vals),
        lost40=sum(x < 0.4 for x in vals),
        lost50=sum(x < 0.5 for x in vals),
        appearance_min=min(app, default=1),
        appearance_avg=float(np.mean(app)) if app else 1,
        history=len(pre),
        old_early=sum(x < 0.45 for x in vals[:4]),
        preoverlap=max([overlap(box(f[start], s), b) for b in f[start]['boxes'] if b[0] != s], default=0),
        prepure=sum(max([overlap(box(f[k], s), b) for b in f[k]['boxes'] if b[0] != s], default=0) < 0.3 for k in pre),
    )
    return out


if __name__ == '__main__':
    out = [marks(i) for i in range(1, len(E) + 1)]
    Path('signals.json').write_text(json.dumps(out))
    print([(n, e['partners']) for n, e in enumerate(out, 1) if e['partners']])
