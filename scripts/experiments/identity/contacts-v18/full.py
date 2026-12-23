import json
from itertools import groupby
from pathlib import Path

import polars as pl
from control import base
from data18 import E

for game in 'sjmrh':
    df = (
        base(game)
        .filter(pl.col('track_id') >= 0)
        .select('frame_id', 'ts', 'track_id', 'x1', 'y1', 'x2', 'y2', 'conf')
        .sort('frame_id')
    )
    for n, e in enumerate(E, 1):
        if e['id'][0] != game:
            continue
        t = df.filter(pl.col('frame_id') == int(e['id'].split('-')[1]))['ts'][0]
        win = df.filter((pl.col('ts') - t).abs() <= 1.505)
        seq = []
        for frame, group in groupby(win.rows(), lambda a: a[0]):
            boxes = []
            for _, ts, b, l, u, r, d, c in group:
                x, y = e['x'], e['y']
                area = max(1, (r - l) * (d - u))
                l, u, r, d = max(l - x, 0), max(u - y, 0), min(e['w'], r - x), min(e['h'], d - y)
                if min(r - l, d - u) < 4 or (r - l) * (d - u) < 0.6 * area:
                    continue
                boxes.append([b, round(l, 2), round(u, 2), round(r, 2), round(d, 2), round(c, 4)])
            seq.append(dict(t=round(ts - t, 6), boxes=boxes))
        assert len(seq) > 10
        Path(f'cache/raw{n}.json').write_text(json.dumps(seq))
    print(game, len(seq), flush=True)
