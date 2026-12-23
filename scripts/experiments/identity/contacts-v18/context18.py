import json
from collections import Counter
from pathlib import Path

import polars as pl
from control import base
from data18 import E

data = json.load(open('features.json'))
facts = []
for k in 'sjmrh':
    df = base(k).select('track_id', 'ts', 'frame_id', 'team', 'role')
    roles = {b[0]: b[1:] for b in df.unique('track_id').rows()}
    for n, e in enumerate(E, 1):
        if e['id'][0] != k:
            continue
        t = df.filter(pl.col('frame_id') == int(e['id'].split('-')[1]))['ts'][0]
        win = df.filter((pl.col('ts') - t).abs() <= 3)
        for a in data:
            if a['n'] != n:
                continue
            info = {}
            for prefix, i in [('s', e['target']), ('d', a['j'])]:
                view = win.filter(pl.col('track_id') == i)
                time = (view['ts'] - t).to_numpy()
                info[prefix + 'role'] = Counter(view['role']).most_common(1)[0][0]
                info[prefix + 'team'] = Counter(view['team']).most_common(1)[0][0]
                info[prefix + 'pre'] = float(min(time))
                info[prefix + 'last'] = float(max(time))
                info[prefix + 'ahead'] = sum(float(-2 < t < -0.6) for t in time)
                info[prefix + 'late'] = sum(float(0.5 < t < 2) for t in time)
            facts.append(dict(n=n, j=a['j'], **info))
assert len(facts) == len(data)
Path('context.json').write_text(json.dumps(facts))
