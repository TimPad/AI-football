"""Re-associate fixed boxes; never use their IDs for a tracker's matching cost."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from data18 import E, views
from ultralytics.engine.results import Boxes
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.utils import ROOT, YAML, IterableSimpleNamespace

conf = {k: YAML.load(ROOT / 'cfg' / 'trackers' / f'{k}.yaml') for k in TRACKER_MAP}


def step(seq, ds, fs, kind, reverse, visual, soft):
    options = conf[kind].copy()
    options.update(device='cpu', gmc_method='none', with_reid=visual)
    if soft:
        options.update(track_high_thresh=0.35, new_track_thresh=0.4, match_thresh=0.9, fuse_score=False)
        if kind == 'tracktrack':
            options.update(iou_weight=0.35, reid_weight=0.65)
    track = TRACKER_MAP[kind](IterableSimpleNamespace(**options))
    states = [{} for _ in ds]
    for i in reversed(range(len(seq))) if reverse else range(len(seq)):
        arr = track.update(ds[i], feats=fs[i].copy() if visual else None)
        for row in arr:
            j = int(row[-1])
            assert 0 <= j < len(seq[i]['boxes'])
            bid = seq[i]['boxes'][j][0]
            assert bid not in states[i] and int(row[4]) not in states[i].values()
            states[i][bid] = int(row[4])
    return states


def run(n, rate):
    e = E[n - 1]
    if rate == 'raw':
        seq = json.loads(Path(f'cache/raw{n}.json').read_text())
        vec = {}
    else:
        seq = e['frames']
        vec = views(n)
    ds = []
    fs = []
    for k, a in enumerate(seq):
        ds.append(Boxes(np.array([[*b[1:6], 0] for b in a['boxes']], np.float32).reshape(-1, 6), (e['h'], e['w'])))
        fs.append(np.asarray([vec[k, b[0]] for b in a['boxes']]) if vec else None)
    output = {}
    for kind in conf:
        for visual in [False, True] if vec and kind in ('deepocsort', 'botsort', 'tracktrack') else [False]:
            for soft in [False, True] if vec else [False]:
                for reverse in [False, True]:
                    name = kind + ('_dino' if visual else '') + ('_loose' if soft else '') + ('_rev' if reverse else '')
                    output[name] = step(seq, ds, fs, kind, reverse, visual, soft)
    return output


if __name__ == '__main__':
    rate = sys.argv[1]
    start = time.time()
    for n in range(int(sys.argv[2]), 152, int(sys.argv[3])):
        file = Path(f'cache/{rate}{n}.tracks')
        if file.exists():
            continue
        out = run(n, rate)
        file.write_text(json.dumps(out, separators=(',', ':')))
        if n < 6 or n % 5 == 0:
            print(n, rate, len(out), round(time.time() - start, 1), flush=True)
