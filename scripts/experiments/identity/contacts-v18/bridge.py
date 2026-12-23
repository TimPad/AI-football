"""Evaluate short gaps after the handoff against the full-frame detections."""

import json
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from control import base, vid
from data18 import E
from evidence import rows

from aifootball.perception.frames import frame_time

episodes = json.load(open('preview.json'))


def crop(im, b):
    l, u, r, d = map(round, b)
    size = int(min(max(d - u, r - l) * 1.6, min(im.shape[:2])))
    x, y = (
        int(np.clip((l + r - size) / 2, 0, im.shape[1] - size)),
        int(np.clip((u + d - size) / 2, 0, im.shape[0] - size)),
    )
    cv2.rectangle(im, (l, u), (r, d), (255, 220, 25), 2)
    return cv2.resize(im[y : y + size, x : x + size], (150, 150))


def distance(a, b):
    x, y, r, d = a
    l, t, u, v = b
    return float(np.hypot((x + r - l - u) / 2, (y + d - t - v) / 2) / max(10, d - y))


def run():
    panels = []
    allchanges = []
    for game in 'sjmrh':
        ds = base(game)
        for ep in episodes:
            n = ep['no']
            if ep['id'][0] != game:
                continue
            e = E[n - 1]
            todo = [a for a in ep['trace'] if a['mode'] == 'gap' and a['old']]
            if not todo:
                continue
            t = float(rows[n - 1]['sec'])
            dt = ds.filter((pl.col('ts') - t).abs() <= 1.56)
            times = {round(ts - t, 6): (fid, ts) for ts, fid in dt.select('ts', 'frame_id').rows()}
            d = dt.filter(pl.col('track_id') == ep['dst']).sort('ts')
            poses = d.select('x1', 'y1', 'x2', 'y2').to_numpy()
            pts = d['ts'].to_numpy()
            cap = cv2.VideoCapture(str(vid(game)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(ep['id'].split('-')[1]) - 180, 0))
            assert cap.grab()
            offset = np.array([e['x'], e['y']] * 2)
            for a in todo:
                m = a['time']
                fid, ts = times[m]
                while frame_time(cap) < ts - 0.001:
                    assert cap.grab()
                assert abs(frame_time(cap) - ts) < 0.001, (n, fid, frame_time(cap), ts)
                ok, im = cap.retrieve()
                assert ok
                k = int(np.abs(pts - ts).argmin())
                mid = int(np.searchsorted(pts, ts))
                mask = a['mask_box']
                how = 'none'
                b = None
                if abs(pts[k] - ts) < 0.001:
                    how = 'source'
                    b = poses[k]
                elif (
                    0 < mid < len(pts)
                    and pts[mid] - pts[mid - 1] <= 0.32
                    and distance(poses[mid - 1], poses[mid]) < 1.6
                ):
                    p = (ts - pts[mid - 1]) / (pts[mid] - pts[mid - 1])
                    how = 'interpolate'
                    b = (1 - p) * poses[mid - 1] + p * poses[mid]
                elif mask is not None and abs(pts[k] - ts) < 0.32 and distance(poses[k], offset + mask) < 1.1:
                    how = 'mask'
                    b = offset + mask
                previous = [z for z in ep['trace'] if z['mode'] == 'B' and z['time'] < m][-1]
                near = round(distance(np.array(previous['proposed']) + offset, b), 2) if b is not None else -1
                if b is not None:
                    tile = crop(im.copy(), b)
                    cv2.putText(tile, f'{n} +{m:.2f}', (2, 17), 0, 0.55, (0, 0, 0), 3, 16)
                    cv2.putText(tile, f'{n} +{m:.2f}', (2, 17), 0, 0.55, (255, 255, 255), 1, 16)
                    panels.append(tile)
                allchanges.append(dict(no=n, time=m, method=how, distance=near, xy=None if b is None else b.tolist()))
            cap.release()
    print([(a['no'], a['time'], a['method'], a['distance']) for a in allchanges])
    Path('gap-candidates.json').write_text(json.dumps(allchanges))
    panels.extend([np.zeros((150, 150, 3), np.uint8)] * ((-len(panels)) % 7))
    cv2.imwrite('clips/gaps.jpg', np.vstack([np.hstack(panels[j : j + 7]) for j in range(0, len(panels), 7)]))


if __name__ == '__main__':
    run()
