"""Motion, kit colour and independent tracklet matching on the fixed image crops."""

import json
import time
from pathlib import Path

import cv2
import numpy as np
from data18 import E, box, crop, path, result, unit, views
from scipy.optimize import linear_sum_assignment


def overlap(a, b):
    x, y, r, d = a[1:5]
    u, v, w, h = b[1:5]
    inter = max(0, min(r, w) - max(x, u)) * max(0, min(d, h) - max(y, v))
    return inter / min((r - x) * (d - y), (w - u) * (h - v))


def colour(img, b):
    im = cv2.cvtColor(cv2.resize(crop(img, b), (36, 72)), cv2.COLOR_BGR2LAB)
    parts = []
    for a, c in [(8, 34), (34, 54), (54, 71)]:
        h = cv2.calcHist([im[a:c, 7:29]], [0, 1, 2], None, [6, 9, 9], [0, 256, 0, 256, 0, 256])
        parts.append(np.sqrt(h.ravel() / h.sum()))
    return unit(np.hstack(parts))


def flow(seq, gray, i, seed):
    b = box(seq[seed], i)
    m = np.zeros_like(gray[seed])
    x, y, r, d = map(round, b[1:5])
    m[y:d, x:r] = 255
    p = cv2.goodFeaturesToTrack(gray[seed], 70, 0.002, max(2, (d - y) // 28), mask=m)
    if p is None:
        return {}
    opts = dict(winSize=(17, 17), maxLevel=3, criteria=(3, 20, 0.02))
    origin = len(p)
    scores = {}
    for k in range(seed + 1, len(seq)):
        if len(p) < 2:
            break
        q, flag, _ = cv2.calcOpticalFlowPyrLK(gray[k - 1], gray[k], p, None, **opts)
        prev, ok, _ = cv2.calcOpticalFlowPyrLK(gray[k], gray[k - 1], q, None, **opts)
        p = q[(flag[:, 0] > 0) & (ok[:, 0] > 0) & (np.linalg.norm(prev - p, axis=2).ravel() < 2.5)]
        if 0.1 <= seq[k]['t'] <= 1.10:
            for b in seq[k]['boxes']:
                x, y, r, d = b[1:5]
                hit = ((p[:, 0, 0] >= x) & (p[:, 0, 0] < r) & (p[:, 0, 1] >= y) & (p[:, 0, 1] < d)).sum()
                scores.setdefault(b[0], []).append(float(hit / np.sqrt(origin * max(len(p), 1))))
    return {i: float(np.mean(sorted(v)[-6:])) * min(len(v) / 4, 1) for i, v in scores.items()}


def pos(b):
    l, t, r, d = b[1:5]
    return np.array([0.5 * (l + r), 0.5 * (t + d), d - t])


def generate(n):
    e = E[n - 1]
    f = e['frames']
    src = e['target']
    z = result(n)
    start = z['seed']
    din = views(n)
    shirt = {}
    quality = {}
    gray = []
    for k, a in enumerate(f):
        im = cv2.imread(path(n, k))
        gray.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        for b in a['boxes']:
            i = b[0]
            shirt[k, i] = colour(im, b)
            quality[k, i] = b[-1] - 0.65 * max((overlap(b, h) for h in a['boxes'] if h[0] != i), default=0)

    def side(pre):
        out = {}
        for k, a in enumerate(f):
            if (a['t'] < 0) != pre or abs(a['t']) < 0.095 or abs(a['t']) > 1.3:
                continue
            for b in a['boxes']:
                out.setdefault(b[0], []).append((k, b))
        return out

    left, right = side(True), side(False)
    scores = {'flow': flow(f, gray, src, start)}
    if src not in left or not right:
        return scores

    def describe(rows, pre):
        app = []
        clr = []
        geo = []
        last = []
        for i, ls in rows.items():
            best = sorted(ls, key=lambda r: quality[r[0], i] - 0.25 * abs(abs(f[r[0]]['t']) - 0.72), reverse=True)[:4]
            app.append(unit(np.mean([din[k, i] for k, b in best], 0)))
            clr.append(unit(np.mean([shirt[k, i] for k, b in best], 0)))
            times = np.array([f[k]['t'] for k, b in best])
            xy = np.array([pos(b) for k, b in best])
            vel = (times - times.mean()) @ xy / (((times - times.mean()) ** 2).sum() + 0.07)
            geo.append(xy.mean(0) - vel * times.mean())
            last.append(xy.mean(0))
        return np.stack(app), np.stack(clr), np.stack(geo), np.stack(last)

    aa, ac, ag, al = describe(left, True)
    ba, bc, bg, bl = describe(right, False)
    i = list(left).index(src)
    scale = np.maximum(35, (al[:, None, 2] + bl[None, :, 2]) / 2)
    geo = np.exp(-np.linalg.norm(ag[:, None, :] - bg[None, :, :], axis=-1) / scale)
    posi = np.exp(-np.linalg.norm(al[:, None, :] - bl[None, :, :], axis=-1) / (2 * scale))
    vis = aa @ ba.T
    clr = ac @ bc.T
    mix = 0.46 * vis + 0.25 * clr + 0.18 * geo + 0.11 * posi
    for key, cost in [('jersey', clr), ('dino', vis), ('velocity', geo), ('proximity', posi), ('multi', mix)]:
        scores[key] = {j: float(s) for j, s in zip(right, cost[i], strict=True)}
        if key in ['dino', 'multi']:
            rr, cc = linear_sum_assignment(cost, maximize=True)
            scores[key + '_joint'] = {list(right)[c]: float(cost[r, c]) for r, c in zip(rr, cc, strict=True) if r == i}
    # Dynamic programming over detections with up to 3 missing frames.
    for mask_weight in (0.0, 0.35):
        vals = {(start, src): 0.0}
        for k in range(start + 1, len(f)):
            for b in f[k]['boxes']:
                j = b[0]
                obs = (
                    0.45 * float(din[start, src] @ din[k, j])
                    + 0.25 * float(shirt[start, src] @ shirt[k, j])
                    + 0.10 * b[5]
                )
                obs += mask_weight * z['forward'].get(str(k), {}).get(str(j), 0.0)
                best = -1e9
                for p in range(max(start, k - 4), k):
                    for old in f[p]['boxes']:
                        a = old[0]
                        if (p, a) not in vals:
                            continue
                        dist = np.linalg.norm(pos(old) - pos(b)) / max(32, b[4] - b[2])
                        val = (
                            vals[p, a]
                            + obs
                            - 0.55
                            - 0.35 * min(2, dist)
                            + 0.35 * float(din[k, j] @ din[p, a])
                            - 0.18 * (k - p - 1)
                        )
                        best = max(best, val)
                if best > -1e8:
                    vals[k, j] = best
        out = {}
        for (k, j), val in vals.items():
            if 0.22 <= f[k]['t'] <= 1.05:
                out.setdefault(j, []).append(val / max(1, k - start))
        scores['path_sam' if mask_weight else 'path'] = {
            j: float(np.mean(sorted(vals)[-4:])) * min(1, len(vals) / 3) for j, vals in out.items()
        }
    return scores


if __name__ == '__main__':
    start = time.time()
    for n in range(1, len(E) + 1):
        p = Path(f'cache/visual{n}.json')
        if not p.exists():
            p.write_text(json.dumps(generate(n), allow_nan=False))
        if n % 10 == 0 or n == 151:
            print(n, round(time.time() - start, 1), flush=True)
