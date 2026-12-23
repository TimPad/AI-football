"""PI-MOT equations (1)-(7) on frozen DINO observations, without the TBDQ detector/decoder."""

import json
from pathlib import Path

import numpy as np
from data18 import E, unit
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax


def obs(n):
    z = np.load(f'../contacts-v18/cache/v{n:03}.npz')
    vec = unit(z['features'].astype(float))
    return {(int(t), int(b)): v for (t, b), v in zip(z['index'], vec, strict=True)}


def overlap(x, y):
    lo = np.maximum(x[:, None, :2], y[None, :, :2])
    hi = np.minimum(x[:, None, 2:], y[None, :, 2:])
    inter = np.maximum(hi - lo, 0).prod(-1)
    union = (x[:, 2:] - x[:, :2]).prod(-1)[:, None] + (y[:, 2:] - y[:, :2]).prod(-1)[None] - inter
    outer = (np.maximum(x[:, None, 2:], y[None, :, 2:]) - np.minimum(x[:, None, :2], y[None, :, :2])).prod(-1)
    iou = inter / np.maximum(union, 1e-8)
    return iou, iou + union / np.maximum(outer, 1e-8) - 1


def ln(x):
    return unit(x - x.mean(axis=-1, keepdims=True))


def run(n, rev, sigma=0.35):
    e = E[n - 1]
    pool = {}
    vec = obs(n)
    seq = e['frames']
    states = [{} for _ in seq]
    next_id = 0
    for step, k in enumerate(reversed(range(len(seq))) if rev else range(len(seq))):
        pool = {i: t for i, t in pool.items() if step - t[3] <= 20}
        boxes = seq[k]['boxes']
        if not boxes:
            continue
        d = np.array([b[1:5] for b in boxes])
        emb = ln(np.stack([vec[k, b[0]] for b in boxes]))
        matched = set()
        if pool:
            ids = list(pool)
            old, vel, mem, last, tok = map(np.asarray, zip(*pool.values(), strict=True))
            gaps = step - last
            pred = old + np.minimum(gaps[:, None], 4) * vel
            iou, _ = overlap(pred, d)
            affinity = tok @ emb.T
            z = affinity * np.sqrt(emb.shape[1]) - (1 - iou) ** 2 / (2 * sigma**2)
            mutual = softmax(z, axis=1) * softmax(z, axis=0)
            c = mutual.sum(1, keepdims=True)
            vis = ln(tok + (mutual / np.maximum(c, 1e-15)) @ emb)
            query = ln(c * vis + (1 - c) * mem)
            memory = unit(0.3 * c * query + (1 - 0.3 * c) * mem)
            # Map the soft queries back to the supplied detections. No track labels in costs.
            pairs = linear_sum_assignment(-mutual)
            for i, j in zip(*pairs, strict=True):
                if mutual[i, j] < 0.14 or (affinity[i, j] < 0.60 and iou[i, j] < 0.15):
                    continue
                idx = ids[i]
                speed = 0.55 * vel[i] + 0.45 * (d[j] - old[i]) / gaps[i]
                speed = np.tile((speed[:2] + speed[2:]) * 0.5, 2)
                pool[idx] = (d[j], speed, memory[i], step, query[i])
                states[k][boxes[j][0]] = idx
                matched.add(j)
        for j, b in enumerate(boxes):
            if j in matched or b[5] <= 0.5:
                continue
            next_id += 1
            pool[next_id] = (d[j], np.zeros(4), emb[j], step, emb[j])
            states[k][b[0]] = next_id
        assert len(set(states[k].values())) == len(states[k])
    return states


if __name__ == '__main__':
    for n, e in enumerate(E, 1):
        for rev in (False, True):
            states = run(n, rev)
            Path(f'results/pi{"b" if rev else ""}{n}.json').write_text(json.dumps(dict(id=e['id'], states=states)))
    print('PI local passed', len(E))
