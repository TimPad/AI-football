"""Directional ID decoder for frozen detections. Spatial priors from MOTIP2, not DEIM."""

import itertools

import numpy as np
import torch
from evidence import gold, rows
from pi_local import E, obs, overlap
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn.functional import cross_entropy, normalize

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def samples():
    rng = np.random.default_rng(1284)
    for n, e in enumerate(E, 1):
        seq = e['frames']
        vec = obs(n)
        src = e['target']
        target = gold.get(n, src if rows[n - 1]['video'] == 'f' and rows[n - 1]['status'] == 'review' else -1)
        scale = np.array([e['w'], e['h']] * 2)
        past = [k for k, f in enumerate(seq) if -1.25 <= f['t'] <= -0.16]
        histories = []
        for k in past:
            boxes = seq[k]['boxes']
            b = np.array([x[1:5] for x in boxes]).reshape(-1, 4) / scale
            key = [x[0] for x in boxes]
            if src not in key:
                continue
            si = key.index(src)
            _, giou = overlap(b, b)
            idx = [si] + [linear_sum_assignment(-(giou + rng.normal(0, 0.5, giou.shape)))[1][si] for _ in range(8)]
            histories.append((seq[k]['t'], b[idx], np.stack([vec[k, key[q]] for q in idx])))
        if not histories:
            continue
        for k, f in enumerate(seq):
            if not (0.12 <= f['t'] <= 1.05 and f['boxes']):
                continue
            boxes = f['boxes']
            key = [x[0] for x in boxes]
            b = np.array([x[1:5] for x in boxes]) / scale
            d = np.stack([vec[k, v] for v in key])
            y = key.index(target) if target in key else -1
            if y >= 0:
                _, g = overlap(b[y : y + 1], b)
                cx = np.c_[(b[:, :2] + b[:, 2:]) * 0.5, b[:, 2:] - b[:, :2]]
                cost = 2 * (1 - g[0]) + 5 * np.abs(cx - cx[y]).sum(1)
            else:
                cost = np.zeros(len(b))
            yield n, k, key, y, cost, histories, d, b, f['t']


def pack():
    eg = list(samples())
    N = len(eg)
    c = max(len(x[2]) for x in eg)
    l = max(len(x[5]) for x in eg)
    emb = np.zeros((N, 9, l, 384), np.float32)
    pos = np.zeros((N, 9, l, 4), np.float32)
    dt = np.zeros((N, l), np.float32)
    q = np.zeros((N, c, 384), np.float32)
    b = np.zeros((N, c, 4), np.float32)
    cost = np.zeros((N, c), np.float32)
    meta = []
    for i, (n, k, key, y, z, h, d, bb, t) in enumerate(eg):
        hlen = len(h)
        emb[i, :, :hlen] = np.stack([v for _, _, v in h], 1)
        pos[i, :, :hlen] = np.stack([r for _, r, _ in h], 1)
        dt[i, :hlen] = [t - a for a, _, _ in h]
        q[i, : len(key)] = d
        b[i, : len(key)] = bb
        cost[i, : len(key)] = z
        meta.append((n, k, key, y, E[n - 1]['id'][0]))
    return meta, tuple(torch.from_numpy(x) for x in [emb, pos, dt, q, b, cost])


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.appear = nn.Linear(384, 32, bias=False)
        self.anchor = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 32))
        self.logit = nn.Sequential(nn.Linear(9, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, h, p, t, q, b):
        # Spatial Anchor on every historical token and query.
        key = normalize(self.appear(h) + 0.28 * self.anchor(p), dim=-1)
        query = normalize(self.appear(q) + 0.28 * self.anchor(b), dim=-1)
        dist = (b[:, :, None] - p[:, None]).abs()
        sim = q @ h.transpose(1, 2)
        att = query @ key.transpose(1, 2)
        weights = (3 * att - 1.6 * t[:, None]).masked_fill(t[:, None] == 0, -1e5).softmax(-1)
        weighted = lambda x: (x * weights).sum(-1)
        feats = torch.stack(
            [
                weighted(sim),
                weighted(att),
                sim.max(-1).values,
                att.max(-1).values,
                weighted(dist.sum(-1)),
                weighted(dist[..., 0] + dist[..., 2]),
                weighted(dist[..., 1] + dist[..., 3]),
                weighted(dist.sum(-1) / t[:, None].clamp_min(0.1)),
                weighted(t[:, None]),
            ],
            -1,
        )
        return (self.logit(feats).squeeze(-1) + 10 * weighted(sim) + 2 * weighted(att)).masked_fill(
            b.sum(-1) == 0, -1e5
        )


def fit(x, y, train, test, seed):
    torch.manual_seed(seed)
    net = Decoder()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    h, p, t, q, b, cost = x
    for epoch in range(12):
        order = train[torch.randperm(len(train))]
        for idx in order.split(96):
            a = torch.randint(0, 9, (len(idx),))
            logits = net(h[idx, a], p[idx, a], t[idx], q[idx], b[idx])
            loss = cross_entropy(logits, y[idx]) + (logits.softmax(-1) * cost[idx]).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    with torch.no_grad():
        return net(h[test, 0], p[test, 0], t[test], q[test], b[test]).softmax(-1).numpy()


if __name__ == '__main__':
    meta, x = pack()
    y = torch.tensor([v[3] for v in meta])
    g = np.array([v[4] for v in meta])
    print('observations', len(y), 'labelled', sum((y >= 0).tolist()))
    for num in (1, 2):
        for exc in itertools.combinations('sjmrh', num):
            mask = np.isin(g, exc)
            train = torch.tensor(np.flatnonzero(~mask & (y.numpy() >= 0)))
            test = torch.tensor(np.flatnonzero(mask))
            assert not set(g[train]) & set(g[test])
            out = np.mean([fit(x, y, train, test, seed) for seed in (310, 769, 1452)], 0)
            rows_out = []
            for i, prob in zip(test.tolist(), out, strict=True):
                n, k, key, _, _ = meta[i]
                rows_out.extend((n, k, v, float(prob[j])) for j, v in enumerate(key))
            np.save('results/mot' + ''.join(exc) + '.npy', np.array(rows_out))
            print(''.join(exc), len(train), len(test), len(rows_out), flush=True)
