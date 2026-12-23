"""Offline local reassociation. Detection IDs are only keys, never player identities."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def crossing_windows(track, ts, rows, selected, overlap, partner):
    """Four time intervals per event, two observations per side of a 2x2 assignment.

    Input is ordered by (original track, timestamp). Selected crop indices may be
    in video order. Intervals address embeddings sorted by the returned order.
    """
    if np.any(np.diff(track) < 0) or np.any((np.diff(ts) <= 0) & (np.diff(track) == 0)):
        raise ValueError('Unsorted observations')
    if not len(selected) or np.any(np.diff(np.sort(selected)) <= 0):
        raise ValueError('Expected unique crops')
    if np.any(rows <= 0) or np.any(track[rows - 1] != track[rows]):
        raise ValueError('Need two observations from the same track')
    order = np.argsort(selected)
    ix = selected[order]
    _, ordinal = np.unique(track, return_inverse=True)
    offsets = ordinal.astype(float) * (np.ptp(ts) + 10.0)
    clock = (offsets + ts)[ix]
    # The strongest overlap can precede or follow a missing detection.
    peak = rows.copy()
    for delta in range(-6, 6):
        candidate = np.clip(rows + delta, 0, len(track) - 1)
        near = np.minimum(abs(ts[candidate] - ts[rows - 1]), abs(ts[candidate] - ts[rows]))
        accept = (track[candidate] == track[rows]) & (near <= 0.23) & (overlap[candidate] > overlap[peak])
        peak = np.where(accept, candidate, peak)
    other = partner[peak]
    valid = (other >= 0) & (overlap[peak] > 0.04)
    other = np.where(valid, other, rows)
    before = ts[rows - 1]
    after = ts[rows]
    result = []
    for radius, margin in ((0.6, 0.0), (1.6, 0.15), (2.8, 0.4)):
        windows = []
        for anchor in (rows, other):

            def interval(start, end, anchor=anchor):
                return np.stack(
                    (
                        np.searchsorted(clock, offsets[anchor] + start - 1e-6),
                        np.searchsorted(clock, offsets[anchor] + end + 1e-6),
                    ),
                    axis=1,
                )

            windows.extend([interval(before - radius, before - margin), interval(after + margin, after + radius)])
        result.append(np.stack(windows, axis=1))
    return order, np.stack(result, axis=1).astype('int32'), np.where(valid, track[other], -1)


class IdentityMetric(nn.Module):
    """Learn a cross-track descriptor from the labeled matches only."""

    def __init__(self, width=632):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.Dropout(0.18),
            nn.Linear(width, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 96, bias=False),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def fit_metric(games, device, seed=91, steps=520):
    """Prototypical metric learning across labeled crops of distinct players in the same game."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = IdentityMetric().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.002)
    sampler = []
    for x, label, quality in games:
        usable = (label >= 0) & (quality > 0.45)
        pools = [np.flatnonzero(usable & (label == v)) for v in np.unique(label[usable])]
        pools = [p for p in pools if len(p) >= 24]
        if len(pools) < 2:
            raise ValueError('Need at least two labeled players per training game')
        sampler.append((torch.as_tensor(x, device=device, dtype=torch.float32), pools))
    if not sampler:
        raise ValueError('No training games')
    for step in range(steps):
        x, pools = sampler[step % len(sampler)]
        idx = np.stack([rng.choice(p, 16, replace=False) for p in pools])
        batch = x[torch.as_tensor(idx, device=device)].flatten(0, 1)
        z = model(batch).reshape(len(pools), 16, -1)
        # Disjoint support and query sets, including hard same-kit negatives.
        proto = F.normalize(z[:, :8].mean(1), dim=1)
        logits = z[:, 8:].flatten(0, 1) @ proto.T
        y = torch.arange(len(pools), device=device).repeat_interleave(8)
        loss = F.cross_entropy(12 * logits, y, label_smoothing=0.03)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def reassociate(views, valid):
    """Solve both permutations of a pair of tracklets in each temporal window.

    A and B have an incoming and outgoing descriptor. A valid exchange requires
    four actual tracklets. The weaker of the two improvements measures whether
    both sides of the putative exchange benefit.
    """
    a, b, c, d = views.unbind(dim=-2)

    def sim(u, v):
        return (u * v).sum(-1)

    straight_a, straight_b = sim(a, b), sim(c, d)
    cross_a, cross_b = sim(a, d), sim(c, b)
    diff_a, diff_b = cross_a - straight_a, cross_b - straight_b
    complete = valid.all(dim=-1)
    mutual = torch.where(complete, torch.minimum(diff_a, diff_b), 0.0)
    gain = torch.where(complete, (diff_a + diff_b) * 0.5, 0.0)
    swapped = complete & (gain > 0.0)
    return straight_a, straight_b, mutual, gain, swapped


@torch.inference_mode()
def trajectory_scores(model, vectors, source, device):
    # Crop coordinates are in sorted-track order, no label is needed here.
    x = torch.as_tensor(vectors, dtype=torch.float32, device=device)
    quality = torch.as_tensor(source['quality'], device=device)
    order = torch.as_tensor(source['order'], device=device)
    w = quality[order].clamp(0.05, 1).square()
    z = torch.cat([model(batch) for batch in x.split(4096)])
    descriptors = torch.cat((z, F.normalize(x[:, :512], dim=1)), dim=1)[order]

    def sums(v):
        return F.pad(v.cumsum(0, dtype=torch.float64), (0, 0, 1, 0))

    total = sums(descriptors * w[:, None])
    mass = sums(w[:, None])
    idx = torch.as_tensor(source['windows'], device=device, dtype=torch.long)
    reported = []
    for chunk in idx.split(2048):
        l, r = chunk.unbind(-1)
        support = (mass[r] - mass[l]).squeeze(-1).float()
        ok = (r > l) & (support > 0.025)
        desc = (total[r] - total[l]).float()
        short, long = desc.split([96, 512], dim=-1)
        metrics = []
        for item in (short, long):
            vectors0 = F.normalize(item, dim=-1)
            sa, sb, minimum, gain, swapped = reassociate(vectors0, ok)
            self_ok = ok[:, :, :2].all(dim=2)
            dist = torch.where(self_ok, 1 - sa, 0.0)
            metrics.extend([dist, minimum, gain, swapped.float()])
        metrics.extend([ok[:, :, :2].all(dim=2).float(), ok.all(dim=2).float(), support[:, :, :2].amin(2)])
        reported.append(torch.stack(metrics, dim=-1).cpu())
    return torch.cat(reported).numpy()


def crossing_inputs(raw, signal):
    visible = signal[:, :, 8]
    pair = signal[:, :, 9] * (raw['other'] >= 0)[:, None]
    count = visible.sum(1).clip(min=1)

    def avg(i):
        return (signal[:, :, i] * visible).sum(1) / count

    def both(i):
        return (signal[:, :, i] * pair).sum(1) / pair.sum(1).clip(min=1)

    appearance = avg(0)
    base = avg(4)
    mutual = both(1)
    agreement = both(3)
    margin = both(2)
    # Choose the assignment with greater total similarity including motion costs.
    motion = np.clip((raw['n_swap0.24'] + raw['n_swap0.65']) / 2, -1, 1)
    gain = (0.6 * margin + 0.4 * both(6) + 0.06 * motion) * (pair.sum(1) > 0)
    swap = (gain > 0) & (raw['other'] >= 0)
    chosen = np.where(swap, raw['other'], raw['ids'])
    x = np.column_stack(
        [
            appearance,
            base,
            mutual,
            agreement,
            margin,
            both(5),
            both(6),
            both(7),
            gain,
            visible.sum(1),
            pair.sum(1),
            np.log1p(signal[:, :, 10].sum(1)),
            signal[:, :, 0],
            signal[:, :, 4],
            raw['m_gap'].clip(max=3),
            raw['m_jump'].clip(max=2),
            raw['m_scale'],
            raw['m_min_conf'],
            raw['m0.5_velocity'].clip(max=4),
            raw['m0.5_residual'].clip(max=2),
            raw['m1.2_residual'].clip(max=2),
            motion,
            raw['n_peak'],
            raw['n_direct'],
            raw['n_two'],
            raw['a_contrast0.65'],
            raw['a_ratio0.65'].clip(max=3),
            raw['a_contrast1.6'],
            raw['a_jump'],
            raw['a_shirt0.65'],
            raw['a_head0.65'],
            raw['a_shins0.65'],
        ]
    )
    return x.astype('float32'), dict(
        appearance=appearance,
        base=base,
        mutual=mutual,
        gain=gain,
        agreement=agreement,
        chosen=chosen,
        visible=visible.sum(1),
        paired=pair.sum(1),
    )


def change_head(width):
    return nn.Sequential(
        nn.Linear(width, 64),
        nn.SiLU(),
        nn.Dropout(0.35),
        nn.Linear(64, 24),
        nn.SiLU(),
        nn.Dropout(0.2),
        nn.Linear(24, 1),
    )


def fit_change_head(parts, device, seed=91, steps=300):
    """Train a small change classifier on labeled changes and unlabeled background.

    Contact candidates and a guard band around every labeled change
    reduce the weight of incorrectly treated negatives. Output is a ranking score.
    """
    torch.manual_seed(seed)
    xx = []
    yy = []
    rng = np.random.default_rng(seed)
    for x, y, track, t in parts:
        pos = np.flatnonzero(y > 0)
        if not len(pos):
            continue
        allowed = y == 0
        for i in np.flatnonzero(y == 2):
            allowed &= (track != track[i]) | (np.abs(t - t[i]) > 1)
        if not allowed.any():
            continue
        bg = np.flatnonzero(allowed)
        neg = rng.choice(bg, min(len(bg), 14000), replace=False)
        ix = np.r_[pos, neg]
        xx.append(x[ix])
        yy.append(y[ix])
    if not xx:
        raise ValueError('Missing training transitions')
    X = torch.as_tensor(np.concatenate(xx), device=device)
    y = torch.as_tensor(np.concatenate(yy), device=device)
    mean = X.mean(0)
    std = X.std(0).clamp(min=0.03)
    X = ((X - mean) / std).clamp(-5, 5)
    net = change_head(X.shape[1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    p = torch.where(y > 0)[0]
    b = torch.where(y == 0)[0]
    for _ in range(steps):
        ix = torch.cat(
            (p[torch.randint(len(p), (64,), device=device)], b[torch.randint(len(b), (448,), device=device)])
        )
        logits = net(X[ix])[:, 0]
        loss = F.binary_cross_entropy_with_logits(logits, (y[ix] > 0).float(), weight=torch.where(y[ix] == 1, 0.4, 1.0))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return net.eval(), mean, std


@torch.inference_mode()
def predict_changes(head, x):
    net, mean, std = head
    z = torch.as_tensor(x, device=mean.device)
    return net(((z - mean) / std).clamp(-5, 5))[:, 0].sigmoid().cpu().numpy()


def shortlist(raw, output, previous, *, limit=12):
    """Select additional boundaries before applying any manual protection.

    Each channel has a separate limit. The mutual channel needs evidence on
    two time scales. Isolated discontinuities may yield a split but no link.
    """
    if limit < 0 or not np.array_equal(output['row'], raw['ix']):
        raise ValueError('Mismatched candidates or invalid limit')
    onset = np.asarray(output['score'])
    if not np.all(np.isfinite(onset)):
        raise ValueError('Nonfinite score')
    clean = (raw['m_edge'] > 4) & (raw['m_min_ht'] >= 50) & (raw['m_gap'] <= 3) & (output['visible'] >= 2)
    exchange = (
        (output['chosen'] != raw['ids'])
        & (output['paired'] >= 2)
        & (output['agreement'] >= 0.66)
        & (output['mutual'] > 0.035)
        & (output['gain'] > 0.06)
    )
    change = (output['appearance'] > 0.17) & (output['base'] > 0.085) & (onset > 0.55)
    consistent = (raw['a_contrast0.65'] > 0.08) | (raw['a_contrast1.6'] > 0.10) | (raw['m0.5_residual'] > 0.4)
    joint = onset - 0.25 * output['spread'] + 0.25 * output['appearance'] + 0.15 * output['base']
    bilateral = 0.45 * onset + output['gain'] + output['mutual'] + 0.1 * output['appearance']
    selected = []
    reserved = {}
    for id0, ts in previous:
        reserved.setdefault(int(id0), []).append(ts)
    for channel, score, valid in [
        ('exchange', bilateral, clean & exchange),
        ('change', joint, clean & change & consistent),
    ]:
        k = 0
        for j in np.argsort(-score, kind='stable'):
            if k >= limit:
                break
            if not valid[j]:
                continue
            who = int(raw['ids'][j])
            time = float(raw['ts'][j])
            if any(abs(time - t) <= 1 for t in reserved.get(who, ())):
                continue
            reserved.setdefault(who, []).append(time)
            selected.append(
                dict(
                    index=int(j),
                    track_id=who,
                    ts=time,
                    channel=channel,
                    score=float(score[j]),
                    continuation=int(output['chosen'][j]) if channel == 'exchange' else None,
                )
            )
            k += 1
    return selected
