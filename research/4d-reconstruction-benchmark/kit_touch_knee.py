"""Paired knee damping with bounds on scene and pooled acceleration tails."""

import numpy as np
from kit_arc_knee import ease
from kit_motion import norm, read, segments


def values(q, groups, fps, order):
    part = [norm(np.diff(q[g][:, :, :, 3][:, [2, 6]], n=order, axis=0)).ravel() for g in groups if len(g) > order]
    return np.concatenate(part) * fps**order if part else np.empty(0)


def thresholds(local, base, index):
    acceleration = []
    for k, item in index.items():
        m = np.asarray(read(local / f'shadow57/meta/{k}.json'))
        w = np.fromfile(base / f'{k}.bin', '<f4').reshape(len(m), 26, 3, 4).astype(float)
        acceleration.append(values(w, list(segments(m, w)), item[1], 2))
    return np.percentile(np.concatenate(acceleration), [90, 95, 99])


def dynamics(q, groups, fps, limits=()):
    scores = []
    for order in (2, 3):
        v = values(q, groups, fps, order)
        if order == 2:
            counts = [np.count_nonzero(v > limit) for limit in limits]
        if len(v):
            scores.extend([*np.percentile(v, [50, 90, 95, 99]), np.sqrt(np.mean(v**2))])
        else:
            scores.extend([0.0] * 5)
    return np.array(scores + counts)


def recover(m, previous, w, ball, cam, fps, model, pair, limits):
    """Retain unaffected players and choose one damping profile per leg and continuous segment."""
    groups = list(segments(m, w))
    ref = dynamics(w, groups, fps, limits)
    if ref[0] <= dynamics(previous, groups, fps)[0]:
        return w
    bank = [w]
    for profile in [
        (4.5, 12, 2.4, 3, 1),
        (8, 4, 15, 4, 1),
        (10, 0, 0, 10, 1),
        (8, 12, 16, 9, 1),
        (4, 16, 6, 6, 0.4),
        (6, 2, 7, 9, 0.65),
        (5, 14, 7, 4, 0.78),
        (3, 12, 2, 1.4, 0.62),
    ]:
        q = ease(m, w, ball, cam, fps, model, pair, profile=profile).astype('f').astype(float)
        bank.append(q)

    def rate(q):
        change = (dynamics(q, groups, fps, limits) - ref) / ref.clip(1.0e-6)
        weights = np.array([0.22, 0.04, 0.16, 0.03, 0.05, 0.10, 0.04, 0.2, 0.04, 0.12])
        return change[:10] @ weights + change[10:].sum() * 0.016 + np.maximum(0.0, change).sum() * 5, change

    best = w
    best_loss = 0.0
    for seed in sorted(bank, key=lambda q: rate(q)[0])[:3] + [w]:
        work = seed.copy()
        loss = rate(work)[0]
        for _ in range(2):
            for g in sorted(groups, key=len, reverse=True):
                if len(g) < 5:
                    continue
                for leg in [slice(0, 4), slice(4, 8)]:
                    choice = work[g, leg]
                    for q in bank:
                        work[g, leg] = q[g, leg]
                        score, delta = rate(work)
                        if score < loss:
                            choice = q[g, leg]
                            loss = score
                    work[g, leg] = choice
            loss, delta = rate(work)
            if loss < best_loss and delta.max() <= 0 and delta[0] < 0:
                best_loss = loss
                best = work.copy()
    return best
