"""Visual evidence for bounded track exchanges, sampled at the detector's frame timestamps."""

import cv2
import numpy as np
import polars as pl

from aifootball.perception.frames import frame_time


def describe(image, x):
    left, t, r, d = np.maximum(0, np.rint(x).astype(int))
    if min(r, image.shape[1]) <= left or min(d, image.shape[0]) <= t:
        raise ValueError('Empty player box in contact window')
    patch = cv2.resize(image[t:d, left:r], (24, 56), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    a = lab.astype(int)
    idx = (a[:, :, 0] // 32) * 49 + np.clip((a[:, :, 1] - 72) // 16, 0, 6) * 7 + np.clip((a[:, :, 2] - 72) // 16, 0, 6)
    hist = []
    for lo, hi in [(1, 11), (11, 27), (27, 40), (40, 53)]:
        reg = idx[lo:hi, 6:18]
        hist.append(np.sqrt(np.bincount(reg.ravel(), minlength=392) / reg.size))
    return np.array(hist), patch


def appearance(a, h, src, dst):
    """Compare four body regions against pre-contact templates, penalising overlapping boxes."""
    t, frames, track, left, top, r, b, conf = a.T
    x = (left + r) / 2
    y = (top + b) / 2
    heights = b - top
    si = np.where(track == src)[0]
    di = np.where(track == dst)[0]
    _, ii, jj = np.intersect1d(frames[si], frames[di], return_indices=True)
    s = si[ii]
    d = di[jj]
    gap = np.hypot(x[s] - x[d], y[s] - y[d]) / np.mean([heights[s], heights[d]], axis=0)
    cost = np.zeros(len(t))
    cost[s] = cost[d] = np.maximum(0, 0.45 - gap) * 1.5

    def ix(arr, lo, hi):
        return arr[(t[arr] >= lo) & (t[arr] < hi)]

    def anchor(arr, lo, hi):
        q = ix(arr, lo, hi)
        if not len(q):
            return np.zeros(h.shape[1:])
        v = conf[q] - cost[q]
        chosen = q[np.argsort(-v)[: max(5, int(0.65 * len(q)))]]
        return normalize(np.mean(h[chosen], axis=0))

    def sim(u):
        return np.sum(h * u, axis=2) @ np.array([0.14, 0.42, 0.33, 0.11])

    early = ix(si, -4.1, -1.6)
    before = ix(si, -1.65, -0.42)
    pre_d = ix(di, -1.65, -0.42)
    first = anchor(si, -1.65, -0.42)
    second = anchor(di, -1.65, -0.42)
    srcfit = sim(first)
    dstfit = sim(second)
    oldfit = sim(anchor(si, -4.1, -1.6))

    def avg(v, q):
        return float(np.mean(v[q])) if len(q) else -1.0

    z = dict(
        npre=len(before),
        nearly=len(early),
        ndpre=len(pre_d),
        closest=float(np.min(gap[(t[s] >= -0.8) & (t[s] < 0.6)], initial=10.0)),
        s_end=float(t[si][-1]),
        d_end=float(t[di][-1]),
        d_start=float(t[di][0]),
        ds=len(ix(si, -1, -0.15)),
        retnew=avg(oldfit, ix(di, 0.05, 0.85)),
        retbad=avg(oldfit, ix(si, 0, 0.4)),
    )
    score = srcfit - dstfit
    windows = []
    for lo, hi in [
        (0, 0.25),
        (0.1, 0.45),
        (0.3, 0.7),
        (0.5, 0.96),
        (0.8, 1.35),
        (1, 1.6),
        (1.2, 1.92),
        (1.5, 2.1),
        (2, 2.6),
    ]:
        u = ix(si, lo, hi)
        v = ix(di, lo, hi)
        q = (t[s] >= lo) & (t[s] < hi)
        stats = dict(
            both=int(q.sum()),
            old=avg(srcfit, u),
            new=avg(srcfit, v),
            second=avg(dstfit, u),
            swap=avg(score, v) - avg(score, u),
        )
        windows.append(stats)
    return dict(**z, w=windows)


def colour_run(obs, patch, src, dst):
    t, _, k, left, top, r, b, _ = obs.T
    u = np.flatnonzero(k == src)
    v = np.flatnonzero(k == dst)
    tt, i, j = np.intersect1d(t[u], t[v], return_indices=True)
    a = u[i]
    d = v[j]
    out = {
        'score': 0.0,
        'duration': 0.0,
        'frames': 0,
        'strength': 0.0,
        'start': 0.0,
        'end': 0.0,
        'reset': 0.0,
        'recovery': 0.0,
    }
    if len(tt) < 3:
        return out
    bgr = patch[:, 9:25, 7:17]
    lab = cv2.cvtColor(bgr.reshape(-1, 10, 3), cv2.COLOR_BGR2LAB).reshape(bgr.shape).astype(float)
    vec = np.median(lab, axis=(1, 2))
    # Estimate kit contrast on early observations with the least pair overlap.
    sep = np.hypot((left[a] + r[a] - left[d] - r[d]) / 2, (top[a] + b[a] - top[d] - b[d]) / 2) / np.maximum(
        1, (b[a] - top[a] + b[d] - top[d]) / 2
    )
    pre = np.flatnonzero((tt >= -2.2) & (tt < -0.45))
    if len(pre) < 3:
        return out
    keep = pre[np.argsort(-sep[pre])[: max(3, len(pre) // 2)]]
    one, two = np.median(vec[a[keep]], axis=0), np.median(vec[d[keep]], axis=0)
    diff = one - two
    power = float(np.linalg.norm(diff))
    if power < 1:
        return out
    distance = (vec - (one + two) * 0.5) @ diff / (power * power)
    swap = np.minimum(distance[d], -distance[a])
    good = np.flatnonzero((tt >= -0.05) & (tt <= 1.7) & (swap > 0.08))
    if not len(good):
        return out
    # A weak shirt observation can interrupt a reciprocal run. Never bridge missing time
    # or contradicting evidence on both people. Require strong support at both ends.
    breaks = []
    for pos, (p, q) in enumerate(zip(good[:-1], good[1:], strict=True)):
        jump = tt[q] - tt[p]
        sustained = np.all(distance[d[p : q + 1]] > 0.20)
        if (
            jump > 0.55
            or np.max(np.diff(tt[p : q + 1])) > 0.14
            or (q > p + 1 and not (sustained or (q == p + 2 and swap[p + 1] > -0.08)))
        ):
            breaks.append(pos + 1)
    groups = np.split(good, breaks)
    ix = max(groups, key=lambda g: (float(tt[g[-1]] - tt[g[0]]), float(swap[g].mean())))
    s, e = tt[ix[0]], tt[ix[-1]]
    span = np.arange(ix[0], ix[-1] + 1)

    def stability(idx, sign):
        q = idx[(t[idx] > e + 0.18) & (t[idx] <= e + 1.0)]
        return float(np.mean(sign * distance[q] > 0.05)) if len(q) >= 3 else 0.0

    return dict(
        score=round(float(swap[ix].mean()), 4),
        strength=round(power, 3),
        duration=round(float(e - s), 4),
        frames=len(ix),
        sampled=len(span),
        continuous=float(np.mean(distance[d[span]] > 0.20)),
        start=round(float(s), 4),
        end=round(float(e), 4),
        reset=stability(u, 1),
        recovery=stability(v, -1),
    )


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


# Dense sampling at the exchange, sparse context on either side.
_OFFSETS = np.r_[np.arange(-4.0, -1.6, 0.2), np.arange(-1.6, 1.81, 0.025), np.arange(1.9, 3.41, 0.15)]


def sample(cap: cv2.VideoCapture, tracks: pl.DataFrame, centre: float, ids: set[int]):
    """Decode one window. Round histograms as in the original float16 feature cache."""
    rows = tracks.filter((pl.col('ts') - centre).abs() <= 4.2, pl.col('track_id').is_in(sorted(ids)))
    if rows.is_empty():
        raise ValueError(f'No contact observations near {centre}')
    keys = rows.select('frame_id', 'ts').unique().sort('ts').to_numpy()
    indices = np.unique(np.abs(keys[:, 1, None] - centre - _OFFSETS).argmin(axis=0))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(keys[0, 0]) - 110, 0))
    if not cap.grab():
        raise OSError(f'Cannot seek near {centre}')
    observations, histograms, patches = [], [], []
    for frame, ts in keys[indices]:
        while frame_time(cap) < ts - 0.0005:
            if not cap.grab():
                raise OSError(f'Video ends before {ts}')
        if abs(frame_time(cap) - ts) > 0.0005:
            continue
        ok, image = cap.retrieve()
        if not ok:
            raise OSError(f'Cannot decode frame {frame}')
        records = rows.filter(pl.col('frame_id') == frame).select('track_id', 'x1', 'y1', 'x2', 'y2', 'conf')
        for row in records.iter_rows():
            hist, patch = describe(image, row[1:5])
            observations.append([ts - centre, frame, *row])
            histograms.append(hist)
            patches.append(patch)
    if not observations:
        raise ValueError(f'No video timestamps match the tracks near {centre}')
    return np.array(observations), np.array(histograms, dtype=np.float16).astype(np.float32), np.array(patches)


def arrivals(rows, starts, src, dst):
    """Nearby track starts after the candidate disappears, measured in player heights."""
    candidate = rows[rows[:, 0] == dst]
    if not len(candidate):
        return []
    end = candidate[-1]
    height = max(1, end[5] - end[3])
    selected = starts[
        (starts[:, 1] > end[1] - 0.01) & (starts[:, 1] < end[1] + 0.16) & (starts[:, 0] != dst) & (starts[:, 0] != src)
    ]
    hits = []
    for row in selected:
        dist = np.linalg.norm((row[2:4] + row[4:6] - end[2:4] - end[4:6]) * 0.5) / height
        if dist <= 1.1 and 0.45 < (row[5] - row[3]) / height < 1.8:
            hits.append((int(row[0]), round(float(dist), 3)))
    return hits
