"""Offline replay of the far-side ball measurement on one registered 1920×1080 clip.

Use native luma tiles and detector votes, without team or ownership labels.
See docs/ball-scale-review.md for the input layout and scope.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from aifootball.analytics.validation import BALL_DIAMETER_M
from aifootball.perception.ball import MAX_BALL_SPEED_MS, MIN_RUN_S

R = BALL_DIAMETER_M / 2
VOTE_FIELDS = ('index', 'model', 'w', 'x1', 'y1', 'x2', 'y2', 'conf')


def geometry(H, uv, radius=R):
    # H maps native pixels into court metres. Intersect the ray with z=R.
    A = np.linalg.inv(H)
    A /= A[:, 2:3, 2:3]
    Q = A.copy()
    Q[:, 0] -= 960 * Q[:, 2]
    Q[:, 1] -= 540 * Q[:, 2]
    a, b = Q[:, :, 0], Q[:, :, 1]
    aa = np.sum(a[:, :2] ** 2, axis=1)
    bb = np.sum(b[:, :2] ** 2, axis=1)
    ab = np.sum(a[:, :2] * b[:, :2], axis=1)
    x, y = a[:, 2], b[:, 2]
    # Least squares over the orthogonality and equal length constraints.
    denom = (x * x + y * y) ** 2
    f2 = np.divide(
        (bb - aa) * (x * x - y * y) - 4 * ab * x * y, denom, out=np.full(len(H), np.nan), where=denom > 1e-18
    )
    good = np.isfinite(f2) & (f2 > 0)
    f = np.sqrt(np.where(good, f2, 1.0))
    Q[:, :2, :] /= f[:, None, None]
    axes = Q[:, :, :2]
    size = np.linalg.norm(axes, axis=1)
    n = np.cross(axes[:, :, 0], axes[:, :, 1])
    v = n * size.mean(axis=1)[:, None] / np.linalg.norm(n, axis=1)[:, None]
    v[(v * Q[:, :, 2]).sum(axis=1) > 0] *= -1
    V = v * f[:, None]
    V[:, 2] = v[:, 2]
    V[:, :2] += V[:, 2:3] * [960, 540]
    A[:, :, 2] += radius * V
    S = np.linalg.inv(A)
    xyz = (S @ np.column_stack([uv, np.ones(len(uv))])[:, :, None])[:, :, 0]
    xy = xyz[:, :2] / xyz[:, 2:]
    height = -(v * Q[:, :, 2]).sum(axis=1) / np.sum(v * v, axis=1)
    # Optical scale at this range. Used for screening, not to determine ball height.
    diameter = BALL_DIAMETER_M * f * size.mean(axis=1) * abs(xyz[:, 2])
    return xy, good, f, height, diameter


def cluster(rows):
    boxes = sorted(rows, key=lambda a: float(a['conf']), reverse=True)

    def rect(b):
        return np.array([float(b[k]) for k in ('x1', 'y1', 'x2', 'y2')])

    def base(b):
        l, _, r, v = rect(b)
        return np.array([0.5 * (l + r), v])

    while boxes:
        q = boxes[0]
        radius = 0.4 * (float(q['y2']) - float(q['y1']))
        hits = [b for b in boxes if np.linalg.norm(base(q) - base(b)) < radius]
        boxes = [b for b in boxes if b not in hits]
        yield (
            np.median([rect(b) for b in hits], axis=0),
            float(q['conf']),
            len({(r['model'], r['w']) for r in hits}),
            len({r['model'] for r in hits}),
        )


def center(p):
    return np.array([(p['x1'] + p['x2']) / 2, (p['y1'] + p['y2']) / 2])


def zoom(r, votes):
    # Feed each detector a ball of at least the diameter of the largest native search disk.
    selected = [q for q in votes if 640 * 2 * r['rad'] >= 22 * q['w']]
    groups = [(box, n) for box, _, n, k in cluster(selected) if k >= 2 and n >= 4]
    if len(groups) != 1:
        return None
    box, n = groups[0]
    uv = (box[:2] + box[2:]) / 2
    wh = box[2:] - box[:2]
    size = wh.mean()
    if np.any(box[:2] <= 0) or np.any(box[2:] >= [1920, 1080]) or wh.min() <= 0:
        return None
    if np.linalg.norm(uv - center(r)) > r['rad']:
        return None
    return uv, size, n


T = np.arange(24) * np.pi / 12
NORMAL = np.array([np.cos(T), np.sin(T)], np.float32)


def ring(pics, center, radius, *, fixed=True):
    # At a known court scale, test the physical radius only. The optional
    # comparison mode also allows disks 20% smaller or larger.
    radii = [1] if fixed else [0.8, 1, 1.2]
    grid = np.array(np.meshgrid(np.linspace(-0.5, 0.5, 5), np.linspace(-0.5, 0.5, 5), radii), np.float32).reshape(3, -1)
    penalty = 0.08 * (grid[0] ** 2 + grid[1] ** 2) + 0.18 * abs(grid[2] - 1)
    # For each direction compare two samples on opposite sides of the putative rim.
    # Require consistent polarity and broad angular coverage. Shadows and lines can
    # produce strong edges but should not satisfy both sides of the circle.
    n, w, _ = pics.shape
    assert n * w < 32767
    gray = pics.reshape(-1, w)
    r = radius.astype(np.float32)[:, None, None]
    c = center.astype(np.float32).copy()
    c[:, 1] += np.arange(n) * w
    step = np.clip(0.24 * r, 1.35, 2.4)

    def sample(sign):
        maps = [
            c[:, j, None, None] + r * grid[j, :, None] + (r * grid[2, :, None] + sign * step) * NORMAL[j]
            for j in range(2)
        ]
        return (
            cv2.remap(gray, *(m.reshape(n, -1) for m in maps), cv2.INTER_LINEAR).reshape(n, -1, 24).astype(np.float32)
        )

    grad = sample(-1) - sample(1)
    signed = np.clip(grad / 24, -1, 1)
    sign = np.where(signed.sum(axis=2, keepdims=True) >= 0, np.float32(1), np.float32(-1))
    support = signed * sign
    sectors = (support.reshape(n, -1, 8, 3).mean(axis=-1) > 0.25).sum(axis=-1)
    q = support.mean(axis=2) - penalty
    k = np.argmax(q, axis=1)
    j = np.arange(n)
    out = center + radius[:, None] * grid[:2, k].T
    fit = radius * grid[2, k]
    quality = q[j, k]
    cnt = sectors[j, k]
    good = (quality >= 0.4) & (cnt >= 6) & (radius >= 3) & (radius <= 11)
    # A truncated disk can look like a small shifted one at the search boundary.
    truncated = (grid[2, k] < 1) & (np.abs(grid[:2, k]).max(axis=0) >= 0.5)
    return out, fit, quality, cnt, good & ~truncated


def edge_speeds(ts, xy):
    return np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(ts)


def ground(ts, xy, scale):
    # Conservative low-speed proxy for rolling. No comparisons with event labels.
    valid = (scale >= 0.5) & (scale <= 2.25)
    link = valid[:-1] & valid[1:] & (np.diff(ts) <= 0.170001) & (edge_speeds(ts, xy) < 5)
    groups = np.r_[0, np.cumsum(~link)]
    ends = np.r_[np.flatnonzero(~link), len(ts) - 1]
    starts = np.r_[0, ends[:-1] + 1]
    return valid & ((ts[ends] - ts[starts] >= MIN_RUN_S - 1e-6) & (ends - starts >= 4))[groups]


def bounded(ts, xy, new, mask):
    # Revert both adjusted endpoints of a new spike until all transitions are safe.
    use = mask.copy()
    while True:
        v = edge_speeds(ts, np.where(use[:, None], new, xy))
        bad = v > MAX_BALL_SPEED_MS + 1e-7
        drop = (np.r_[bad, False] | np.r_[False, bad]) & use
        if not drop.any():
            return use
        use[drop] = False


def measure(H, box, image, votes, *, fixed=True):
    """Return image evidence only. A court estimate cannot validate its own scale."""
    raw = (box[:2] + box[2:]) / 2
    wh = box[2:] - box[:2]
    result = dict(
        expected=None,
        zoom=None,
        ratio=None,
        sectors=0,
        quality=None,
        u=None,
        v=None,
        diameter=None,
        cx=None,
        cy=None,
        status='invalid',
    )
    if not np.isfinite(box).all() or wh.min() <= 0 or np.any(box[:2] <= 0) or np.any(box[2:] >= [1920, 1080]):
        return result
    if not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        return result
    with np.errstate(divide='ignore', invalid='ignore'):
        _, valid, _, ht, d = geometry(H[None], raw[None])
    if not valid[0] or not (ht[0] > 0.11 and 0 < d[0] < np.inf):
        return result
    result.update(expected=d[0], status='outside_scope')
    if not (3 <= d[0] / 2 <= 11 and wh.mean() / d[0] > 2.25):
        return result
    found = zoom(dict(zip(('x1', 'y1', 'x2', 'y2'), box, strict=True), rad=d[0] / 2), votes)
    if found is None:
        return result | dict(status='no_consensus')
    uv, size, _ = found
    _, ok, _, height, d2 = geometry(H[None], uv[None])
    ratio = size / d2[0]
    result.update(zoom=size, ratio=ratio, status='scale')
    if not (ok[0] and height[0] > 0.11 and 0.5 <= ratio <= 2.25):
        return result
    offset = raw.round() - image.shape[0] // 2
    centers, fit, quality, sectors, passed = ring(image[None], (uv - offset)[None], d2 / 2, fixed=fixed)
    centers += offset
    result.update(sectors=sectors[0], quality=quality[0], status='edge')
    if not passed[0]:
        return result
    xy, ok, *_ = geometry(H[None], centers)
    if not (ok[0] and np.isfinite(xy).all()):
        return result
    return result | dict(
        status='verified', u=centers[0, 0], v=centers[0, 1], diameter=2 * fit[0], cx=xy[0, 0], cy=xy[0, 1]
    )


def replay(ts, H, boxes, tiles, xy, repeat, votes, *, fixed=True):
    """Remeasure oversized detections and test the original and updated ground speeds."""
    n = len(ts)
    if n == 0 or ts.shape != (n,) or not np.isfinite(ts).all() or not (np.diff(ts) > 0).all():
        raise ValueError('Expected strictly increasing timestamps in seconds')
    if H.shape != (n, 3, 3) or boxes.shape != (n, 4) or xy.shape != (n, 2) or not np.isfinite(xy).all():
        raise ValueError('Expected one homography, box and reference position per frame')
    if (
        tiles.shape not in ((n, 48, 48), (n, 96, 96))
        or tiles.dtype != np.uint8
        or repeat.shape != (n,)
        or not np.isin(repeat, [0, 1]).all()
    ):
        raise ValueError('Expected centered uint8 luma tiles and repeat flags')
    if votes.ndim != 2 or votes.shape[1] != len(VOTE_FIELDS) or not np.isfinite(votes).all():
        raise ValueError('Expected finite detector votes')
    groups = defaultdict(list)
    for vote in votes:
        i, model, w, l, t, r, b, conf = vote
        if not (
            0 <= i < n
            and int(i) == i
            and model in (0, 1)
            and w in (192, 256, 320, 416, 512, 640)
            and l < r
            and t < b
            and 0.25 <= conf <= 1
        ):
            raise ValueError('Invalid detector vote')
        groups[int(i)].append(dict(zip(VOTE_FIELDS, vote, strict=True)))
    refined = xy.astype(float).copy()
    accepted = []
    results = []
    for i, t in enumerate(ts):
        p = measure(H[i], boxes[i], tiles[i], groups[i], fixed=fixed)
        if p['status'] == 'verified':
            if repeat[i]:
                p.update(status='repeat')
            else:
                accepted.append(i)
                refined[i] = p['cx'], p['cy']
        results.append(dict(ts=t, **p, use=False))
    rolling = np.zeros(n, bool)
    if len(accepted) >= 5:
        scale = np.array([results[i]['ratio'] for i in accepted])
        rolling[accepted] = ground(ts[accepted], xy[accepted], scale) & ground(ts[accepted], refined[accepted], scale)
    for row, use in zip(results, bounded(ts, xy, refined, rolling), strict=True):
        row['use'] = bool(use)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fit-radius', action='store_true', help='Also search 80% and 120% of the projected radius')
    args = parser.parse_args()
    with np.load(args.clip, allow_pickle=False) as clip:
        results = replay(
            *(clip[k] for k in ('ts', 'H', 'boxes', 'tiles', 'xy', 'repeat', 'votes')), fixed=not args.fit_radius
        )
    with args.output.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0].keys(), delimiter='\t')
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    main()
