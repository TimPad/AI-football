"""Проекция центра мяча и проверка его контура на кадрах 1920 × 1080."""

import cv2
import numpy as np

from aifootball.analytics.validation import BALL_DIAMETER_M
from aifootball.perception.ball import MAX_BALL_SPEED_MS, MIN_RUN_S

R = BALL_DIAMETER_M / 2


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


T = np.arange(24) * np.pi / 12
NORMAL = np.array([np.cos(T), np.sin(T)], np.float32)


def ring(pics, center, radius, *, fixed=True, with_polarity=False, paired_luma=None):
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
    r = radius.astype(np.float32)[:, None, None]
    c = center.astype(np.float32).copy()
    c[:, 1] += np.arange(n) * w
    step = np.clip(0.24 * r, 1.35, 2.4)

    def sample(gray, sign):
        maps = [
            c[:, j, None, None] + r * grid[j, :, None] + (r * grid[2, :, None] + sign * step) * NORMAL[j]
            for j in range(2)
        ]
        return (
            cv2.remap(gray, *(m.reshape(n, -1) for m in maps), cv2.INTER_LINEAR).reshape(n, -1, 24).astype(np.float32)
        )

    def scores(channel):
        gray = channel.reshape(-1, w)
        grad = sample(gray, -1) - sample(gray, 1)
        signed = np.clip(grad / 24, -1, 1)
        sign = np.where(signed.sum(axis=2, keepdims=True) >= 0, np.float32(1), np.float32(-1))
        support = signed * sign
        sectors = (support.reshape(n, -1, 8, 3).mean(axis=-1) > 0.25).sum(axis=-1)
        q = support.mean(axis=2) - penalty
        return q, sectors, sign

    q, sectors, sign = scores(pics)
    if paired_luma is not None:
        # The two measurements must support the very same disk, including
        # its centre. Never combine independent maxima on a shoe and a ball.
        other, coverage, _ = scores(paired_luma)
        sectors = np.minimum(sectors, coverage)
        q = np.where((other >= 0.4) & (sectors >= 6), q, -np.inf)
    k = np.argmax(q, axis=1)
    j = np.arange(n)
    out = center + radius[:, None] * grid[:2, k].T
    fit = radius * grid[2, k]
    quality = q[j, k]
    cnt = sectors[j, k]
    good = (quality >= 0.4) & (cnt >= 6) & (radius >= 3) & (radius <= 11)
    # A truncated disk can look like a small shifted one at the search boundary.
    truncated = (grid[2, k] < 1) & (np.abs(grid[:2, k]).max(axis=0) >= 0.5)
    result = out, fit, quality, cnt, good & ~truncated
    return (*result, sign[j, k, 0]) if with_polarity else result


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
