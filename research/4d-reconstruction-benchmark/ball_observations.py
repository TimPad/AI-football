"""Re-check isolated detours with optical flow on local, time-matched video."""

import numpy as np
from ball_flight import RADIUS, norm, project, runs


def detours(x, st, dist, fps):
    """Short isolated detection islands between two interpolated runs."""
    for i, j in runs(st == 2):
        if i < 4 or j + 3 >= len(st) or not 2 <= j - i <= 6:
            continue
        if not (np.all(st[i - 3 : i] == 1) and np.all(st[j : j + 3] == 1)):
            continue
        prev = np.flatnonzero(st[:i] == 2)
        nxt = np.flatnonzero(st[j:] == 2)
        if not len(prev) or not len(nxt):
            continue
        a, b = int(prev[-1]), int(j + nxt[0])
        if b - a > fps or np.max(x[a : b + 1, 2]) > 0.29 or min(st[a : b + 1]) < 1:
            continue
        delta = x[b, :2] - x[a, :2]
        mid = x[i:j, :2].mean(0) - x[a, :2]
        offset = norm(mid - delta * np.clip(mid @ delta / max(delta @ delta, 0.0001), 0, 1))
        if offset > 0.9 and dist[i:j].min() > 0.8:
            yield a, int(i), int(j), b


def contrast(image, center, r):
    x, y = np.rint(center).astype(int)
    if x < r or y < r or x + r >= image.shape[1] or y + r >= image.shape[0]:
        return 0.0
    return image[y - r : y + r + 1, x - r : x + r + 1].std()


def follow(frames, center, r):
    import cv2

    pts = np.array([center + [dx, dy] for dx in [-r / 2, 0, r / 2] for dy in [-r / 2, 0, r / 2]], np.float32)
    opts = dict(winSize=(2 * r + 1, 2 * r + 1), maxLevel=2)
    result = [center]
    for old, new in zip(frames, frames[1:]):
        p, good, _ = cv2.calcOpticalFlowPyrLK(old, new, pts, None, **opts)
        back, ok, _ = cv2.calcOpticalFlowPyrLK(new, old, p, None, **opts)
        reliable = good[:, 0].astype(bool) & ok[:, 0].astype(bool) & (norm(back - pts) < 0.48 * r)
        if reliable.sum() < 5:
            break
        pos = np.median(p[reliable], axis=0)
        if norm(pos - result[-1]) > 2.5 * r or contrast(new, pos, r) < 13:
            break
        result.append(pos)
        pts = p
    return np.array(result)


def retrack(x, st, P, uv, dist, fps, read_gray):
    """Leave source arrays and accepted observations intact for comparison."""
    new = x.copy()
    measure = uv.copy()
    flags = st.copy()
    repairs = []
    for a, i, j, b in detours(x, st, dist, fps):
        if not np.isfinite(uv[a : b + 1][st[a : b + 1] == 2]).all():
            continue
        frames = read_gray(a, b)
        assert len(frames) == b - a + 1
        radius = norm(project(P[a], x[a] + [0, 0, RADIUS]) - project(P[a], x[a]))
        r = int(np.clip(np.rint(radius), 7, 18))
        baseline = contrast(frames[0], uv[a], r)
        if baseline < 18:
            continue
        # A genuine ball may be blurred. Require a whole low-contrast island,
        # plus strong forward/backward transport of the previous ball texture.
        if max(contrast(frames[k - a], uv[k], r) for k in range(i, j)) > min(11, 0.4 * baseline):
            continue
        trace = follow(frames, uv[a], r)
        end = a + len(trace) - 1
        if not j - 1 <= end < b - 2:
            continue
        if min(norm(trace[i - a : j - a] - uv[i:j])) < 5 * r:
            continue
        ix = np.arange(a, end + 1)
        ray = P[ix, :2] - P[ix, 2:] * trace[:, :, None]
        ground = np.linalg.solve(ray[:, :, :2], -ray[:, :, 3:] - ray[:, :, 2:3] * RADIUS)[:, :, 0]
        if np.max(norm(np.diff(ground, axis=0))) * fps > 7:
            continue
        if np.min(ground) < 0 or norm(ground[-1] - x[b, :2]) * fps / (b - end) > 32:
            continue
        # Last sound point is the launch candidate. Extend its low-speed
        # rolling motion until the first frame where tracking failed.
        # On release the local patch can stick to the trailing shoe.
        if end >= j and (ground[-1] - ground[-2]) @ (ground[-2] - ground[-5]) < 0:
            end -= 1
            ground = ground[:-1]
            trace = trace[:-1]
        k = end + 1
        start = ground[-1] + (ground[-1] - ground[-4]) / 3
        t = np.linspace(0, 1, k - a + 1)[:, None]
        # Fit through the optical observations without copying frame repeats
        # and sub-pixel jitter into the ground motion.
        line = ground[0] + (start - ground[0]) * t
        if max(norm(line[:-1] - ground)) > 0.14:
            continue
        new[a:k, :2] = line[:-1]
        new[a:k, 2] = RADIUS
        if a >= 2 and st[a - 2] > 0 and np.array_equal(uv[a - 1], uv[a]) and norm(x[a - 1] - new[a]) < 0.25:
            new[a - 1] = 0.5 * (new[a] + x[a - 2])
        new[k] = [*start, RADIUS]
        new[k : b + 1] = np.linspace(new[k], x[b], b - k + 1)
        measure[a + 1 : k] = project(P[a + 1 : k], new[a + 1 : k])
        flags[a + 1 : k] = 2
        repairs.append(
            dict(
                first=i,
                last=j - 1,
                source=a,
                launch=k,
                next=b,
                radius=r,
                tracked=end - a,
                rejected_px=float(np.median(norm(trace[i - a : j - a] - uv[i:j]))),
            )
        )
    return new, flags, measure, repairs
