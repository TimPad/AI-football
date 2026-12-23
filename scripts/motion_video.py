"""Measure camera, foreground flow and correlation trackers on exact source PTS. Use opencv-contrib."""

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import av
import cv2
import numpy as np


def measure_camera(prev, cur):
    points = cv2.goodFeaturesToTrack(prev, 220, 0.012, 9, blockSize=5)
    if points is None or len(points) < 15:
        return np.eye(3), False
    q, s, _ = cv2.calcOpticalFlowPyrLK(prev, cur, points, None, winSize=(23, 23), maxLevel=3)
    b, t, _ = cv2.calcOpticalFlowPyrLK(cur, prev, q, None, winSize=(23, 23), maxLevel=3)
    ok = (s[:, 0] > 0) & (t[:, 0] > 0) & (np.linalg.norm(b - points, axis=2)[:, 0] < 1.5)
    if ok.sum() < 12:
        return np.eye(3), False
    m, keep = cv2.estimateAffinePartial2D(points[ok], q[ok], ransacReprojThreshold=2.0)
    if m is None or keep.sum() < 10 or keep.mean() < 0.42 or not 0.88 < np.linalg.det(m[:, :2]) < 1.12:
        return np.eye(3), False
    return np.vstack([m, [0.0, 0.0, 1.0]]), True


def follow(images, box, goal):
    l, t, r, b = box
    h = b - t
    target = (goal[:2] + goal[2:]) / 2
    mid = (box[:2] + box[2:]) / 2
    norm = (h + goal[3] - goal[1]) / 2
    # Limit the scale of trackers while preserving the original field of view.
    scale = min(1.0, 64 / norm)
    scaled = (
        [cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for f in images]
        if scale < 0.98
        else images
    )
    scale = scaled[0].shape[1] / images[0].shape[1]
    roi = np.round(np.array([l, t, r - l, h]) * scale).astype(int)
    roi[:2] = np.maximum(roi[:2], 0)
    roi[2:] = np.minimum(roi[2:], np.array(scaled[0].shape[1::-1]) - roi[:2])
    errors = []
    for kind in ('kcf', 'csrt'):
        if min(roi[2:]) < 6:
            errors.append(None)
            continue
        if kind == 'kcf':
            obj = cv2.TrackerKCF_create()
        else:
            p = cv2.TrackerCSRT_Params()
            p.template_size = 80
            p.number_of_scales = 7
            p.admm_iterations = 2
            obj = cv2.TrackerCSRT_create(p)
        obj.init(scaled[0], tuple(roi))
        for frame in scaled[1:]:
            ok, bbox = obj.update(frame)
            if not ok:
                break
        errors.append(
            float(np.linalg.norm((np.array(bbox[:2]) + np.array(bbox[2:]) / 2) / scale - target) / norm) if ok else None
        )
    # Bidirectional LK check for visible points on the torso, with robust translation.
    q = np.mgrid[0.22:0.78:6j, 0.14:0.65:8j].reshape(2, -1).T
    pts = (q * [r - l, b - t] + [l, t]).astype(np.float32)
    center = mid.copy()
    last = cv2.cvtColor(images[0], cv2.COLOR_BGR2GRAY)
    for img in images[1:]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        opts = dict(winSize=(17, 17), maxLevel=3)
        f, s, _ = cv2.calcOpticalFlowPyrLK(last, gray, pts, None, **opts)
        back, u, _ = cv2.calcOpticalFlowPyrLK(gray, last, f, None, **opts)
        use = (s[:, 0] > 0) & (u[:, 0] > 0) & (np.linalg.norm(back - pts, axis=1) < 1.6)
        if use.sum() < 8:
            return errors + [None]
        shift = np.median((f - pts)[use], axis=0)
        center += shift
        pts += shift
        last = gray
    return errors + [float(np.linalg.norm(center - target) / norm)]


def process(row, images, times, out):
    a = np.array(row['left'])
    b = np.array(row['right'])
    start, end = a[-1, 0], b[0, 0]
    ts = np.array(times)
    i, j = [int(np.argmin(abs(ts - t))) for t in (start, end)]
    if i >= j or max(abs(ts[i] - start), abs(ts[j] - end)) > 0.0175:
        raise ValueError((row['key'], ts[i], start, ts[j], end))
    frames = [cv2.resize(p, (480, 270), interpolation=cv2.INTER_AREA) for p in images]
    gray = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in frames]
    transforms = [np.eye(3)]
    quality = []
    for f, other in zip(gray, gray[1:], strict=False):
        m, ok = measure_camera(f, other)
        transforms.append(m @ transforms[-1])
        quality.append(ok)

    def stabilize(rows):
        cols = []
        for t, l, y, r, bt in rows:
            k = min(len(ts) - 2, max(0, int(np.searchsorted(ts, t) - 1)))
            frac = np.clip((t - ts[k]) / (ts[k + 1] - ts[k]), 0, 1)
            warp = transforms[i] @ np.linalg.inv((1 - frac) * transforms[k] + frac * transforms[k + 1])
            xy = warp @ [(r + l) / 8, (bt * 0.70 + y * 0.30) / 4, 1]
            cols.append([t, *xy[:2], (bt - y) / 4 * np.sqrt(np.linalg.det(warp[:2, :2]))])
        return np.array(cols)

    left, right = stabilize(a), stabilize(b)
    height = np.median(np.r_[left[:, 3], right[:, 3]])
    center = left[-1, 1:3].copy()
    for arr in [left, right]:
        arr[:, 1:3] = (arr[:, 1:3] - center) / height
    # All trackers see identical crops that do not move with the endpoints.
    box = a[-1, 1:]
    goal = b[0, 1:]
    pad = height * 4 * 1.22
    x, y = np.maximum(0, (np.minimum(box[:2], goal[:2]) - pad).astype(int))
    u, v = np.minimum([1920, 1080], (np.maximum(box[2:], goal[2:]) + pad).astype(int))
    roi = [np.ascontiguousarray(p[y:v, x:u]) for p in images[i : j + 1]]
    offset = np.array([x, y, x, y])
    forward = follow(roi, box - offset, goal - offset)
    reverse = follow(roi[::-1], goal - offset, box - offset)
    panels = []
    sel = [0, max(0, i - 2), i, round((i + j) / 2), j, min(len(images) - 1, j + 2), len(images) - 1]
    for k, index in enumerate(sel):
        img = images[index]
        side = a if k < 3 else b
        rect = side[np.argmin(abs(side[:, 0] - ts[index])), 1:]
        if k == 3:
            rect = (box + goal) / 2
        xx, yy = (rect[:2] + rect[2:]) / 2
        span = max(90, int(height * 4 * 1.85), int(np.max(rect[2:] - rect[:2]) * 1.15))
        if k == 3:
            span = max(span, int(np.max(abs(goal - box)) * 1.18 + height * 4))
        corners = np.int32([xx - span / 2, yy - span / 2, xx + span / 2, yy + span / 2])
        p, q, r, s = np.clip(corners, 0, [1920, 1080, 1920, 1080])
        crop = img[q:s, p:r].copy()
        if k != 3:
            cv2.rectangle(
                crop,
                tuple(np.int32(rect[:2]) - [p, q]),
                tuple(np.int32(rect[2:]) - [p, q]),
                (20, 220, 255) if k < 3 else (90, 255, 90),
                2,
            )
        tile = np.zeros((144, 144, 3), np.uint8)
        f = 144 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=f, fy=f)
        tile[: crop.shape[0], : crop.shape[1]] = crop
        panels.append(tile)
    if not cv2.imwrite(str(out / (row['key'] + '.jpg')), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError()
    return dict(
        key=row['key'],
        cam=float(np.mean(quality[i:j])),
        left=left[:, :3].tolist(),
        right=right[:, :3].tolist(),
        fwd=forward,
        rev=reverse,
        pts=ts[sel].tolist(),
    )


def run(folder, g, shard=0, total=1):
    if not hasattr(cv2, 'TrackerCSRT_create') or not hasattr(cv2, 'TrackerKCF_create'):
        raise RuntimeError('Load the isolated OpenCV contrib build as documented in docs/motion-links.md')
    if not 0 <= shard < total:
        raise ValueError('Invalid shard')
    cv2.setNumThreads(1)
    start = time.monotonic()
    path = folder.parent / 'v20-organizer' / ('' if g == 's' else 'four/' + g) / 'match.mp4'
    with gzip.open(folder / 'backup' / f'{g}.json.gz') as f:
        sha = json.load(f)['run']['manifest']['source_video']['sha256']
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
            raise ValueError('Different source video')
    out = folder / 'frames'
    out.mkdir(exist_ok=True)
    file = folder / (f'{g}-measure.jsonl' if total == 1 else f'{g}-measure-{shard}.jsonl')
    done = {json.loads(s)['key'] for s in file.read_text().splitlines()} if file.exists() else set()
    if total == 1:
        for previous in folder.glob(f'{g}-measure-*.jsonl'):
            done.update(json.loads(s)['key'] for s in previous.read_text().splitlines())
    rows = sorted(
        (r for r in json.loads((folder / f'{g}-pairs.json').read_text()) if r['key'] not in done),
        key=lambda r: r['left'][0][0],
    )
    if total > 1:
        main = folder / f'{g}-measure.jsonl'
        keys = {json.loads(s)['key'] for s in main.read_text().splitlines()} if main.exists() else set()
        batch = sorted(
            (r for r in json.loads((folder / f'{g}-pairs.json').read_text()) if r['key'] not in keys),
            key=lambda r: r['left'][0][0],
        )
        rows = [
            r for r in batch[len(batch) * shard // total : len(batch) * (shard + 1) // total] if r['key'] not in done
        ]
    with av.open(str(path)) as src, file.open('a') as output:
        stream = src.streams.video[0]
        stream.thread_count = 2
        offset = float((stream.start_time or 0) * stream.time_base)
        iterator = src.decode(stream)
        cache = {}
        for count, r in enumerate(rows):
            l, a, b, h = [r[k][i][0] for k, i in [('left', 0), ('left', -1), ('right', 0), ('right', -1)]]
            keys = [round(v, 5) for v in [l, a, b, h]]
            needed = set(keys)
            for x, y in zip(keys, keys[1:], strict=False):
                needed.update(np.round(np.linspace(x, y, int(np.ceil((y - x) * 12)) + 1), 5).tolist())
            if not cache or l > max(cache) + 1.9:
                src.seek(int(max(0, l + offset - 0.06) / stream.time_base), stream=stream)
                iterator = src.decode(stream)
                cache = {}
            cache = {k: v for k, v in cache.items() if k >= l - 0.12}
            if not cache or max(cache) < h - 0.001:
                for frame in iterator:
                    tm = round(frame.time - offset, 5)
                    if tm < l - 0.08:
                        continue
                    cache[tm] = frame
                    if tm >= h + 0.025:
                        break
            times = sorted({min(cache, key=lambda t: abs(t - v)) for v in needed})
            images = [cache[k].to_ndarray(format='bgr24') for k in times]
            result = process(r, images, times, out)
            print(json.dumps(result), file=output, flush=True)
            if count % 50 == 0 or count + 1 == len(rows):
                print(g, count + 1, len(rows), round(time.monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('game')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--total', type=int, default=1)
    args = parser.parse_args()
    run(args.folder, args.game, args.shard, args.total)
