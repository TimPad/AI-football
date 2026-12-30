"""Screen-space shadow candidates and local repeated-frame diagnostics."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from ball_flight import norm, project
from ball_rescan import load_clip


def spots(im, center, diam):
    """Look below the ball for isolated dark, roughly elliptical patches.
    Return coordinates relative to the predicted ball, axes and contrast."""
    w = round(2.6 * diam)
    top = round(center[1] + 0.45 * diam)
    left = max(0, round(center[0] - w))
    crop = im[top : top + round(10 * diam), left : round(center[0] + w)]
    if not crop.size or min(crop.shape[:2]) < diam:
        return []
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv.GaussianBlur(gray, (0, 0), max(1.0, diam * 0.065))
    resid = cv.boxFilter(smooth, -1, (round(diam * 1.94),) * 2) - smooth
    spots = []
    for threshold in (12, 23, 37):
        masks = cv.findContours((resid > threshold).astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
        for c in masks:
            x, y, width, height = cv.boundingRect(c)
            if not (0.48 < width / diam < 1.78 and 0.18 < height / diam < 1.51 and 0.21 < height / width < 1.32):
                continue
            if min(x, y) < 1 or x + width >= gray.shape[1] or y + height >= gray.shape[0]:
                continue
            area = cv.contourArea(c)
            if area < 0.49 * width * height or len(c) < 6:
                continue
            (cx, cy), (minor, major), angle = cv.fitEllipse(c)
            if min(minor, major) < 0.16 * diam or max(minor, major) > 1.85 * diam:
                continue
            if area < 0.7 * minor * major * np.pi / 4:
                continue
            contrast = float(resid[round(cy), round(cx)])
            if contrast < 1.14 * threshold:
                continue
            dx, dy = left + cx - center[0], top + cy - center[1]
            if abs(dx) > max(0.56 * diam, 0.49 * dy) or dy < 0.84 * diam:
                continue
            if any(np.hypot(s[0] - dx, s[1] - dy) < 0.26 * diam for s in spots):
                continue
            spots.append([dx, dy, width / diam, height / diam, contrast, float(gray[round(cy), round(cx)])])
    return spots


def analyze(root, base, out, key):
    info = json.loads((out / 'det' / f'{key}.json').read_text())
    _, (x, st, p, u, d, f) = load_clip(root, base, key)
    uv = project(p, x)
    size = norm(project(p, x + [0, 0, 0.21]) - uv)
    corners = np.array(info['corners'])
    rows = {}
    prev = None
    for i, corner in enumerate(corners):
        if not st[i]:
            continue
        im = cv.imread(str(out / 'images' / f'{key}_{i}.jpg'))
        if im is None:
            raise ValueError((key, i))
        center = uv[i] - corner
        diam = size[i]
        if not (6 < diam < 85 and min(center) > 0 and max(center) < len(im)):
            continue
        diff = None
        if prev is not None and prev[0] == i - 1:
            region = np.maximum(corner, prev[1])
            end = np.minimum(corner + len(im), prev[1] + len(prev[2]))
            if min(end - region) > 150:
                loc = (region + end) // 2
                a, b = loc - corner
                e, g = loc - prev[1]
                diff = float(
                    cv.absdiff(
                        im[b - 72 : b + 72 : 2, a - 72 : a + 72 : 2], prev[2][g - 72 : g + 72 : 2, e - 72 : e + 72 : 2]
                    ).mean()
                )
        prev = (i, corner, im)
        rows[i] = [diff, diam, spots(im, center, diam)]
    return rows


if __name__ == '__main__':
    import sys
    import time

    root, base, out, index = map(Path, sys.argv[1:])
    cv.setNumThreads(1)
    (out / 'spots').mkdir(exist_ok=True)
    for k in json.loads(index.read_text()):
        dest = out / 'spots' / f'{k}.json'
        if dest.exists():
            continue
        for _ in range(600):
            if (out / 'det' / f'{k}.json').exists():
                break
            time.sleep(1)
        measurements = analyze(root, base, out, k)
        dest.write_text(json.dumps(measurements))
        print(k, len(measurements), sum(bool(q[2]) for q in measurements.values()), flush=True)
