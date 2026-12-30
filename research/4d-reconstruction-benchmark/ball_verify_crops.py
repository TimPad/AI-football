"""Second local detector for ambiguous flight windows and candidate ball positions."""

import argparse
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np
from ball_flight import norm, project, runs
from ball_rescan import load_clip
from ball_second_pass import associates, repeat_mask
from scipy.ndimage import maximum_filter1d


def flight_windows(x, st, p, fps, obs, repairs):
    pred = project(p, x)
    use = np.zeros(len(x), bool)
    for i, boxes in obs.items():
        if st[i] == 0 or x[i, 2] > 0.3:
            continue
        use[i] = any(v > 0.45 and b < pred[i, 1] - 45 and abs(a - pred[i, 0]) < 195 for a, b, v, _, _ in boxes)
    focus = np.zeros(len(x), bool)
    for l, r in runs(maximum_filter1d(use.astype(int), 5)):
        if sum(use[l:r]) >= 6:
            focus[max(0, l - 12) : r + 30] = 1
    for fix in repairs:
        focus[fix['source'] : min(len(x), fix['next'] + 2 * fps)] = 1
    return np.flatnonzero(focus)


def verify(root, previous, out, weights, device):
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import torch
    from ultralytics import YOLO

    cv.setNumThreads(1)
    torch.set_num_threads(2)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights))

    def predict(batch, size):
        return model.predict(batch, device=device, imgsz=size, conf=0.025, max_det=12, verbose=False, save=False)

    def image(k, i):
        path = out / 'images' / f'{k}_{i}.jpg'
        im = cv.imread(str(path))
        if im is None:
            raise FileNotFoundError(path)
        return im

    keys = json.loads((out / 'index.json').read_text())
    (out / 'extra').mkdir(exist_ok=True)
    windows = []
    for k in keys:
        _, (x, st, p, u, d, fps) = load_clip(root, previous / 'data', k)
        meta = json.loads((out / 'det' / f'{k}.json').read_text())
        obs = {int(i): np.array(v).reshape(-1, 5) for i, v in meta['detections'].items()}
        corners = np.array(meta['corners'])
        measure = json.loads((out / 'spots' / f'{k}.json').read_text())
        dup = repeat_mask(measure, len(x))
        for i, pt in associates(x, st, p, u, d, fps, obs, dup).items():
            center = np.array(pt[:2]) - corners[i]
            windows.append((k, i, center))
        old = json.loads((previous / 'report' / f'{k}.json').read_text())
        focus = flight_windows(x, st, p, fps, obs, old['repairs'])
        data = {}
        if len(focus):
            for batch in np.array_split(focus, int(np.ceil(len(focus) / 12))):
                res = predict([image(k, i) for i in batch], 736)
                for i, boxes in zip(batch, res, strict=True):
                    found = []
                    for l, t, r, b, prob, cls in boxes.boxes.data.cpu().numpy():
                        if cls != 0:
                            continue
                        found.append(
                            [
                                float(corners[i, 0] + (l + r) / 2),
                                float(corners[i, 1] + (t + b) / 2),
                                float(prob),
                                float(r - l),
                                float(b - t),
                            ]
                        )
                    data[int(i)] = found
        (out / 'extra' / f'{k}.json').write_text(json.dumps(data))
    for scale, filename in [(640, 'cross.json'), (416, 'cross416.json')]:
        checks = {k: {} for k in keys}
        for start in range(0, len(windows), 12):
            crops = []
            for k, i, center in windows[start : start + 12]:
                im = image(k, i)
                orig = np.clip(center - 208, 0, len(im) - 416).astype(int)
                a, b = orig
                crops.append((k, i, center - orig, im[b : b + 416, a : a + 416].copy()))
            results = predict([row[3] for row in crops], scale)
            for (k, i, pt, _), boxes in zip(crops, results, strict=True):
                vals = [
                    (float(prob), float(norm(np.array([(l + r) / 2, (t + b) / 2]) - pt)))
                    for l, t, r, b, prob, cls in boxes.boxes.data.cpu().numpy()
                    if cls == 0
                ]
                checks[k][i] = max((q for q in vals if q[1] < 16), default=[0, 0])
        (out / filename).write_text(json.dumps(checks))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'previous', 'out', 'weights']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--device', default='mps')
    args = parser.parse_args()
    verify(args.root, args.previous, args.out, args.weights, args.device)
