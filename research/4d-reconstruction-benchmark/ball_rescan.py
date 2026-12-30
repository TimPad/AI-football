"""Local-only review of the broadcast crops, indexed by source frame."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from ball_flight import arrays, norm, project
from heading_film import source_frames


def load_clip(root, base, key):
    scene = json.loads((base / f'{key}.js').read_bytes()[15:-2])
    raw = json.loads((root / 'flight-impacts/raw' / f'{key}.json').read_text())
    return scene, arrays(scene, raw)


def scan(root, base, index, model_file, out, device):
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import cv2
    import torch
    from ultralytics import YOLO

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if not model_file.is_file():
        raise FileNotFoundError(model_file)
    model = YOLO(str(model_file))
    print(model.names, device, flush=True)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    (out / 'det').mkdir(parents=True, exist_ok=True)
    for k in index:
        dest = out / 'det' / f'{k}.json'
        if dest.exists():
            continue
        scene, (x, st, p, u, d, f) = load_clip(root, base, k)
        n = len(x)
        pred = project(p, x)
        focus = project(p, np.array([a['focus'] for a in scene['frames']]))
        centers = np.where(np.isfinite(pred), pred, focus)
        size = np.where(st == 0, 1024, 640)
        corners = np.rint(np.clip(centers - size[:, None] * 0.5, 0, np.array([1920, 1080]) - size[:, None])).astype(int)
        need = (st != 2) | (x[:, 2] > 0.235) | (norm(u - pred) > 9)
        for delta in [-1, 1]:
            need |= np.roll(st != 2, delta)
        queue = []
        results = {}

        def detect(batch, results=results):
            res = model.predict(
                [r[2] for r in batch], device=device, imgsz=512, conf=0.025, max_det=12, verbose=False, save=False
            )
            for (i, offset, _), boxes in zip(batch, res, strict=True):
                found = []
                for l, t, r, b, prob, cls in boxes.boxes.data.cpu().numpy():
                    if cls != 0:
                        continue
                    found.append(
                        [
                            float(offset[0] + (l + r) / 2),
                            float(offset[1] + (t + b) / 2),
                            float(prob),
                            float(r - l),
                            float(b - t),
                        ]
                    )
                results[i] = found
            batch.clear()

        for i, fr in source_frames(root, k, scene, 0, n - 1):
            a, b = corners[i]
            w = size[i]
            crop = fr.to_ndarray(format='bgr24')[b : b + w, a : a + w].copy()
            cv2.imwrite(str(out / 'images' / f'{k}_{i}.jpg'), crop, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if need[i]:
                queue.append((i, corners[i], crop))
            if len(queue) >= 12:
                detect(queue)
        if queue:
            detect(queue)
        assert len(results) == sum(need)
        dest.write_text(
            json.dumps(
                dict(
                    detections=results,
                    corners=corners.tolist(),
                    sizes=size.tolist(),
                    model=model_file.parent.name,
                    sha=hashlib.sha256((base / f'{k}.js').read_bytes()).hexdigest(),
                )
            )
        )
        print(k, n, len(results), sum(bool(v) for v in results.values()), flush=True)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    for arg in ['root', 'base', 'index', 'weights', 'out']:
        parser.add_argument(arg, type=Path)
    parser.add_argument('--device', default='mps')
    args = parser.parse_args()
    scan(args.root, args.base, json.loads(args.index.read_text()), args.weights, args.out, args.device)
