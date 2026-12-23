"""Offline contact probe. No database, labels, downloads, training or assignment writes.

Each window supplies the SAME decoded frames and detections to all methods.
The output is a switch score (larger means more suspicious), never an identity.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from aifootball.perception.sports_appearance import MODEL_SHA256, _load_model


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Checksum failed: {path.name}')
    return data


def crops(folder, event):
    frames = json.loads(verified(folder / 'frames.json', event['sha256']))
    result = []
    for frame in frames:
        payload = verified(folder / Path(frame['file']).name, frame['sha256'])
        targets = [b for b in frame['boxes'] if b[0] == event['target']]
        if len(targets) != 1:
            continue
        _, x, y, x2, y2, _ = targets[0]
        img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        x, y = max(0, int(x)), max(0, int(y))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if min(x2 - x, y2 - y) < 4:
            continue
        box = cv2.resize(img[y:y2, x:x2], (64, 128))
        result.append((frame['time'], box))
    return result


def foreground(sequence):
    """Propagate a central foreground prior between aligned crops, restarting after gaps."""
    previous = last = None
    previous_time = None
    grid_y, grid_x = np.mgrid[:128, :64].astype(np.float32)
    result = []
    for t, img in sequence:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, cv2.GC_PR_BGD, np.uint8)
        mask[6:-6, 10:-10] = cv2.GC_PR_FGD
        if previous is not None and abs(t - previous_time) < 0.25:
            flow = cv2.calcOpticalFlowFarneback(gray, previous, None, 0.5, 3, 13, 2, 5, 1.1, 0)
            prior = cv2.remap(last, grid_x + flow[:, :, 0], grid_y + flow[:, :, 1], cv2.INTER_NEAREST)
            mask[prior > 0] = cv2.GC_PR_FGD
            mask[prior == 0] = cv2.GC_PR_BGD
        mask[:, :2] = mask[:, -2:] = cv2.GC_BGD
        mask[34:69, 26:38] = cv2.GC_FGD
        cv2.grabCut(img, mask, None, None, None, 1, cv2.GC_INIT_WITH_MASK)
        last = (mask % 2).astype(np.uint8)
        previous, previous_time = gray, t
        out = img.copy()
        out[last == 0] = (104, 116, 124)
        result.append(out)
    return result


def views(sequence):
    # Work inwards from both ends. Never propagate a mask or appearance across the cut.
    halves = [[a for a in sequence if a[0] < 0], [a for a in reversed(sequence) if a[0] >= 0]]
    chunks = []
    for side in halves:
        usable = [i for i, (t, _) in enumerate(side) if abs(t) >= 0.15]
        if len(usable) < 2:
            return None
        keep = np.linspace(0, len(usable) - 1, min(4, len(usable))).round().astype(int)
        fg = foreground(side)
        for k in keep:
            idx = usable[k]
            _, img = side[idx]
            chunks.append((0 if side is halves[0] else 1, [img, img[:76], img[62:], fg[idx]]))
    return chunks


def score(features, sides):
    def measure(x):
        a, b = x[sides == 0], x[sides == 1]
        return float(1 - np.median(a @ b.T))

    return dict(
        whole=measure(features[:, 0]),
        parts=(measure(features[:, 1]) + measure(features[:, 2])) / 2,
        foreground=measure(features[:, 3]),
    )


def main():
    import torch
    import torch.nn.functional as functional

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--pilot', action='store_true', help='First window from each match side')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('No CUDA device. For a local check explicitly select --device cpu.')
    verified(args.weights, MODEL_SHA256)
    model = _load_model(args.weights).to(device)
    means = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    stds = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    events = (args.data / 'events.json').read_bytes()
    seen = set()
    rows = {}
    start = time.monotonic()
    with torch.inference_mode():
        for event in json.loads(events):
            if args.pilot and event['side'] in seen:
                continue
            seen.add(event['side'])
            key = event['id']
            if Path(key).name != key or key in rows or key in ('.', '..'):
                raise ValueError('Bad or duplicate event id')
            cv2.setRNGSeed(42)
            samples = views(crops(args.data / key, event))
            if not samples:
                rows[key] = None
                continue
            images = np.stack([cv2.resize(img, (80, 160)) for _, batch in samples for img in batch])
            x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).flip(1).float() / 255
            vectors = functional.normalize(model((x - means) / stds), dim=1).cpu().numpy()
            rows[key] = score(vectors.reshape(len(samples), 4, -1), np.array([a for a, _ in samples]))
    report = dict(
        data=hashlib.sha256(events).hexdigest(),
        model=MODEL_SHA256,
        device=torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU',
        seconds=round(time.monotonic() - start, 3),
        peak_bytes=torch.cuda.max_memory_allocated() if device.type == 'cuda' else None,
        scores=rows,
    )
    with args.output.open('x') as out:
        json.dump(report, out, allow_nan=False)
    print(
        report['device'],
        len(rows),
        'windows',
        sum(r is not None for r in rows.values()),
        'scored',
        report['seconds'],
        'seconds',
        report['peak_bytes'],
        'peak bytes',
    )


if __name__ == '__main__':
    main()
