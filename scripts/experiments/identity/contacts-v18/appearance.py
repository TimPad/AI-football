import json
import time
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from data18 import E, V, crop, path, unit, views
from visual import overlap

from aifootball.perception.sports_appearance import _load_model

device = 'mps'
torch.set_num_threads(3)
start = time.time()
nets = [
    timm.create_model('vit_base_patch16_siglip_224.v2_webli', pretrained=True, num_classes=0)
    .eval()
    .to(device, torch.float16),
    _load_model(V / 'kit/program/sports_model.pth.tar-60').eval().to(device),
]


def encode(samples, net, q):
    dt = next(net.parameters()).dtype
    cfg = net.pretrained_cfg if q == 0 else dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    size = (224, 224) if q == 0 else (80, 160)
    a = (
        torch.tensor(np.stack([cv2.resize(b, size) for b in samples]), device=device).permute(0, 3, 1, 2).flip(1).to(dt)
        / 255
    )
    for_mean = lambda x: torch.tensor(cfg[x], device=device, dtype=dt)[None, :, None, None]
    batch = (a - for_mean('mean')) / for_mean('std')
    with torch.inference_mode():
        mat = torch.vstack([net(p).float().cpu() for p in batch.split(32)]).numpy()
    assert np.isfinite(mat).all()
    return unit(mat)


def run(n):
    desc = views(n)
    e = E[n - 1]
    f = e['frames']
    left = {}
    right = {}
    for k, a in enumerate(f):
        if not 0.12 <= abs(a['t']) <= 1.2:
            continue
        for b in a['boxes']:
            score = (
                b[5]
                - 0.7 * max((overlap(b, c) for c in a['boxes'] if b[0] != c[0]), default=0)
                - 0.3 * abs(abs(a['t']) - 0.65)
            )
            (left if a['t'] < 0 else right).setdefault(b[0], []).append((score, k, b))
    groups = []
    imgs = []
    dn = []
    mappings = []
    for side in [left, right]:
        for i, ls in side.items():
            take = sorted(ls, reverse=True)[:3]
            groups.append((i, len(imgs), len(imgs) + len(take)))
            for _, k, b in take:
                imgs.append(crop(cv2.imread(path(n, k)), b))
                dn.append(desc[k, i])
                mappings.append((k, i))
    out = {}
    for q, name in enumerate(('siglip', 'osnet', 'dinov2')):
        x = encode(imgs, nets[q], q) if q < 2 else np.stack(dn)
        a = np.stack([unit(x[l:r].mean(0)) for i, l, r in groups])
        m = a[: len(left)] @ a[len(left) :].T
        out[name] = {
            int(i): {int(j): float(s) for j, s in zip(right, row, strict=True)} for i, row in zip(left, m, strict=True)
        }
    return out, len(imgs)


if __name__ == '__main__':
    total = 0
    for n in range(1, len(E) + 1):
        p = Path(f'cache/app{n}.json')
        if p.exists():
            continue
        d, count = run(n)
        total += count
        p.write_text(json.dumps(d, allow_nan=False))
        if n < 5 or n % 5 == 0 or n == 151:
            print(n, total, round(time.time() - start, 1), flush=True)
