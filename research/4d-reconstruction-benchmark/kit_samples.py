"""Collect private, pose-aligned evidence at the exact replay timestamps."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from heading_film import source_frames


def norm(v):
    return np.linalg.norm(v, axis=-1)


def select(k, root):
    data = json.loads((root / f'shadow57/data/{k}.js').read_bytes()[15:-2])
    meta = np.array(json.loads((root / f'shadow57/meta/{k}.json').read_bytes()))
    d = np.load(root / f'worldfit/observed/{k}.npz')
    ix = np.load(root / f'restore/candidate/{k}.npz')['idx']
    ids = meta[ix]
    assert np.array_equal(ids[:, :2], d['ids'][:, :2])
    P = d['P'][ids[:, 0]]
    pts = d['xyz'] @ P[:, :, :3].transpose(0, 2, 1) + P[:, None, :, 3]
    pred = pts[:, :, :2] / pts[:, :, 2:]
    uv = d['uv']
    valid = d['valid'] & ~d['rejected'][:, None]
    proj = np.where(valid[:, :, None], uv[:, :, :2], pred)
    center = proj[:, 7:9].mean(1)
    scale = np.clip(
        (
            (
                norm(proj[:, 1:3] - proj[:, 7:9]) * 0.33 / 0.5
                + norm(proj[:, 7:9] - proj[:, 9:11]) * 0.33 / 0.44
                + norm(proj[:, 9:11] - proj[:, 11:13]) * 0.34 / 0.44
            ).mean(1)
        ),
        32,
        420,
    )
    valid &= (proj[:, :, 0] > 4) & (proj[:, :, 0] < 1916) & (proj[:, :, 1] > 4) & (proj[:, :, 1] < 1076)
    weight = (valid * uv[:, :, 2])[:, :13].mean(1)
    groups = ids[:, 2]
    all_ids = {}
    for i, fr in enumerate(ids[:, 0]):
        all_ids.setdefault(fr, []).append(i)
    for arr in all_ids.values():
        idx = np.array(arr)
        mid = (center[idx] + proj[idx, 1:3].mean(1)) * 0.5
        gap = norm(mid[:, None] - mid[None, :]) / scale[idx, None] + np.eye(len(idx)) * 99
        weight[idx] *= np.clip(gap.min(1) / 0.56, 0.12, 1)
    weight *= np.clip(scale / 110, 0.45, 1.3)
    chosen = []
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        order = indices[np.argsort(-weight[indices], kind='stable')]
        keep = []
        for i in order:
            if all(abs(ids[i, 0] - ids[j, 0]) >= max(2, min(len(indices) // 28, 6)) for j in keep):
                keep.append(i)
                if len(keep) >= 28:
                    break
        chosen.extend(keep)
    chosen = np.array(sorted(chosen))
    points = (proj[chosen] - center[chosen, None]) * 100 / scale[chosen, None, None] + [80, 116]
    result = dict(meta=ids[chosen], scale=scale[chosen], uv=points, valid=valid[chosen], score=weight[chosen])
    return data, result, center[chosen]


def sample(k, root, archive, out):
    data, result, centers = select(k, root)
    by_frame = {}
    for j, f in enumerate(result['meta'][:, 0]):
        by_frame.setdefault(f, []).append(j)
    crops = np.empty((len(centers), 240, 160, 3), np.uint8)
    for i, fr in source_frames(archive, k, data, 0, len(data['frames']) - 1):
        if i not in by_frame:
            continue
        image = fr.to_ndarray(format='rgb24')
        for j in by_frame[i]:
            s = 100 / result['scale'][j]
            x, y = [80, 116] - centers[j] * s
            crops[j] = cv.warpAffine(image, np.array([[s, 0, x], [0, s, y]]), (160, 240))
    np.savez(out / f'{k}.npz', crops=crops, **result)
    print(k, len(crops), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'archive', 'out']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    index = json.loads((args.root / 'shadow57/index.json').read_text())
    for k in index:
        if not (args.out / f'{k}.npz').exists():
            sample(k, args.root, args.archive, args.out)
