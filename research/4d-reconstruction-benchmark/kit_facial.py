"""Private evidence for facial hair in a replay, indexed by appearance slot only."""

import argparse
import base64
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
from heading_film import source_frames
from kit_look import image_basis, landmarks
from kit_motion import norm, read


def frame_candidates(face, scale, center):
    """Use only the original pose's landmarks, never the closest face."""
    nose = face[:, 0, :2]
    eyes = face[:, 1:3, :2]
    ears = face[:, 3:5, :2]
    conf = face[:, :3, 2].min(1)
    eye = (eyes[:, 0, 0] - eyes[:, 1, 0]) / scale
    ear = (ears[:, 0, 0] - ears[:, 1, 0]) / scale
    pitch = (nose[:, 1] - eyes.mean(1)[:, 1]) / scale
    yaw = (nose[:, 0] - ears.mean(1)[:, 0]) / scale
    roll = np.arctan2(eyes[:, 0, 1] - eyes[:, 1, 1], eyes[:, 0, 0] - eyes[:, 1, 0])
    ok = (conf > 0.46) & (eye > 0.018) & (ear > 0.045) & (eye < 0.092) & (ear < 0.221)
    ok &= (pitch > 0.009) & (pitch < 0.081) & (abs(roll) < 0.7) & (scale >= 69)
    ok &= (norm(nose - center) < 0.23 * scale) & (abs(yaw) < 0.122)
    score = conf * scale * np.clip(ear / 0.14, 0.55, 1) * np.clip(eye / 0.049, 0.5, 1) * np.exp(-28 * yaw**2)
    return ok, score, yaw, roll


def extract(key, root, poses, pack, archive, inputs, out):
    cv.setNumThreads(1)
    src = root / 'shadow57'
    meta = np.array(read(src / f'meta/{key}.json'))
    data = json.loads((src / f'data/{key}.js').read_bytes()[15:-2])
    scene = read(next(pack.glob(key[:2] + '*/' + key[2:] + '.json')))
    rows = {
        (i, r[0]): s
        for (i, r), s in zip(
            ((i, r) for i, f in enumerate(scene['frames']) for r in f['people']),
            base64.b64decode(scene['apparel'], validate=True),
            strict=True,
        )
    }
    slots = np.array([rows[f, t] for f, t in meta[:, :2]])
    camera, face = landmarks(root, inputs, key, meta)
    w = np.fromfile(poses / f'{key}.bin', '<f4').reshape(len(meta), 26, 3, 4)
    center, jac = image_basis(camera, w[:, 14, :, 3])
    scale = norm(jac[:, 0]).clip(1)
    ok, score, yaw, roll = frame_candidates(face, scale, center)
    selected = {}
    for s in np.unique(slots):
        ids = np.flatnonzero(ok & (slots == s))
        picked = []
        for i in ids[np.argsort(-score[ids], kind='stable')]:
            t = meta[i, 0]
            if any(abs(t - u) < 3 for u in picked):
                continue
            picked.append(t)
            selected.setdefault(t, []).append(i)
            if len(picked) >= 14:
                break
    obs = []
    crops = []
    if selected:
        for t, fr in source_frames(archive, key, data, 0, len(scene['frames']) - 1):
            if t not in selected:
                continue
            img = fr.to_ndarray(format='rgb24')
            for i in selected[t]:
                a = cv.getRotationMatrix2D(
                    tuple(face[i, 0, :2].astype(float)), float(np.degrees(roll[i])), 240 / scale[i]
                )
                a[:, 2] += [40, 44] - face[i, 0, :2]
                patch = cv.warpAffine(img, a, (80, 80), flags=cv.INTER_CUBIC)
                if (patch[22:65, 22:58].max(2) == 0).mean() > 0.04:
                    continue
                crops.append(patch)
                obs.append([slots[i], t, score[i], scale[i], yaw[i], meta[i, 2]])
    np.savez(
        out / f'{key}.npz',
        samples=np.array(obs).reshape(-1, 6),
        images=np.asarray(crops, dtype=np.uint8).reshape(-1, 80, 80, 3),
    )
    return key, len(crops)


def propose(samples, images):
    """Propose styles for multi-frame review. Shadows can also darken a jaw."""
    if len(samples) < 3:
        return (0, 0, 0)
    # Centre on the nose. The chin and jaw recede toward the ears in profile.
    y, x = np.mgrid[:80, :80]
    k = np.clip(samples[:, 4], -0.09, 0.09)[:, None, None] * 240
    light = images.astype(float) @ [0.299, 0.587, 0.114]

    def area(x0, y0, r, h):
        mask = ((x - 40 - x0) / r) ** 2 + ((y - y0) / h) ** 2 < 1
        return (light * mask).sum((1, 2)) / mask.sum((1, 2)).clip(1)

    cheeks = np.maximum(area(-8 - k * 0.25, 42, 5, 4), area(8 - k * 0.25, 42, 5, 4))
    lower = area(-k * 0.35, 56, 8, 4)
    left = area(-10 - k * 0.43, 52, 4, 5)
    right = area(10 - k * 0.43, 52, 4, 5)
    lip = area(-k * 0.15, 48, 6, 2)
    ref = cheeks.clip(45)
    good = (samples[:, 3] >= 80) & (cheeks > 43) & (abs(samples[:, 4]) < 0.102)
    if good.sum() < 3:
        return (0, 0, 0)
    depth = (1 - (0.5 * lower + 0.25 * left + 0.25 * right) / ref)[good]
    line = (1 - lip / ref)[good]
    jaw = float(np.median(depth))
    beard = 0
    if np.count_nonzero(depth > 0.22) >= 3:
        beard = int(np.searchsorted([0.22, 0.34, 0.50], jaw))
    moustache = int(np.median(line) > 0.23 and np.count_nonzero(line > 0.21) >= 3)
    return beard, moustache, int(good.sum())


def suggestions(folder, keys):
    review = {}
    for key in keys:
        with np.load(folder / f'{key}.npz', allow_pickle=False) as data:
            rows = data['samples']
            images = data['images']
        for slot in np.unique(rows[:, 0]).astype(int):
            mask = rows[:, 0] == slot
            if len(np.unique(rows[mask, 5])) != 1:
                raise ValueError(f'Appearance shared by multiple tracks: {key}.{slot}')
            review[f'{key}.{slot}'] = propose(rows[mask], images[mask])
    return review


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'poses', 'pack', 'archive', 'out']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    inputs = read(args.archive / 'flight-impacts/inputs.json')
    keys = read(args.root / 'shadow57/index.json')
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(
            partial(extract, inputs=inputs, **{k: v for k, v in vars(args).items() if k != 'jobs'}), keys
        ):
            print(*result, flush=True)

    (args.out / 'suggestions.json').write_text(json.dumps(suggestions(args.out, keys), indent=2))
