"""Second look at a continuous player track with feet and face landmarks, locally."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from heading_film import source_frames
from kit_look import image_basis
from kit_motion import norm, read
from kit_resample import inferencer

FLIP = [0, *np.arange(1, 17).reshape(-1, 2)[:, ::-1].ravel(), 20, 21, 22, 17, 18, 19]


def observe(local, archive, poses, key, slot, dest):
    infer = inferencer(archive / 'auto10/rtmw.onnx', 23)
    src = local / 'shadow57'
    data = json.loads((src / f'data/{key}.js').read_bytes()[15:-2])
    meta = np.array(read(src / f'meta/{key}.json'))
    w = np.fromfile(poses / f'{key}.bin', '<f4').reshape(len(meta), 26, 3, 4)
    ids = np.flatnonzero(meta[:, 2] == slot)
    frames = meta[ids, 0]
    with np.load(local / f'worldfit/observed/{key}.npz') as det:
        cam = det['P'][frames]
    xy, jac = image_basis(cam, w[ids, 23, :, 3])
    scales = norm(jac[:, 1]).clip(24, 480)
    pixels = []
    lookup = {t: j for j, t in enumerate(frames)}
    if len(lookup) != len(frames):
        raise ValueError('Ambiguous track')
    for t, fr in source_frames(archive, key, data, int(frames.min()), int(frames.max())):
        if t not in lookup:
            continue
        j = lookup[t]
        if len(pixels) != j:
            raise ValueError('Missing source frame')
        s = 256 / (scales[j] * 2.42)
        x, y = [96, 119] - xy[j] * s
        tile = cv.warpAffine(fr.to_ndarray(format='rgb24'), np.array([[s, 0, x], [0, s, y]]), (192, 256))
        pixels.append(tile)
    if len(pixels) != len(ids):
        raise ValueError('Incomplete track')
    tiles = np.array(pixels)
    samples = []
    for im, flipped in [
        (tiles, False),
        (tiles[:, :, ::-1], True),
        (np.round(255 * (tiles / 255) ** 0.53).astype('u1'), False),
    ]:
        raw = np.concatenate([infer(im[j : j + 8]) for j in range(0, len(ids), 8)])
        if flipped:
            raw = raw[:, FLIP]
            raw[:, :, 0] = 191 - raw[:, :, 0]
        raw[:, :, :2] = (raw[:, :, :2] - [96, 119]) * (scales[:, None, None] * 2.42 / 256) + xy[:, None]
        samples.append(raw)
    with dest.open('xb') as f:
        np.savez(f, scene=key, idx=ids, frames=frames, uv=np.array(samples, dtype='f'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'archive', 'poses', 'dest']:
        p.add_argument(name, type=Path)
    p.add_argument('key')
    p.add_argument('slot', type=int)
    observe(**vars(p.parse_args()))
