"""Resample missing leg observations in fast track fragments. No pixels are exported."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from heading_film import source_frames
from kit_motion import norm, read, segments, smooth


def inferencer(model, points=17):
    import onnxruntime as rt

    opts = rt.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    sess = rt.InferenceSession(str(model), opts, providers=['CPUExecutionProvider'])
    name = sess.get_inputs()[0].name

    def infer(tiles):
        x = (np.array(tiles, dtype='f') - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]
        u, v = sess.run(None, {name: np.ascontiguousarray(x.transpose(0, 3, 1, 2), dtype='f')})
        a, b = u[:, :points], v[:, :points]
        return np.stack([a.argmax(-1) / 2, b.argmax(-1) / 2, np.minimum(a.max(-1), b.max(-1))], axis=2)

    return infer


def scan(local, archive, out, k, infer):
    src = local / 'shadow57'
    data = json.loads((src / f'data/{k}.js').read_bytes()[15:-2])
    m = np.array(read(src / f'meta/{k}.json'))
    w = np.load(src / f'palm/{k}.npy')
    d = np.load(local / f'worldfit/observed/{k}.npz')
    ids = np.load(local / f'restore/candidate/{k}.npz')['idx']
    missing = np.ones(len(m), bool)
    missing[ids] = (d['valid'][:, 9:13].sum(1) < 3) | d['rejected']
    fps = data['fps']
    speed = np.zeros(len(m))
    for ix in segments(m, w):
        if len(ix) < 8:
            continue
        speed[ix] = norm(np.gradient(smooth(w[ix, 23, :3, 3], 0.09 * fps), axis=0)) * fps
    cam = d['P'][m[:, 0]]
    center = w[:, 23, :3, 3]
    projected = (cam[:, :, :3] @ center[:, :, None])[:, :, 0] + cam[:, :, 3]
    xy = projected[:, :2] / projected[:, 2:]
    scale = norm((cam[:, 1, :3] - xy[:, 1, None] * cam[:, 2, :3]) / projected[:, 2:])
    keep = (
        (speed > 2.65)
        & missing
        & (scale > 31)
        & (scale < 370)
        & (xy[:, 0] > 12)
        & (xy[:, 0] < 1908)
        & (xy[:, 1] > 18)
        & (xy[:, 1] < 1040)
    )
    ix = np.flatnonzero(keep)
    pts = np.zeros((len(ix), 17, 3))
    if len(ix):
        at = m[ix, 0]
        tiles = []
        for i, fr in source_frames(archive, k, data, int(at.min()), int(at.max())):
            where = np.flatnonzero(at == i)
            if not len(where):
                continue
            img = fr.to_ndarray(format='rgb24')
            for j in where:
                f = ix[j]
                s = 256 / (scale[f] * 2.33)
                x, y = [96, 119] - xy[f] * s
                tiles.append(cv.warpAffine(img, np.array([[s, 0, x], [0, s, y]]), (192, 256)))
        for j in range(0, len(ix), 8):
            pts[j : j + 8] = infer(tiles[j : j + 8])
        pts[:, :, :2] = (pts[:, :, :2] - [96, 119]) * (scale[ix, None, None] * 2.33 / 256) + xy[ix, None]
    np.savez(out / f'{k}.npz', idx=ix, uv=pts)
    print(k, len(ix), flush=True)


if __name__ == '__main__':
    local, archive, out = map(Path, sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    cv.setNumThreads(1)
    infer = inferencer(archive / 'auto10/rtmw.onnx')
    for k in sorted(read(local / 'shadow57/index.json'), key=lambda k: (k not in sys.argv[4:], k)):
        if not (out / f'{k}.npz').exists():
            scan(local, archive, out, k, infer)
