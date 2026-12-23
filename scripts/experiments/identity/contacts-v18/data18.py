import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
V = Path('../contacts-v17')
E = json.loads((V / 'kit/updated.json').read_text())


def key(n):
    return E[n - 1]['id']


def path(n, i):
    return str(V / 'kit' / key(n) / f'{i:04}.jpg')


def result(n):
    return json.loads((V / 'downloaded/results' / (key(n) + '.json')).read_text())


def box(f, i):
    return next((b for b in f['boxes'] if b[0] == i), None)


def crop(img, b):
    l, t, r, d = map(round, b[1:5])
    return img[t:d, l:r]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def local(n):
    return Path(f'cache/v{n:03}.npz')


@lru_cache(8)
def views(n):
    a = np.load(local(n))
    return {(int(k), int(i)): v for (k, i), v in zip(a['index'], a['features'].astype(np.float32), strict=True)}
