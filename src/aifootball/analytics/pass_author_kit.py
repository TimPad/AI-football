"""Match-local shirt, shorts and footwear classifier for passes with no named sender."""

import os
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import polars as pl


@dataclass(frozen=True)
class Kit:
    player_id: str | None = None
    confident: bool = False
    visible: bool = False


def bindings(frozen, opponents):
    """Use the original video track and time interval, including splits and temporary IDs."""
    result = defaultdict(list)
    for track in frozen['tracks']:
        tid = track['track_id']
        if player := frozen['assigned'].get(str(tid)):
            result[track.get('split_from', tid)].extend(
                (round(lo * 1000), round(hi * 1000), player) for lo, hi in track['intervals']
            )
    if opponents:
        for item in opponents['evidence']['bindings']:
            result[item['track_id']].append((item['start_ms'], item['end_ms'], item['player_id']))
    return result


@dataclass(frozen=True)
class Sample:
    ts: float
    track: int
    player: str | None
    box: tuple[int, int, int, int]
    confidence: float


def _samples(tracks, passes, assigned, roster):
    ticks = tracks['ts'].unique().sort().to_numpy()
    if not len(ticks):
        return []
    wanted = defaultdict(set)
    gallery = set()
    for row in passes:
        known = row.get('player_id')
        offsets = (-0.6, 0, 0.6) if known else np.arange(-3.2, 3.21, 0.2)
        for offset in offsets:
            t = ticks[np.argmin(abs(ticks - (row['start_ms'] / 1000 + offset)))]
            if known:
                gallery.add(t)
            else:
                wanted[t].add(row['track_id'])

    last = {}
    samples = []
    selected = tracks.filter(pl.col('ts').is_in(list(set(wanted) | gallery))).sort('ts', 'track_id')
    for ts, tid, x, y, right, bottom, conf in selected.select(
        'ts', 'track_id', 'x1', 'y1', 'x2', 'y2', 'conf'
    ).iter_rows():
        ms = round(ts * 1000)
        player = next((p for lo, hi, p in assigned.get(tid, ()) if lo <= ms < hi and p in roster), None)
        target = tid in wanted.get(ts, ())
        if not target and (not player or (ms - last.get(tid, -2000) < 520 and ts not in gallery) or conf < 0.42):
            continue
        if bottom - y < 55 or right - x < 14:
            continue
        last[tid] = ms
        box = max(0, round(x)), max(0, round(y)), round(right), round(bottom)
        samples.append(Sample(ts, tid, player, box, conf))
    return samples


def _embedder(models):
    from aifootball.perception.appearance import ENCODERS, TimmEmbedder

    hub = models or Path.home() / '.cache/huggingface/hub'
    if (hub / 'hf').is_dir():
        hub = hub / 'hf'
    if not (hub / f'models--timm--{ENCODERS["siglip"]}').is_dir():
        raise FileNotFoundError(f'Нет локальных весов SigLIP 2 в {hub}')
    previous = {k: os.environ.get(k) for k in ('HF_HUB_CACHE', 'HF_HUB_OFFLINE')}
    try:
        os.environ['HF_HUB_CACHE'] = str(hub.resolve())
        os.environ['HF_HUB_OFFLINE'] = '1'
        net = TimmEmbedder('siglip', hub)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    if net.device == 'mps':
        net.model.half()
    return net


def _extract(video, samples, models):
    import cv2
    import torch

    from aifootball.perception.appearance import INPUT, color_feature
    from aifootball.perception.frames import FrameReader

    net = _embedder(models)
    features = []
    colors = []
    previous = None
    with FrameReader(video) as reader, torch.inference_mode():
        for start in range(0, len(samples), 64):
            crops = []
            for sample in samples[start : start + 64]:
                if previous != sample.ts:
                    frame = reader.read(sample.ts)
                    if frame is None:
                        raise ValueError(f'Не найден кадр видео в {sample.ts} с')
                    previous = sample.ts
                left, top, right, bottom = sample.box
                crop = frame[top:bottom, left:right]
                if not crop.size:
                    raise ValueError(f'Рамка игрока вне видео в {sample.ts} с')
                colors.append(color_feature(crop))
                # Exclude the head from SigLIP. Colour histograms use bands of the original box.
                crops.append(cv2.resize(crop[round(0.16 * len(crop)) :], INPUT, interpolation=cv2.INTER_AREA))
            batch = torch.from_numpy(np.stack(crops)[:, :, :, ::-1].copy()).permute(0, 3, 1, 2)
            batch = batch.to(net.device, dtype=next(net.model.parameters()).dtype)
            z = net.model(batch / 127.5 - 1.0).float().cpu().numpy()
            features.append(z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8))
    return np.column_stack([np.vstack(features), np.vstack(colors) * 0.58]).astype(np.float32)


def _features(video, samples, models, cache):
    """Cache only visual vectors. Recompute labels from the current snapshot on every call."""
    if cache is None:
        return _extract(video, samples, models)
    stat = video.stat()
    digest = sha256(f'kit-v1:{video.resolve()}:{stat.st_size}:{stat.st_mtime_ns}'.encode())
    digest.update(np.asarray([(s.ts, s.track, *s.box) for s in samples], dtype='<f8').tobytes())
    key = digest.hexdigest()
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if data['key'].item() == key:
                return data['features']
    features = _extract(video, samples, models)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache.parent, delete=False) as f:
        try:
            np.savez(f, key=key, features=features)
            f.close()
            os.replace(f.name, cache)
        finally:
            Path(f.name).unlink(missing_ok=True)
    return features


def _classify(samples, features, labels, events):
    """Keep entire tracks out of their own training folds, even across a manual split."""
    tids = np.array([s.track for s in samples])
    ms = np.array([round(1000 * s.ts) for s in samples])
    conf = np.array([s.confidence for s in samples])
    index = {p: i for i, p in enumerate(labels)}
    y = np.array([index.get(s.player, -1) for s in samples])
    x = features - features.mean(axis=0)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-5)
    scores = np.zeros((len(x), len(labels)))
    votes = np.zeros_like(scores)
    for fold in range(5):
        train = (tids % 5 != fold) & (y >= 0) & (conf >= 0.50)
        test = tids % 5 == fold
        if not test.any() or train.sum() < 12 or len(np.unique(y[train])) < 2:
            continue
        z = x[train]
        targets = np.eye(len(labels), dtype=np.float32)[y[train]]
        weights = np.linalg.solve(z.T @ z + 0.65 * np.eye(z.shape[1], dtype=np.float32), z.T @ targets)
        linear = x[test] @ weights + targets.mean(0)
        similarity = x[test] @ z.T
        top = np.argpartition(similarity, -12, axis=1)[:, -12:]
        gaps = np.abs(ms[train][top] - ms[test, None])
        w = (0.55 + 0.45 * np.exp(-gaps / 45000)) * np.exp(np.take_along_axis(similarity, top, axis=1) * 9)
        votes[test] = (targets[top] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
        scores[test] = 0.70 * linear + 0.30 * votes[test]

    result = {}
    for row in events:
        delta = np.abs(ms - row['start_ms'])
        idx = (tids == row['track_id']) & (delta <= 2400) & (conf >= 0.27)
        if not idx.any():
            continue
        w = np.exp(-delta[idx] / 930) * np.minimum(1, conf[idx] / 0.8)
        avg = np.average(scores[idx], axis=0, weights=w)
        best, second = np.argsort(-avg)[:2]
        agree = np.average(scores[idx].argmax(1) == best, weights=w)
        confident = (
            round(float(avg[best]), 4) >= 0.42
            and round(float(avg[best] - avg[second]), 4) >= 0.18
            and round(float(agree), 4) >= 0.65
            and np.average(votes[idx], axis=0, weights=w).argmax() == best
        )
        result[row['id']] = Kit(labels[best], bool(confident), bool(delta[idx].min() <= 240 and idx.sum() >= 3))
    return result


def kit_matches(tracks, passes, assigned, roster, events, video, models, cache, *, return_gallery=False):
    """Optionally reuse these exact samples and features in the second pass."""
    gallery = None
    matches = {}
    if len(roster) >= 2:
        samples = _samples(tracks, passes, assigned, roster)
        if any(s.player for s in samples):
            features = _features(video, samples, models, cache)
            matches = _classify(samples, features, list(roster), events)
            if return_gallery:
                gallery = (samples, features)
    return (matches, gallery) if return_gallery else matches
