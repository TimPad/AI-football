"""Build a de-identified single-game pack. Keep raw images and training packs private."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from scripts.rank_switches import features_for_game

from aifootball.perception.frames import frame_time
from aifootball.perception.neural_crossings import crossing_windows
from aifootball.perception.teammate_switches import _overlap


def sample(rows):
    ids = rows['track_id'].to_numpy()
    t = rows['ts'].to_numpy()
    fr = rows['frame_id'].to_numpy()
    boxes = rows.select('x1', 'y1', 'x2', 'y2').to_numpy().astype(float)
    overlap, _, partner = _overlap(fr, ids, boxes, np.zeros(len(rows), int))
    boundary = np.flatnonzero((np.diff(t) > 0.14) & (np.diff(ids) == 0)) + 1
    ok = rows['role'].is_in(['player', 'goalkeeper']).fill_null(False).to_numpy()
    quality = rows['conf'].to_numpy() * np.exp(-3 * overlap)
    bins = (t * 5).astype('int64')
    ix = np.lexsort((-quality, bins, ids))
    best = ix[np.r_[True, (np.diff(ids[ix]) != 0) | (np.diff(bins[ix]) != 0)]]
    take = np.unique(np.r_[best, boundary, boundary - 1])
    take = take[ok[take]]
    return take[np.argsort(fr[take], kind='stable')], quality, overlap, partner


def supervision(track, t, ix, labels):
    """Mark the strongest example and its neighboring frames in a training match."""
    y = np.zeros(len(ix), np.int8)
    cuts = (
        np.flatnonzero((track[1:] == track[:-1]) & (labels[1:] >= 0) & (labels[:-1] >= 0) & (labels[:-1] != labels[1:]))
        + 1
    )
    for k in cuts:
        near = np.flatnonzero((track[ix] == track[k]) & (abs(t[ix] - t[k]) <= 0.115))
        if not len(near):
            continue
        y[near] = 1
        y[near[np.argmin(abs(t[ix[near]] - t[k]))]] = 2
    return y


def inputs(rows, features):
    idx, quality, overlap, partner = sample(rows)
    track = rows['track_id'].to_numpy()
    t = rows['ts'].to_numpy()
    f = features.filter(
        (pl.col('n_peak') > 0.11) | (pl.col('m_gap') > 0.06) | (pl.col('m_jump') > 0.12) | (pl.col('m_scale') > 0.25)
    )
    ix = f['row'].to_numpy().astype('int64')
    keys = ['track_id', 'frame_id', 'ts']
    if not len(ix) or not rows[ix].select(keys).equals(f.select(keys)):
        raise ValueError('Missing or inconsistent candidates')
    order, windows, other = crossing_windows(track, t, ix, idx, overlap, partner)
    fields = [
        'm_gap',
        'm_jump',
        'm_shorter',
        'm_scale',
        'm_min_ht',
        'm_edge',
        'm_min_conf',
        'm0.5_velocity',
        'm0.5_residual',
        'm1.2_residual',
        'm0.5_speed',
        'n_swap0.24',
        'n_swap0.65',
        'n_peak',
        'n_direct',
        'n_two',
        'a_contrast0.65',
        'a_ratio0.65',
        'a_contrast1.6',
        'a_jump',
        'a_shirt0.65',
        'a_head0.65',
        'a_shins0.65',
    ]
    raw = dict(
        ix=ix,
        ids=track[ix],
        ts=t[ix],
        other=other,
        quality=quality[idx].astype('float32'),
        order=order,
        windows=windows,
        **{k: f[k].to_numpy() for k in fields},
    )
    return idx, raw


def crops(video, rows, destination):
    """Decode in presentation order. Reject a recording with a shifted clock."""
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
    last = -1
    starts = [0]
    try:
        if not cap.isOpened():
            raise ValueError('Cannot open video')
        with destination.open('xb') as out:
            for frame, t, x, y, u, v in rows.select('frame_id', 'ts', 'x1', 'y1', 'x2', 'y2').iter_rows():
                if frame < 0 or frame < last:
                    raise ValueError('Crops must be in frame order')
                if frame != last:
                    while last < frame:
                        if not cap.grab():
                            raise ValueError('Missing frame')
                        last += 1
                    ok, image = cap.retrieve()
                    if not ok:
                        raise ValueError('Decode failed')
                if abs(frame_time(cap) - t) > 0.00015:
                    raise ValueError('Frame timestamp mismatch')
                a, b, c, d = map(round, (x, y, u, v))
                if not (0 <= a < c <= image.shape[1] and 0 <= b < d <= image.shape[0]):
                    raise ValueError('Box outside the recording')
                pixel = cv2.resize(image[b:d, a:c], (48, 96), interpolation=cv2.INTER_LINEAR)
                ok, jpg = cv2.imencode('.jpg', pixel, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    raise ValueError('Crop encoding failed')
                out.write(jpg)
                starts.append(out.tell())
    finally:
        cap.release()
    return np.array(starts, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tracks', type=Path, required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--meta', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--assignments', type=Path, help='Training only. JSON map of review track keys to player UUIDs')
    parser.add_argument('--output', type=Path, default=Path('inputs'))
    args = parser.parse_args()
    if not args.name.isidentifier() or args.name == 'final':
        parser.error('Choose a unique recording key')
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    prefix = args.output / args.name
    if any((args.output / (args.name + ext)).exists() for ext in ('.jpgs', '-offset.npy', '-raw.npz', '-train.npz')):
        raise FileExistsError(prefix)
    rows = pl.read_parquet(args.tracks).sort('track_id', 'ts')
    meta = json.loads(args.meta.read_text())
    features = features_for_game(rows, args.video, meta)
    idx, raw = inputs(rows, features)
    raw['source_sha256'] = np.asarray(meta['source_sha256'])
    offsets = crops(args.video, rows[idx], prefix.with_suffix('.jpgs'))
    np.save(str(prefix) + '-offset.npy', offsets)
    np.savez_compressed(str(prefix) + '-raw.npz', **raw)
    if args.assignments:
        table = {int(k): v for k, v in json.loads(args.assignments.read_text()).items() if v}
        if not table or not set(table).issubset(set(rows['review_track_id'])):
            raise ValueError('Assignments do not match review keys')
        players = {k: i for i, k in enumerate(sorted(set(table.values())))}
        labels = np.array([players.get(table.get(k), -1) for k in rows['review_track_id']], np.int32)
        y = supervision(rows['track_id'].to_numpy(), rows['ts'].to_numpy(), raw['ix'], labels)
        np.savez_compressed(str(prefix) + '-train.npz', labels=labels[idx], y=y)


if __name__ == '__main__':
    main()
