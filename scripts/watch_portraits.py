"""Reproduce reviewed, match-specific player screenshots from the original recording.

A private selection pins the player, source frame, crop and exact reviewed JPEG.
Only content hashes and regenerated thumbnails reach the static video view.
"""

import hashlib
import json

import cv2
import numpy as np
import polars as pl

from aifootball.perception.frames import FrameReader


def portrait_paths(option, base, out):
    if not isinstance(option, dict) or set(option) != {'file', 'video', 'artifacts'}:
        raise ValueError('Invalid video_portraits option')
    paths = {}
    for key, name in option.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Missing portrait source')
        path = (base / name).resolve()
        if path.is_relative_to(out.resolve()):
            raise ValueError('Keep portrait sources outside the public export')
        paths[key] = path
    return paths


def portrait_jpeg(frame, crop):
    """Square head-and-shoulders shot. Lighten underexposed footage without synthesising detail."""
    if not isinstance(crop, list) or len(crop) != 3 or any(type(v) is not int for v in crop):
        raise ValueError('Invalid portrait crop')
    x, y, size = crop
    if size < 24 or min(x, y) < 0 or y + size > frame.shape[0] or x + size > frame.shape[1]:
        raise ValueError('Portrait crop outside video')
    image = frame[y : y + size, x : x + size]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    center = gray[size // 4 : 2 * size // 3, size // 3 : 2 * size // 3]
    gamma = np.clip(np.median(center) / 110, 0.58, 1)
    if gamma < 1:
        image = cv2.LUT(image, np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8))
    square = cv2.resize(image, (160, 160), interpolation=cv2.INTER_AREA if size > 160 else cv2.INTER_CUBIC)
    ok, encoded = cv2.imencode('.jpg', square, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        raise ValueError('Could not encode match frame')
    return encoded.tobytes()


def _assigned(snapshot, bindings, pid, tid, ms):
    if any(w['player_id'] == pid and w['track_id'] == tid and w['start_ms'] <= ms < w['end_ms'] for w in bindings):
        return True
    return any(
        t.get('split_from', t['track_id']) == tid
        and snapshot['assigned'].get(str(t['track_id'])) == pid
        and any(round(start * 1000) <= ms < round(end * 1000) for start, end in t['intervals'])
        for t in snapshot['tracks']
    )


def _check_head(box, crop):
    x, y, size = crop
    x1, y1, x2, y2 = (box[k] for k in ('x1', 'y1', 'x2', 'y2'))
    height = y2 - y1
    if not (x1 <= x + size / 2 <= x2 and y1 <= y + size / 2 <= y1 + 0.32 * height and size <= 0.62 * height):
        raise ValueError('Portrait is not centered on the selected player')


def export_portraits(paths, result, snapshot, scoring, bindings, periods):
    selected = json.loads(paths['file'].read_bytes())
    artifacts = paths['artifacts']
    meta = json.loads((artifacts / 'meta.json').read_bytes())
    video = snapshot['video']
    source = video['sha256']
    if (
        selected.get('match_id') != snapshot['match_id']
        or selected.get('run_id') != result.manifest['run_id']
        or selected.get('source_sha256') != source
        or meta.get('source_sha256') != source
        or meta.get('context_hash') != result.manifest['context_hash']
        or meta.get('camera_profile_id') != result.manifest['camera_profile_id']
        or not selected.get('frames')
    ):
        raise ValueError('Incompatible portrait selection or tracking data')
    with paths['video'].open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != source:
            raise ValueError('Wrong portrait recording')

    players = {r['player_id'] for r in scoring['items']}
    requested = {}
    seen = set()
    for row in selected['frames']:
        pid, tid, ms = row['player_id'], row['track_id'], row['ms']
        if (
            pid not in players
            or pid in seen
            or type(tid) is not int
            or type(ms) is not int
            or not any(a <= ms / 1000 < b for a, b in periods)
            or not _assigned(snapshot, bindings, pid, tid, ms)
            or (tid, ms) in requested
        ):
            raise ValueError('Unverified or duplicate player frame')
        seen.add(pid)
        requested[tid, ms] = row

    boxes = (
        pl.read_parquet(artifacts / 'tracks.parquet', columns=['ts', 'track_id', 'x1', 'x2', 'y1', 'y2'])
        .with_columns(ms=(pl.col('ts') * 1000).round().cast(pl.Int64))
        .filter(pl.col('ms').is_in(sorted({ms for _, ms in requested})))
        .sort('ts')
    )
    portraits = {}
    images = {}
    with FrameReader(paths['video']) as frames:
        for box in boxes.iter_rows(named=True):
            row = requested.get((box['track_id'], box['ms']))
            if not row:
                continue
            frame = frames.read(box['ts'])
            if frame is None or frame.shape[:2] != (video['height'], video['width']):
                raise ValueError('Missing source frame')
            jpeg = portrait_jpeg(frame, row['crop'])
            _check_head(box, row['crop'])
            digest = hashlib.sha256(jpeg).hexdigest()
            if digest != row.get('sha256') or digest in images or row['player_id'] in portraits:
                raise ValueError('Duplicate or unreviewed portrait')
            portraits[row['player_id']] = digest
            images[digest] = jpeg
    if portraits.keys() != seen:
        raise ValueError('Missing portrait observation')
    scoring['video_portraits'] = portraits
    return images
