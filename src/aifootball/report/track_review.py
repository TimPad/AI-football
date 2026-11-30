"""Private, timestamped crops for reviewing identities along a track."""

import base64

import cv2
import numpy as np
import polars as pl

from aifootball.report.frames import grab_images

BOX = ('x1', 'y1', 'x2', 'y2')
TILE_W, TILE_H = 132, 178


def track_storyboards(video, tracks, index):
    wanted = {track['track_id']: track for track in index}
    if not wanted:
        return {}
    rows = tracks.filter(pl.col('track_id').is_in(list(wanted))).select('track_id', 'frame_id', 'ts', *BOX)
    requests = {}
    samples = {}
    for (track_id,), group in rows.sort('ts').group_by('track_id'):
        info = wanted[track_id]
        intervals = info['intervals']
        if len(intervals) > 3:
            # First and last observations plus the two sides of the longest interruption.
            gap = max(range(len(intervals) - 1), key=lambda i: intervals[i + 1][0] - intervals[i][1])
            selected = [intervals[i] for i in sorted({0, gap, gap + 1, len(intervals) - 1})]
            fractions = (0.5,)
        else:
            selected = intervals
            fractions = (0.05, 0.35, 0.65, 0.9, 0.99) if len(intervals) == 1 else (0.04, 0.5, 0.9)
        join = info.get('review_join_s')
        targets = [
            (start, end, [start + (end - start) * fraction for fraction in fractions]) for start, end in selected
        ]
        if join is not None:
            targets = [
                (intervals[0][0], intervals[-1][1], [join + dt for dt in (-1.5, -0.8, -0.35, -0.1, 0, 0.4, 0.9, 1.5)])
            ]
        keys = {}
        for start, end, points in targets:
            part = group.filter(pl.col('ts').is_between(start - 0.001, end))
            times = part['ts'].to_numpy()
            if not len(times):
                continue
            for time in points:
                row = part.row(int(np.argmin(abs(times - time))), named=True)
                key = f'{track_id}-{row["frame_id"]}'
                keys[key] = row['ts']
                requests[key] = {
                    'kind': 'thumb',
                    'frame_id': row['frame_id'],
                    'ts': row['ts'],
                    'box': [row[k] for k in BOX],
                }
        samples[track_id] = keys
    images = grab_images(video, requests)
    result = {}
    for track_id, keys in samples.items():
        present = [(images[k], at) for k, at in keys.items() if k in images]
        if len(present) < 2:
            continue
        sheet = np.full((TILE_H, len(present) * TILE_W, 3), 245, dtype=np.uint8)
        for i, (image, at) in enumerate(present):
            raw = base64.b64decode(image.split(',', 1)[1])
            crop = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            h, w = crop.shape[:2]
            scale = min((TILE_H - 26) / h, (TILE_W - 8) / w)
            resized = cv2.resize(crop, (max(1, round(w * scale)), max(1, round(h * scale))))
            h, w = resized.shape[:2]
            x = i * TILE_W + (TILE_W - w) // 2
            sheet[0:h, x : x + w] = resized
            tenths = round(at * 10)
            label = f'{tenths // 600}:{(tenths % 600) / 10:04.1f}'
            cv2.putText(sheet, label, (i * TILE_W + 24, TILE_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (25, 25, 25), 1)
        ok, encoded = cv2.imencode('.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if ok:
            result[track_id] = encoded.tobytes(), [at for _, at in present]
    return result
