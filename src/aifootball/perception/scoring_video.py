"""Re-measure the ball in short live windows on broadcasts with coarse ball detections."""

from pathlib import Path

import cv2
import numpy as np

from aifootball.perception.ball_detect import cover_tiles, merge_tile_boxes, yolo_predict


def live_windows(board, replays, spans):
    """The scoreboard can lag a replay. Scan before both; do not score replays twice."""
    windows = []
    markers = [row['t_s'] for row in board['goals']]
    if markers:
        markers.extend(a for a, _ in replays)
    for begin, end in spans:
        for t in sorted(markers):
            lo, hi = max(begin, t - (22 if replays else 35)), min(end, t + 0.5)
            if hi <= lo:
                continue
            if windows and windows[-1][1] >= lo:
                windows[-1][1] = max(windows[-1][1], hi)
            else:
                windows.append([lo, hi])
    return windows


def measure(video: Path, weights: Path, registration, windows, replays):
    """Keep the original video clock. Decode all frames, including short one-touch finishes."""
    from aifootball.perception.detect import pick_device

    predict = yolo_predict(weights, 1088, 0.075, pick_device())
    frames = registration.filter(registration['status'] == 'ok').sort('ts')
    ts = frames['ts'].to_numpy()
    ids = frames['frame_id'].to_numpy()
    if not len(ts):
        return
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError('Не удалось открыть запись для проверки голов')
    try:
        for lo, hi in windows:
            if not cap.set(cv2.CAP_PROP_POS_MSEC, lo * 1000):
                raise ValueError('Не удалось перейти к фрагменту записи')
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if t > hi:
                    break
                if t < lo or any(a <= t <= b for a, b in replays):
                    continue
                j = int(np.searchsorted(ts, t))
                k = min((max(j - 1, 0), min(j, len(ts) - 1)), key=lambda i: abs(ts[i] - t))
                if abs(t - ts[k]) > 0.022:
                    continue
                h, w = image.shape[:2]
                origins = cover_tiles((0, 0, w, h), 1088, w, h)
                pred = predict([image[y : y + 1088, x : x + 1088] for x, y in origins])
                boxes = np.vstack([b + np.array([x, y, x, y]) for (b, _), (x, y) in zip(pred, origins, strict=True)])
                scores = np.concatenate([c for _, c in pred])
                boxes, scores = merge_tile_boxes(boxes, scores)
                for (x1, y1, x2, y2), conf in zip(boxes, scores, strict=True):
                    yield int(ids[k]), float(t), float((x1 + x2) / 2), float((y1 + y2) / 2), float(conf)
    finally:
        cap.release()
