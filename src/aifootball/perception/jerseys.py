"""Private number evidence for *dark* jerseys. No recognition of faces or names."""

import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def torso(crop):
    h, w = crop.shape[:2]
    reach = min(round(0.13 * h), round(0.44 * w))
    return crop[round(0.16 * h) : round(0.42 * h), w // 2 - reach : w // 2 + reach]


def dark_kit(crop):
    """Reject bright opponents inside a nominally dark track, even after a team switch."""
    h, w = crop.shape[:2]
    mid = crop[round(0.18 * h) : round(0.48 * h), round(0.28 * w) : round(0.72 * w)]
    return float((cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY) < 92).mean()) >= 0.55


def print_quality(crop):
    """Prefer repeated vertical strokes within the shirt over a single edge to the court."""
    h, w = crop.shape[:2]
    if h < 110 or not 0.19 * h <= w <= 0.85 * h or not dark_kit(crop):
        return 0.0
    m = cv2.resize(torso(crop).max(axis=2), (40, 40)).astype(np.float32)
    # Separately normalise low-contrast outlines and coloured ink.
    lo, hi = np.partition(m.ravel(), [320, 1440])[[320, 1440]]
    span = hi - lo
    if span < 12:
        return 0.0
    a = np.clip((m - lo) / span, 0, 1)
    diff = a[7:35, 4:-2] - a[7:35, 2:-4]
    # Two sides of the glyph should both have visible edges.
    pos = np.sort(diff, axis=1)
    strokes = np.minimum(pos[:, -1] + pos[:, -2], -pos[:, 0] - pos[:, 1])
    return float(strokes.mean() * min(1, h / 175))


def panels(img):
    h, w = img.shape[:2]
    area = torso(img)
    # Preserve colour when the contrast is sufficient.
    raw = area[round(0.21 * len(area)) :]
    yield cv2.resize(raw, (64, 48))
    # Stretch dark red, grey and outlined prints on black material.
    ink = area.max(axis=2)
    lo, hi = np.partition(ink.ravel(), [ink.size // 5, int(0.9 * ink.size)])[[ink.size // 5, int(0.9 * ink.size)]]
    x = np.clip((ink.astype(np.float32) - lo) * 240 / max(12, int(hi) - int(lo)), 0, 255).astype(np.uint8)
    yield cv2.cvtColor(cv2.resize(x[round(0.20 * len(x)) :], (64, 48)), cv2.COLOR_GRAY2BGR)


def decode_ctc(scores, chars):
    """Count a frame only once. Never strip distracting text or convert '03' to '3'."""
    for i, seq in enumerate(scores.argmax(axis=2)):
        keep = [j for j, v in enumerate(seq) if v and (not j or v != seq[j - 1])]
        if 0 < len(keep) <= 2:
            text = ''.join(chars[seq[j]] for j in keep)
            if re.fullmatch('[0-9]{1,2}', text):
                yield i, text, float(min(scores[i, j, seq[j]] for j in keep))


class ShirtReader:
    """Optional local PP-OCRv4 recogniser. Requires the ONNX with its character table."""

    def __init__(self, path: Path):
        import onnxruntime as rt

        opts = rt.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = rt.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
        self.chars = [''] + self.session.get_modelmeta().custom_metadata_map['character'].splitlines() + [' ']

    def read(self, samples, *, limit=3500):
        """samples maps (track_id, video_ms) to a BGR crop, and can be lazy."""
        best = defaultdict(list)
        for tid, t in samples:
            q = print_quality(samples[tid, t])
            if q > 0.15:
                best[tid, t // 4000].append((q, (tid, t)))
        ranked = sorted((v for group in best.values() for v in sorted(group, reverse=True)[:3]), reverse=True)[:limit]
        for offset in range(0, len(ranked), 16):
            keys = [key for _, key in ranked[offset : offset + 16]]
            images = [panel for key in keys for panel in panels(samples[key])]
            tensor = np.asarray(images, np.float32).transpose(0, 3, 1, 2) / 127.5 - 1
            scores = self.session.run(None, {self.session.get_inputs()[0].name: tensor})[0]
            choices = defaultdict(dict)
            for i, text, score in decode_ctc(scores, self.chars):
                if score >= 0.9:
                    bucket = choices[keys[i // 2]]
                    bucket[text] = max(bucket.get(text, 0.0), score)
            for (tid, t), options in choices.items():
                if len(options) == 1:
                    text, score = next(iter(options.items()))
                    yield dict(
                        track_id=tid, ms=t, number=text, confidence=round(score, 5), ink=ink_height(samples[tid, t])
                    )


def kit_descriptor(crop):
    """Histograms for separate parts of the kit. No head, absolute court coordinates or clock."""
    img = cv2.resize(crop, (48, 120), interpolation=cv2.INTER_AREA)
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    # Coarse colour bins plus separate red/blue/green accents in the shadows.
    code = np.select(
        [v < 29, (s < 60) & (v > 153), s < 52, (h <= 7) | (h > 168), h <= 23, h <= 41, h <= 91, h <= 112, h <= 143],
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        default=9,
    )
    parts = []
    for y, end, x in [(22, 56, 11), (22, 49, 3), (58, 77, 9), (79, 99, 7), (100, 120, 0)]:
        for view, size in [(code, 10), (v // 42, 7)]:
            region = view[y:end, x : 48 - x]
            parts.append(np.sqrt(np.bincount(region.ravel(), minlength=size) / region.size))
    return np.concatenate(parts).astype(np.float32)


def ink_height(img):
    """Discard tiny chest logos and contours clipped by the side of the crop."""
    m = cv2.resize(torso(img).max(axis=2), (48, 48))
    lo, hi = np.percentile(m, [20, 90])
    mask = (m > lo + 0.45 * (hi - lo)).astype(np.uint8)
    boxes = cv2.connectedComponentsWithStats(mask, connectivity=8)[2][1:]
    keep = [
        h
        for x, y, w, h, area in boxes
        if 2 <= x
        and x + w < 47
        and 0.15 < h / 48 < 0.95
        and 0.12 < w / h < 1.6
        and 10 < y + h * 0.5 < 39
        and area >= 22
    ]
    return int(max(keep, default=0))
