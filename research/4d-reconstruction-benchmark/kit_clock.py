"""Locate second boundaries on reviewed, contiguous broadcast clock segments."""

import numpy as np


def infer_ticks(glyph, fps, start, end):
    """Use a crop of the final seconds digit, one grayscale image per frame.

    Anchors are reviewed cumulative seconds. Segment first on a score or
    period change, cuts and clock resets. A stopped clock has one reading.
    """
    crop = np.asarray(glyph, dtype=np.float32)
    if crop.ndim != 3 or not crop.size or not np.isfinite(crop).all():
        raise ValueError('Expected consecutive grayscale patches')
    if not (0 < fps <= 240 and type(start) is int and type(end) is int and 0 <= start <= end):
        raise ValueError('Invalid clock anchors or frame rate')
    count = end - start
    if count == 0:
        return [(0, start)]
    if count > len(crop) // fps + 2:
        raise ValueError('Split clock jumps or cuts into separate segments')
    delta = np.square(np.diff(crop, axis=0)).sum(axis=(1, 2))
    hits = []
    for i in np.argsort(-delta, kind='stable'):
        if all(abs(i - j) > round(0.64 * fps) for j in hits):
            hits.append(int(i))
            if len(hits) == count:
                break
    residual = max((float(x) for i, x in enumerate(delta) if i not in hits), default=0)
    if len(hits) != count or float(delta[hits[-1]]) <= 1.35 * residual:
        raise ValueError('Ambiguous clock transition, review the recording')
    return [(0, start), *((i + 1, start + n) for n, i in enumerate(sorted(hits), 1))]


def validate_clock(events, frame_count):
    """Validate the sparse timeline before packaging the public clip."""
    if not isinstance(events, list) or not events:
        raise ValueError('A reviewed scoreboard is required')
    previous = -1
    for event in events:
        if not isinstance(event, list) or len(event) != 5 or any(type(v) is not int for v in event):
            raise ValueError('Expected frame, half, home, away and time in seconds')
        frame, half, home, away, elapsed = event
        if not previous < frame < frame_count or (previous < 0 and frame != 0):
            raise ValueError('Scoreboard must start at zero and follow the source frames')
        if half not in (1, 2) or not (0 <= home <= 99 and 0 <= away <= 99 and 0 <= elapsed < 6000):
            raise ValueError('Invalid scoreboard value')
        previous = frame
    return events
