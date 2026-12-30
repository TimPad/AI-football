"""Additional check along the straight chord between consecutive skinned frames."""

import numpy as np
from ball_flight import RADIUS, norm


def chord(relative0, relative1):
    """Minimum distance to any moving boot vertex within an exposure interval."""
    motion = relative1 - relative0
    phase = np.clip(-(relative0 * motion).sum(2) / np.maximum(1.0e-12, (motion**2).sum(2)), 0.0, 1.0)
    mid = relative0 + motion * phase[:, :, None]
    length = norm(mid)
    row = np.arange(len(mid))
    col = length.argmin(1)
    return length[row, col] - RADIUS, phase[row, col], mid[row, col] / length[row, col, None].clip(0.0001)


def sweep(boots, ball):
    where = {(t, p, s): i for i, (t, p, s) in enumerate(zip(boots.t, boots.track, boots.side, strict=True))}
    ii = np.array([i for (t, p, s), i in where.items() if (t + 1, p, s) in where], int)
    jj = np.array([where[boots.t[i] + 1, boots.track[i], boots.side[i]] for i in ii], int)
    d = ball[boots.t, None] - boots.vertices
    gap, phase, normal = chord(d[ii], d[jj])
    return ii, jj, gap, phase, normal
