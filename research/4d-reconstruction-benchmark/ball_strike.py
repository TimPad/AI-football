"""Preserve low contacts under overlap, using the pre-contact track and visible endpoints."""

from dataclasses import dataclass

import numpy as np
from ball_continuous import window
from ball_flight import RADIUS, norm, project, runs
from ball_sweep import sweep
from scipy.ndimage import maximum_filter1d


@dataclass
class Guide:
    height: np.ndarray
    strength: np.ndarray
    projection: np.ndarray
    contacts: np.ndarray


def guidance(x, st, ref, cam, uv, boots, ids, fps):
    height = np.nan_to_num(x[:, 2], nan=RADIUS)
    strength = np.zeros(len(x))
    projections = project(cam, ref)
    selected = np.zeros(len(boots.t), bool)
    selected[ids] = True
    gap = boots.nearest(x)[0]
    for a, b in runs(st == 1):
        if a == 0 or b >= len(x) or b - a > fps * 0.2 or not (st[[a - 1, b]] == 2).all():
            continue
        r = ref[a - 1 : b + 1]
        if not np.isfinite(r).all() or r[:, 2].max() > 0.17 or gap[a:b].min() > 0.11:
            continue
        if not np.isfinite(uv[[a - 1, b]]).all() or np.max(norm(uv[[a - 1, b]] - projections[[a - 1, b]])) > 14.0:
            continue
        # Trust a low reference only if a later boot constraint introduced a peak.
        lift = x[a:b, 2] - ref[a:b, 2]
        if lift.max() < 0.06 or lift.mean() < 0.045 or np.max(x[a:b, 2]) < np.max(x[[a - 1, b], 2]) + 0.025:
            continue
        fraction = np.arange(1, b - a + 1) / (b - a + 1)
        ends = (1 - fraction) * r[0, 2] + fraction * r[-1, 2]
        low = 0.65 * r[1:-1, 2] + 0.35 * ends
        height[a:b] = np.maximum(low, RADIUS)
        strength[a:b] = 1300.0
    return Guide(height, strength, projections, selected)


def guided(x, st, cam, uv, boots, guide, important, fps):
    old = boots.closest(x)[0]
    edges = sweep(boots, x)
    focus = guide.strength > 0
    focus[boots.t[guide.contacts]] = True
    active = np.zeros(len(x), bool)
    y = x.copy()
    for a, b in runs(maximum_filter1d(focus, 9) & np.isfinite(x).all(1) & (st > 0)):
        y[a:b] = window(x, st, cam, uv, boots, old, edges, active, important, fps, a, b, guide=guide)
    return y


def refine(m, w, x, st, ref, cam, uv, model, pair, geometry, source, important, ids, fps):
    from kit_arc_knee import balanced

    guide = guidance(x, st, ref, cam, uv, source, ids, fps)
    q = balanced(m, w, x[:, [0, 2, 1]], cam[:, :, [0, 2, 1, 3]], fps, model, pair)
    b = geometry(q)
    y = guided(x, st, cam, uv, b, guide, important, fps)
    return y, q, guide
