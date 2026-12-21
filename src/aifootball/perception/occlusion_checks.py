"""Veto weak one-track cuts without using a roster or the manual boundaries."""

import cv2
import numpy as np


def _kit(patches):
    """Circular hue histograms for jersey, centre of chest and shorts.

    Keep the mass of chromatic pixels. A single coloured sleeve against a
    nearly neutral background is not sufficient evidence for the same kit.
    """
    hsv = cv2.cvtColor(patches.reshape(-1, 512, 3), cv2.COLOR_BGR2HSV).reshape(patches.shape)
    hue, sat, value = hsv.transpose(3, 0, 1, 2).astype(float)
    weight = np.clip((sat - 70) / 65, 0, 1) * np.clip((value - 30) / 30, 0, 1)
    distance = abs((hue[..., None] / 10 - np.arange(18) + 9) % 18 - 9)
    bins = np.maximum(0, 1 - distance) * weight[..., None]
    return np.stack([bins[:, a:b, c : 16 - c].mean((0, 1, 2)) for a, b, c in [(4, 14, 2), (4, 11, 4), (14, 22, 3)]])


def _sharpness(patches):
    gray = cv2.cvtColor(patches.reshape(-1, 16, 3), cv2.COLOR_BGR2GRAY).reshape(-1, 32, 16)
    return np.mean([cv2.Laplacian(p, cv2.CV_32F).std() for p in gray])


def contact_rejection(before, after, old, new, confidence):
    """Both sequences start at the contact and run outwards at detector rate."""
    a, b = old[0], new[0]
    height = max(1.0, a[3] - a[1], b[3] - b[1])
    dx = (a[0] + a[2] - b[0] - b[2]) * 0.5 / height
    top, bottom = np.hypot(dx, (a[1::2] - b[1::2]) / height)
    width_before = np.median(old[:5, 2] - old[:5, 0])
    width_after = np.median(new[:5, 2] - new[:5, 0])
    width_ratio = width_after / max(1.0, width_before)
    if min(len(before), len(after)) <= 3:
        brief = before if len(before) < len(after) else after
        if confidence < 0.65 and _sharpness(brief) < 35:
            return 'blurred_edge'
        # A weak detection spanning two bodies rarely identifies the new one.
        # A distant reacquisition is not a merged silhouette.
        if abs(dx) < 1:
            abrupt = (b[2] - b[0]) > 1.4 * (a[2] - a[0]) and b[3] - b[1] >= a[3] - a[1]
            wide = max(width_ratio, 1 / max(width_ratio, 0.01)) > 1.35
            if (confidence < 0.45 and wide) or (confidence < 0.50 and abrupt):
                return 'merged_edge'

    left, right = _kit(before), _kit(after)
    jersey, centre, _ = np.minimum(left, right).sum(1)
    visible = min(left[0].sum(), right[0].sum())
    change, _, lower_change = abs(left - right).sum(1)
    same = jersey >= 0.10 and centre >= 0.10 and (jersey >= 0.25 or jersey >= 0.65 * visible)
    # When a box shrinks around an unoccluded half, a fixed top or foot
    # position is more informative than a jump in the centre of the box.
    if bottom < 0.08 and top > 0.25 and b[1] > a[1] and np.minimum(left[2], right[0]).sum() > 0.40:
        return 'anchored_crop'
    if same and top < 0.10 and bottom > 0.25 and confidence < 0.55:
        return 'anchored_crop'
    if max(top, bottom) < 0.08 and jersey >= 0.10 and centre >= 0.10 and change < 0.4:
        return 'stationary_box'
    if same:
        # Distinguish a lasting change of shorts from freshly revealed legs.
        # A closer teammate can cover the entire old silhouette. A matching
        # shirt is inconclusive if both the head and the feet move outwards.
        if a[1] - b[1] > 0.15 * height and b[3] - a[3] > 0.15 * height and confidence >= 0.50:
            return None
        clipped = jersey >= 0.25 and (b[2] - b[0]) < 0.55 * (a[2] - a[0])
        if lower_change < 0.50 or clipped or (min(len(before), len(after)) <= 3 and confidence < 0.5):
            return 'kit_continuity'
    return None
