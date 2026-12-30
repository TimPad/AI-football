"""Frame-local duplicate removal and a shared, immutable appearance mask."""

import numpy as np
import polars as pl

from aifootball.perception.camera_motion import BOX


def _pairs(frame, box):
    # Enumerate only the upper triangle of each frame, without a video-wide self join.
    for step in range(1, len(frame)):
        a = np.flatnonzero(frame[:-step] == frame[step:])
        if not len(a):
            break
        b = a + step
        near = (box[a, 0] < box[b, 2]) & (box[b, 0] < box[a, 2]) & (box[a, 1] < box[b, 3]) & (box[b, 1] < box[a, 3])
        a, b = a[near], b[near]
        if not len(a):
            continue
        x, y = box[a], box[b]
        area = (np.minimum(x[:, 2:], y[:, 2:]) - np.maximum(x[:, :2], y[:, :2])).prod(1)
        union = (x[:, 2:] - x[:, :2]).prod(1) + (y[:, 2:] - y[:, :2]).prod(1) - area
        yield a, b, area / np.maximum(union, 1e-8)


def deduplicate(people):
    if not len(people):
        return people
    ranked = people.with_row_index('_order').sort(
        ['frame_id', 'conf', *BOX], descending=[False, True, False, False, False, False]
    )
    reject = np.zeros(len(ranked), bool)
    duplicates = []
    for a, b, iou in _pairs(ranked['frame_id'].to_numpy(), ranked.select(BOX).to_numpy()):
        mask = iou >= 0.92
        duplicates.extend(zip(a[mask], b[mask]))
    for a, b in sorted(duplicates):
        if not reject[a]:
            reject[b] = True
    return ranked.filter(~reject).sort('_order').drop('_order')


def contact_mask(rows, detections=None):
    """Include people without a confirmed ID. Geometry is in video pixels."""
    keys = ['frame_id', *BOX]
    all_people = (
        rows if detections is None else deduplicate(detections.filter(pl.col('cls') == 'person').sort('frame_id'))
    )
    people = all_people.select(keys).sort('frame_id')
    xy = people.select(BOX).to_numpy()
    wh = xy[:, 2:] - xy[:, :2]
    torso = np.column_stack((xy[:, :2] + wh * [0.3, 0.2], xy[:, :2] + wh * [0.7, 0.5]))
    covered = np.zeros(len(people), bool)
    for i, j, iou in _pairs(people['frame_id'].to_numpy(), xy):
        for a, b in ((i, j), (j, i)):
            area = (np.minimum(torso[a, 2:], xy[b, 2:]) - np.maximum(torso[a, :2], xy[b, :2])).clip(min=0).prod(1)
            covered[a] |= (iou > 0.30) | (area > 0)
    flags = people.with_columns(block=pl.Series(covered)).unique(keys)
    return rows.select(keys).join(flags, on=keys, how='left', maintain_order='left')['block'].fill_null(True).to_numpy()


def visibility(rows, detections=None):
    """Rows are sorted by track, then time. Reacquire after 3 clean observations."""
    contact = contact_mask(rows, detections)
    ids = rows['track_id'].to_numpy()
    ts = rows['ts'].to_numpy()
    blocked = contact | ~np.isfinite(rows.select('torso_l', 'torso_a', 'torso_b').to_numpy()).all(1)
    blocked |= ~rows['in_pitch'].fill_null(False).to_numpy() | (rows['conf'].to_numpy() < 0.35)
    restart = blocked.copy()
    restart[1:] |= (ids[1:] == ids[:-1]) & (np.diff(ts) > 0.18)
    hold = restart.copy()
    for k in (1, 2):
        hold[k:] |= restart[:-k] & (ids[k:] == ids[:-k])
    return np.where(blocked, 'occluded', np.where(hold, 'recovering', 'clean'))
