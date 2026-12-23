"""Look for short detector outages across the entire match. Only report visible evidence."""

from itertools import pairwise

import cv2
import numpy as np
import polars as pl

from aifootball.perception.frames import frame_time

LAB = ['torso_l', 'torso_a', 'torso_b']
BOX = ['x1', 'y1', 'x2', 'y2']


def sequence(cap, frame, start, end):
    """Use actual timestamps, including the frames without any boxes."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame - 110))
    images = []
    times = []
    while cap.grab():
        ts = frame_time(cap)
        if ts < start - 0.00055:
            continue
        if ts > end + 0.00055:
            break
        ok, image = cap.retrieve()
        if not ok:
            raise OSError('Cannot decode motion evidence')
        images.append(
            cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        )
        times.append(ts)
    if not times or abs(times[0] - start) > 0.00055 or abs(times[-1] - end) > 0.00055:
        raise ValueError('Gap endpoints do not align with video')
    return images


def transport(images, box, top, bottom):
    """Follow a grid on the player, rejecting points whose reverse flow disagrees."""
    x, y, r, b = np.array(box) * 0.5
    grid = np.mgrid[0.25:0.75:7j, top:bottom:9j].reshape(2, -1).T
    points = (grid * [r - x, b - y] + [x, y]).astype(np.float32)
    # Move the grid by the median displacement at each step. This keeps the grid
    # on the torso when individual features disappear in motion blur.
    for first, second in pairwise(images):
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(first, second, points, None, winSize=(21, 21))
        back, valid, _ = cv2.calcOpticalFlowPyrLK(second, first, moved, None, winSize=(21, 21))
        good = (ok[:, 0] == 1) & (valid[:, 0] == 1) & (np.linalg.norm(back - points, axis=1) < 3)
        if good.sum() < 10:
            return points[:0]
        shift = np.median((moved - points)[good], axis=0)
        points = points + shift
    return points * 2


def hits(points, box):
    x, y, r, b = box
    return int(np.sum((points[:, 0] >= x) & (points[:, 0] <= r) & (points[:, 1] >= y) & (points[:, 1] <= b)))


def match_flow(cap, left, right, src, dst):
    """Demand evidence for a transfer in both directions and compare to staying in the same box."""
    common = np.intersect1d(right[src][:, 0], right[dst][:, 0])
    if len(common) < 4:
        return None
    t = common[len(common) // 2]
    first = left[src][len(left[src]) // 2]
    same = right[src][right[src][:, 0] == t][0]
    dest = right[dst][right[dst][:, 0] == t][0]
    images = sequence(cap, int(first[1]), first[0], t)
    a, b, c = first[-4:], same[-4:], dest[-4:]

    def region(top, bottom):
        fw = transport(images, a, top, bottom)
        bw = transport(reversed(images), c, top, bottom)
        return dict(forward=hits(fw, c), backward=hits(bw, a), stay=hits(fw, b))

    return dict(torso=region(0.25, 0.58), hips=region(0.45, 0.75), focus=int(dest[1]))


def anchors(rows, at, before):
    result = {}
    for key in np.unique(rows[:, 2]):
        group = rows[rows[:, 2] == key]
        edge = group[-1 if before else 0, 0]
        if (
            len(group) >= 5
            and abs(edge - at) <= 0.12
            and np.median(group[:, 3]) >= 0.55
            and np.isfinite(group).all()
            and np.max(np.diff(group[:, 0])) <= 0.14
        ):
            result[int(key)] = group
    return result


def outages(tracks):
    """Extract 360 ms on either side of a 0.4 to 1.6 s interruption of all detections."""
    a = tracks.sort('ts').select('ts', 'frame_id', 'track_id', 'conf', *LAB, *BOX).to_numpy()
    stamps = np.unique(a[:, 0])
    for i in np.flatnonzero((np.diff(stamps) >= 0.4 - 1e-6) & (np.diff(stamps) <= 1.6 + 1e-6)):
        before, after = stamps[i : i + 2]
        lo, mid, hi = np.searchsorted(a[:, 0], [before - 0.36001, after, after + 0.36001])
        yield float(before), float(after), anchors(a[lo:mid], before, True), anchors(a[mid:hi], after, False)


def pairs(left, right, starts, after):
    """Require a substantial kit change on a surviving track and a plausible new track."""

    def colour(rows):
        return np.median(rows[:, 4:7], axis=0)

    for src in sorted(left.keys() & right.keys()):
        old = colour(left[src])
        change = np.linalg.norm(old - colour(right[src]))
        if change < 45:
            continue
        for dst in sorted(right.keys() - left.keys()):
            if starts[dst] >= after and np.linalg.norm(old - colour(right[dst])) < min(32, change * 0.5):
                yield src, dst


def single_part(parts, track, times):
    """Fail closed at cuts or missing/overlapping organizer intervals."""
    seen = set()
    for t in times:
        matches = [(key, side) for lo, hi, key, side in parts.get(track, []) if lo <= t < hi]
        if len(matches) != 1:
            return None
        seen.add(matches[0])
    return seen.pop() if len(seen) == 1 else None


def verified(flow):
    # The 63 points describe one translated grid, not 63 independent votes.
    # A crossing can obscure the torso. In this case require reverse agreement
    # at both heights and a bidirectional match on the lower region.
    if flow is None:
        return False
    torso, hips = flow['torso'], flow['hips']
    if max(torso['stay'], hips['stay']) >= 16 or torso['backward'] < 32:
        return False
    return torso['forward'] >= 32 or min(hips['forward'], hips['backward']) >= 32


def scan(cap, tracks: pl.DataFrame, parts, locks):
    """Return audit counts and new review cues. Never synthesize a box during the outage."""
    starts = dict(tracks.group_by('track_id').agg(pl.col('ts').min()).iter_rows())
    roles = dict(tracks.select('track_id', 'role').unique().group_by('track_id').agg('role').iter_rows())
    checks = []
    total = 0
    for before, after, left, right in outages(tracks):
        total += 1
        for src, dst in pairs(left, right, starts, after):
            check = dict(before=before, after=after, source=src, candidate=dst, frame=int(left[src][-1, 1]))
            checks.append(check)
            a = single_part(parts, src, np.r_[left[src][:, 0], right[src][:, 0]])
            b = single_part(parts, dst, right[dst][:, 0])
            if not a or not b:
                check['status'] = 'boundary'
                continue
            if a[1] not in ('A', 'B') or a[1] != b[1] or roles[src] != ['player'] or roles[dst] != ['player']:
                check['status'] = 'side_or_role'
                continue
            if any(k in (src, dst) and before - 1.05 <= t <= after + 1.05 for k, t in locks):
                check['status'] = 'protected'
                continue
            flow = match_flow(cap, left, right, src, dst)
            check.update(flow=flow, team=a[1], source_review=a[0], candidate_review=b[0])
            if not verified(flow):
                check['status'] = 'motion'
                continue
            check.update(
                status='review',
                support=right[dst][:, 1].astype(int).tolist(),
                start=round(float(right[dst][0, 0] - before), 4),
                end=round(float(right[dst][-1, 0] - before), 4),
            )
    proposals = [q for q in checks if q['status'] == 'review']
    for q in proposals:
        if any(
            other is not q
            and other['before'] == q['before']
            and (q['source'] == other['source'] or q['candidate'] == other['candidate'])
            for other in proposals
        ):
            q['status'] = 'ambiguous'
    return dict(count=total, checks=checks)
