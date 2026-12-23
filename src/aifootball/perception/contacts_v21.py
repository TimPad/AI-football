"""Bounded review of V20 contacts and full-match detector outages. No identity assignments."""

from pathlib import Path

import cv2
import numpy as np
import polars as pl

from aifootball.perception import contacts_v20 as v20
from aifootball.perception.contact_appearance import appearance, colour_run, sample
from aifootball.perception.contact_flow import scan, single_part


def bound(item, source, times, parts):
    """Keep a unique contiguous target fragment of the source side when evidence straddles a cut."""
    if len(times) != len(item['support']) or len(times) < 2:
        return None
    ids = [single_part(parts, item['candidate'], [t]) for t in times]
    if None in ids:
        return None
    if len(set(ids)) == 1:
        return item
    keep = [i for i, p in enumerate(ids) if p[1] == source[1]]
    if (
        source[1] not in ('A', 'B')
        or len(keep) < 2
        or keep != list(range(keep[0], keep[-1] + 1))
        or len({ids[i] for i in keep}) != 1
        or any(p[1] not in ('A', 'B') for p in ids)
    ):
        return None
    return dict(
        item,
        support=[item['support'][i] for i in keep],
        start=round(item['start'] + times[keep[0]] - times[0], 4),
        end=round(item['end'] + times[keep[-1]] - times[-1], 4),
    )


def return_run(obs, lab, src, mask):
    """Only restore the visible *inside* of a gap. The source must have come back."""
    if not (mask['leader'] and mask['sam'] >= 0.6 and mask['sam_gap'] > 0.1 and mask['rev'] >= 0.5):
        return None
    t, _, k, x, y, r, b, _ = obs.T
    s = np.flatnonzero(k == src)
    d = np.flatnonzero(k == mask['track_id'])
    pos = np.flatnonzero((np.diff(t[s]) >= 0.6) & (np.diff(t[s]) <= 3) & (t[s][1:] >= -0.6) & (t[s][1:] <= 0))
    if len(pos) != 1:
        return None
    i, j = s[pos[0] : pos[0] + 2]
    pre = s[(t[s] >= t[i] - 1.6) & (t[s] <= t[i])]
    mid = d[(t[d] > t[i]) & (t[d] < t[j]) & (t[d] >= -1.601)]
    post = s[(t[s] >= 0.15) & (t[s] <= 1.35)]
    other = d[(t[d] >= 0.15) & (t[d] <= 1.35)]
    if min(map(len, (pre, post, other))) < 4 or len(mid) < 6 or t[mid[-1]] - t[mid[0]] < 0.25:
        return None
    if t[j] - t[mid[-1]] > 0.14 or np.diff(t[mid]).max() > 0.14:
        return None
    last = mid[-1]
    shift = np.hypot((x[j] + r[j] - x[last] - r[last]) * 0.5, b[j] - b[last])
    if shift > 0.4 * min(b[j] - y[j], b[last] - y[last]):
        return None
    first, middle, back, rival = (np.median(lab[q], axis=0) for q in (pre, mid, post, other))
    if (
        max(np.linalg.norm(first - back), np.linalg.norm(first - middle), np.linalg.norm(back - middle)) > 30
        or np.linalg.norm(middle - rival) < 55
        or np.mean(np.linalg.norm(lab[mid] - middle, axis=1) < 40) < 0.8
    ):
        return None
    return v20.Suggestion('before_return', float(t[mid[0]]), float(t[mid[-1]]))


def separated(obs, src, dst, late):
    """A stable exchange is a review cue only once both boxes have cleared each other."""
    t, f, k, x, _, r, _, _ = obs.T
    u, v = (np.flatnonzero(k == key) for key in (src, dst))
    _, i, j = np.intersect1d(f[u], f[v], return_indices=True)
    s, d = u[i], v[j]
    good = (t[s] >= late.start - 0.00055) & (t[s] <= late.end + 0.00055) & ((x[s] >= r[d]) | (x[d] >= r[s]))
    if not good.any():
        return None
    # Require an uninterrupted run, including the final observation.
    span = np.flatnonzero((t[s] >= t[s][good][0]) & (t[s] <= late.end + 0.00055))
    times = t[s[span]]
    if (
        len(times) < 4
        or not good[span].all()
        or np.diff(times).max() > 0.1
        or abs(times[-1] - late.end) > 0.00055
        or np.sum((t[v] >= times[0]) & (t[v] <= times[-1])) != len(span)
    ):
        return None
    return v20.Suggestion('late', float(times[0]), float(times[-1]))


def extra(cap, tracks, event, at, locks, parts):
    eligible = v20.eligible_candidates(event, at, locks)
    if not eligible:
        return None, None
    ids = {event.source, *event.context, *(m['track_id'] for m in event.candidates)}
    obs, hist, patch = sample(cap, tracks, at, ids)
    torso = patch[:, 9:25, 7:17]
    lab = cv2.cvtColor(torso.reshape(-1, 10, 3), cv2.COLOR_BGR2LAB).reshape(torso.shape)
    lab = np.median(lab, axis=(1, 2))
    options = []
    for mask in eligible:
        src, dst = event.source, mask['track_id']
        if src not in obs[:, 2] or dst not in obs[:, 2]:
            continue
        z = appearance(obs, hist, src, dst)
        z['colour'] = colour_run(obs, patch, src, dst)
        late = v20.propose(z, mask, [], extended=True)
        for proposal in (
            return_run(obs, lab, src, mask),
            separated(obs, src, dst, late) if late and late.kind == 'after' else None,
        ):
            if proposal and (item := v20.supported(proposal, dst, obs)):
                options.append(item)
    if len(options) != 1:
        return None, 'ambiguous' if options else None
    item = options[0]
    start, end = at + item['start'], at + item['end']
    src, dst = event.source, item['candidate']
    if any(key in (src, dst) and min(start, at) - 1.05 <= ts <= max(end, at) + 1.05 for key, ts in locks):
        return None, 'protected'
    local = tracks.filter(pl.col('ts').is_between(min(at, start) - 0.00055, max(at, end) + 0.00055))
    source = local.filter(pl.col('track_id') == src)['ts'].to_list()
    target = local.filter(pl.col('track_id') == dst, pl.col('frame_id').is_in(item['support']))['ts'].to_list()
    if item['kind'] == 'before_return':
        if any(start - 0.00055 <= t <= end + 0.00055 for t in source):
            return None, 'source_visible'
        source.append(at + float(obs[(obs[:, 2] == src) & (obs[:, 0] < item['start']), 0].max()))
    original = single_part(parts, src, source)
    continuation = single_part(parts, dst, target)
    if not original or not continuation or original[1] not in ('A', 'B') or original[1] != continuation[1]:
        return None, 'boundary_or_side'
    return item, None


def refine(video: Path, tracks: pl.DataFrame, contacts: list[v20.Contact], parts: dict):
    """Use V20 as a frozen control. Keep cues in separate fields with their actual temporal scope."""
    tracks = tracks.sort('ts', 'track_id')
    baseline = v20.refine(video, tracks, contacts)
    times = dict(
        tracks.filter(pl.col('frame_id').is_in([c.frame for c in contacts]))
        .select('frame_id', 'ts')
        .unique()
        .iter_rows()
    )
    locks = [(c.source, times[c.frame]) for c in contacts if c.status != 'review']
    reserved = list(locks)
    decisions = []
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
    try:
        if not cap.isOpened():
            raise OSError(f'Cannot open video: {video}')
        for event, base in zip(contacts, baseline, strict=True):
            at = times[event.frame]
            original = single_part(parts, event.source, [at])
            if not original:
                raise ValueError(f'No unique source fragment at frame {event.frame}')
            item = base['suggestion']
            supplement = reason = None
            if item:
                support = tracks.filter(
                    pl.col('track_id') == item['candidate'], pl.col('frame_id').is_in(item['support'])
                )
                if support['frame_id'].to_list() != item['support']:
                    raise ValueError('Missing or duplicate support frames')
                item = bound(item, original, support['ts'].to_list(), parts)
                if item != base['suggestion']:
                    reason = 'clipped' if item else 'boundary'
            elif event.previous is None:
                supplement, reason = extra(cap, tracks, event, at, locks, parts)
            target = (item or supplement or {}).get('candidate', event.previous)
            if target is not None:
                reserved.extend([(event.source, at), (target, at)])
            decisions.append(dict(control=base, team=original[1], at=at, review=item, extra=supplement, reason=reason))
        outages = scan(cap, tracks, parts, reserved)
        return dict(version='V21', decisions=decisions, outages=outages)
    finally:
        cap.release()
