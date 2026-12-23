"""Generate review signals and a separate, conservative identity stream. No organizer writes."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scripts.rank_switches import identity_tracks
from scripts.retrack_crossings import pack

from aifootball.perception.neural_crossings import shortlist


def reciprocal_pairs(events, ids, ts):
    """Match two independent swaps. Require sustained observations in all four branches."""
    pairs = []
    for a in events:
        for b in events:
            if a['track_id'] >= b['track_id'] or abs(a['ts'] - b['ts']) > 0.5:
                continue
            if a['continuation'] != b['track_id'] or b['continuation'] != a['track_id']:
                continue
            pairs.append((a, b))
    used = {}
    selected = []
    for a, b in sorted(pairs, key=lambda p: -min(x['score'] for x in p)):
        pivot = (a['ts'] + b['ts']) / 2
        for event in (a, b):
            k = event['track_id']
            if any(abs(t - pivot) <= 2.8 for t in used.get(k, ())):
                break
            delta = ts[ids == k] - pivot
            if any(
                np.sum((delta * sign >= 0.15) & (delta * sign <= 1.6)) < 5
                or not np.any((delta * sign >= 0.4) & (delta * sign <= 1.6))
                for sign in (-1, 1)
            ):
                break
        else:
            for event in (a, b):
                used.setdefault(event['track_id'], []).append(pivot)
            selected.append((a, b))
    return selected


def contact_frame(rows, left, right, center):
    """Choose one frame for both paths by minimizing the discontinuity of both boxes.

    Require a strict improvement over the original assignment. Only adjacent
    observations are compared. Frames with no detection on one side are allowed.
    """
    contact = rows.filter(pl.col('segment_id').is_in([left, right]) & ((pl.col('ts') - center).abs() <= 1.6))
    t = contact['ts'].to_numpy()
    segments = contact['segment_id'].to_numpy()
    boxes = contact.select('x1', 'y1', 'x2', 'y2', 'torso_l', 'torso_a', 'torso_b').to_numpy().astype(float)
    boxes[:, 4:] *= 0.5

    def cost(i, j):
        return np.linalg.norm(boxes[i] - boxes[j])

    best, at = 0, None
    for ts in np.unique(t[abs(t - center) <= 0.25]):
        prev = [np.flatnonzero((segments == s) & (t < ts)) for s in (left, right)]
        after = [np.flatnonzero((segments == s) & (t >= ts)) for s in (left, right)]
        if any(len(part) == 0 for part in prev + after):
            continue
        a, b = [part[-1] for part in prev]
        c, d = [part[0] for part in after]
        delta = cost(a, c) + cost(b, d) - cost(a, d) - cost(b, c)
        if delta > best:
            best, at = delta, float(ts)
    # A long outage makes a comparison of adjacent boxes unreliable. Use
    # the first returning observation of the missing branch instead.
    if at is None:
        for s in (left, right):
            times = t[segments == s]
            resume = times[1:][np.diff(times) > 0.5]
            if np.any(abs(resume - center) <= 0.25):
                return float(resume[np.argmin(abs(resume - center))])
    return at


def review(rows, raw, output, previous, *, exhaustive=False):
    """Use only detector information until the proposals and pairs have been frozen."""
    ids = rows['track_id'].to_numpy()
    ts = rows['ts'].to_numpy()
    if not np.array_equal(ids[raw['ix']], raw['ids']) or not np.array_equal(ts[raw['ix']], raw['ts']):
        raise ValueError('Draft and neural inputs refer to different observations')
    events = shortlist(raw, output, previous)
    if exhaustive:
        candidates = shortlist(raw, output, previous, limit=len(raw['ix']))
        for x in candidates:
            if x['channel'] == 'exchange' and not any(
                y['track_id'] == x['track_id'] and abs(y['ts'] - x['ts']) <= 1 for y in events
            ):
                events.append(x)
    pairs = reciprocal_pairs(events, ids, ts)
    seg = rows['segment_id'].to_numpy()
    excluded = rows['exclude_from_identity'].to_numpy()
    starts = np.flatnonzero((ids[1:] == ids[:-1]) & (seg[1:] != seg[:-1])) + 1
    for event in events:
        i = int(raw['ix'][event['index']])
        who, t = ids[i], ts[i]
        event.update(frame_id=rows['frame_id'][i], team=rows['review_team'][i], paired=False, linked=False)
        event['protected'] = bool(
            event['team'] not in ('A', 'B')
            or np.any((ids[starts] == who) & (np.abs(ts[starts] - t) <= 1))
            or np.any((ids == who) & (np.abs(ts - t) <= 1) & excluded)
        )
    links = []
    # Swap the outgoing portions at a single time. Separate time cuts could put
    # two observations into one path on the very same frame.
    paths = seg.copy()
    for a, b in sorted(pairs, key=lambda p: p[0]['ts'] + p[1]['ts']):
        a['paired'] = b['paired'] = True
        if a['protected'] or b['protected']:
            continue
        pivot = (a['ts'] + b['ts']) / 2
        left, right = [int(seg[raw['ix'][v['index']]]) for v in (a, b)]
        if left == right:
            continue
        if any(
            np.any((ids == event['track_id']) & (abs(ts - pivot) <= 1.6) & (seg != current))
            for event, current in ((a, left), (b, right))
        ):
            continue
        pivot = contact_frame(rows, left, right, pivot)
        if pivot is None:
            continue
        # A player can encounter another occlusion on an already exchanged
        # track. Compose mappings in time order, without reusing a path.
        old_left, old_right = [int(paths[np.flatnonzero(seg == s)[-1]]) for s in (left, right)]
        a['linked'] = b['linked'] = True
        paths[(seg == left) & (ts >= pivot)] = old_right
        paths[(seg == right) & (ts >= pivot)] = old_left
        links.append(dict(at=pivot, tracks=[a['track_id'], b['track_id']], segments=[left, right]))
    # Preserve the source and review IDs alongside the new path for auditing.
    identity = (
        identity_tracks(rows.with_columns(pl.Series('_path', paths)))
        .with_columns(pl.col('_path').alias('track_id'))
        .drop('_path')
    )
    if identity.select(pl.struct('track_id', 'frame_id').is_duplicated().any()).item():
        raise ValueError('Overlapping observations in identity path')
    return events, links, identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft', type=Path, required=True, help='v8 draft with protected boundaries')
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--previous', type=Path, help='JSON list of automatic track_id and ts proposals')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--all-exchanges', action='store_true', help='Also inspect lower ranked mutual swaps')
    args = parser.parse_args()
    rows = pl.read_parquet(args.draft).sort('track_id', 'ts')
    previous = rows.filter(pl.col('split_reason') != 'manual').select('track_id', 'ts').rows()
    if args.previous:
        previous = [(p['track_id'], p['ts']) for p in json.loads(args.previous.read_text())]
    events, links, identity = review(
        rows, pack(args.raw), pack(args.predictions), previous, exhaustive=args.all_exchanges
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'review.json').write_text(json.dumps(dict(events=events, links=links), indent=2))
    identity.write_parquet(args.output / 'identity.parquet')


if __name__ == '__main__':
    main()
