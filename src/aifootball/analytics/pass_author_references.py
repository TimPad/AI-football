"""Compare long, continuous views of a sender with other tracks in the same match."""

from collections import defaultdict

import numpy as np
import polars as pl

from .pass_author_kit import Sample, _features


def _segment(tracks, event):
    """Stop at a visibility gap. A reused track number need not be the same person."""
    at = event['start_ms'] / 1000
    tid = event['track_id']
    nearby = tracks.filter((pl.col('track_id') == tid) & pl.col('ts').is_between(at - 24, at + 24)).sort('ts')
    segments = []
    for t, x, y, right, bottom, conf in nearby.select('ts', 'x1', 'y1', 'x2', 'y2', 'conf').iter_rows():
        if conf < 0.45 or bottom - y < 70 or right - x < 16:
            continue
        if not segments or t - segments[-1][-1].ts > 0.48:
            segments.append([])
        box = max(0, round(x)), max(0, round(y)), round(right), round(bottom)
        segments[-1].append(Sample(t, tid, None, box, conf))

    def gap(segment):
        return min(abs(s.ts - at) for s in segment)

    closest = min(segments, key=gap, default=[])
    if not closest or gap(closest) > 0.25:
        return []
    samples = []
    for sample in closest:
        if not samples or sample.ts - samples[-1].ts >= 0.19:
            samples.append(sample)
    return samples


def _unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)


def _references(track, similarities, reviewed_tracks):
    """Count each physical track at most once per player, excluding the entire query track."""
    votes = defaultdict(list)
    checked = []
    for (tid, player), score in similarities:
        if tid == track:
            continue
        score = round(float(score), 4)
        votes[player].append(score)
        if reviewed_tracks.get(tid) == player:
            checked.append(dict(track_id=tid, player_id=player, score=score))
    scores = [(round(float(np.mean(sorted(v, reverse=True)[:3])), 4), p) for p, v in votes.items() if len(v) >= 3]
    top = sorted(scores, reverse=True)[:2]
    prior = sorted(checked, key=lambda a: -a['score'])[:3]
    return top, prior


def compare_tracks(events, tracks, gallery, reviewed_tracks, video, models, cache):
    samples, features = gallery
    groups = defaultdict(list)
    for i, sample in enumerate(samples):
        if sample.player and sample.confidence >= 0.5:
            groups[sample.track, sample.player].append(i)
    groups = {pair: idx for pair, idx in groups.items() if len(idx) >= 3}
    if not groups:
        return {}
    segments = {row['id']: _segment(tracks, row) for row in events}
    # A track can contain several events. Decode each crop once, but only use each
    # event's own continuous segment, even when two 48-second windows overlap.
    batch = sorted({s for seq in segments.values() for s in seq}, key=lambda s: (s.ts, s.track))
    if not batch:
        return {}
    center = features[[i for idx in groups.values() for i in idx]].mean(axis=0)
    gallery_unit = _unit(features - center)
    reference = _unit(np.stack([gallery_unit[idx].mean(axis=0) for idx in groups.values()]))
    query = _unit(_features(video, batch, models, cache) - center)
    lookup = {s: i for i, s in enumerate(batch)}
    out = {}
    for key, segment in segments.items():
        if len(segment) < 3:
            continue
        view = _unit(query[[lookup[s] for s in segment]].mean(axis=0))
        pairs = zip(groups, reference @ view, strict=True)
        top, prior = _references(segment[0].track, pairs, reviewed_tracks)
        out[key] = dict(samples=len(segment), top=top, prior=prior)
    return out
