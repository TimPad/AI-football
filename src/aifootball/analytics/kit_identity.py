"""Experimental, match-local kit identities. Does not confirm or mutate any roster."""

import re
from collections import Counter, defaultdict
from uuid import UUID, uuid5

import numpy as np
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize


def _projection(x, keys):
    """Emphasise features shared within tracks but not between simultaneous players.

    Track continuity is a weak training signal only. Never assign all the minutes of a track.
    """
    by_track = defaultdict(list)
    for i, (tid, _) in enumerate(keys):
        by_track[tid].append(i)
    pairs = []
    for group in by_track.values():
        for j, i in enumerate(group):
            for step in (4, 8, 13, 16):
                if j + step < len(group):
                    other = group[j + step]
                    if keys[other, 1] - keys[i, 1] < 11500:
                        pairs.append((i, other))
    order = np.argsort(keys[:, 1])
    i, j = order[:-1], order[1:]
    simultaneous = (keys[j, 0] != keys[i, 0]) & (keys[j, 1] - keys[i, 1] <= 180)
    if len(pairs) < 100 or simultaneous.sum() < 100:
        return None
    left, right = np.asarray(pairs).T
    cov = x.T @ x / len(x)
    same = x[left].T @ x[right] / len(left)
    different = x[j[simultaneous]].T @ x[i[simultaneous]] / simultaneous.sum()
    delta = same - different
    vals, axes = eigh(
        (delta + delta.T) * 0.5, cov + np.eye(len(cov)) * 0.003, subset_by_index=[max(0, len(cov) - 24), len(cov) - 1]
    )
    if vals[-2] < 0.25:
        return None
    return axes * np.maximum(vals, 0) ** 1.5


def _windows(keys):
    by_track = defaultdict(list)
    for i, (tid, _) in enumerate(keys):
        by_track[tid].append(i)
    for tid, indices in by_track.items():
        for span in np.split(indices, np.flatnonzero(np.diff(keys[indices, 1]) > 900) + 1):
            for group in np.array_split(span, max(1, round(len(span) / 7))):
                if len(group) >= 3:
                    yield int(tid), group


def _co_visible_split(parent, refined, samples, keys):
    """Two kit variants seen simultaneously are unlikely to be the same person."""
    membership = (refined @ parent.T).argmax(axis=1)
    votes = samples @ refined.T
    nearest = votes.argmax(axis=1)
    seen = defaultdict(set)
    for i, mode in enumerate(nearest):
        if votes[i, mode] > 0.60:
            seen[mode].add(int(keys[i, 1]) // 500)
    for i, p in enumerate(membership):
        for j in range(i):
            if membership[j] != p:
                continue
            common = len(seen[i] & seen[j])
            if common >= 20 and common >= 0.05 * min(len(seen[i]), len(seen[j])):
                return True
    return False


def _modes(x, samples, keys):
    # The roster length often just counts placeholder rows. Estimate modes from footage.
    candidates = {}
    for k in range(4, min(15, len(x) // 20) + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(x)
        centroids = normalize(model.cluster_centers_)
        y = (x @ centroids.T).argmax(axis=1)
        if len(set(y)) != k:
            continue
        quality = silhouette_score(x, y, metric='cosine', sample_size=1200, random_state=42)
        candidates[k] = (quality, centroids)
    if not candidates:
        return None
    k = max(candidates, key=lambda k: candidates[k][0])
    quality, centers = candidates[k]
    if quality < 0.45:
        return None
    if k + 1 in candidates:
        refined_quality, refined = candidates[k + 1]
        if refined_quality >= max(0.45, quality - 0.02) and _co_visible_split(centers, refined, samples, keys):
            return refined_quality, refined
    return quality, centers


def number_hints(readings, intervals, *, strict=False):
    """Require independent tracks, full-size ink and a clear winner for a single kit."""
    modes = defaultdict(list)
    for segment in intervals:
        modes[segment['track_id']].append(segment)
    by_frame = defaultdict(set)
    full_size = set()
    for r in readings:
        value = r['number']
        if not isinstance(value, str) or not re.fullmatch('[0-9]{1,2}', value):
            raise ValueError('Expected one or two printed digits')
        if type(r['confidence']) not in (int, float):
            raise ValueError('Expected numeric OCR score')
        if not 0.9 <= r['confidence'] <= 1:
            continue
        tid, t = r['track_id'], r['ms']
        for seg in modes[tid]:
            if seg['start_ms'] <= t < seg['end_ms']:
                by_frame[seg['mode'], tid, t].add(value)
                if r['ink'] >= 16:
                    full_size.add((tid, t))
    votes = defaultdict(lambda: defaultdict(set))
    support = defaultdict(set)
    for (mode, tid, t), options in by_frame.items():
        if len(options) == 1:
            number = next(iter(options))
            support[mode, number].add(tid)
            if (tid, t) in full_size:
                votes[mode][number].add((tid, t))
    accepted = {}
    for mode, candidates in votes.items():
        ranked = sorted(candidates, key=lambda s: len(candidates[s]), reverse=True)
        number = ranked[0]
        hits = candidates[number]
        if len(hits) < 4 or len(support[mode, number]) < 2:
            continue
        if len(ranked) > 1 and len(hits) < 1.5 * len(candidates[ranked[1]]):
            continue
        if strict and (
            len({tid for tid, _ in hits}) < 2 or (len(ranked) > 1 and len(hits) < 4 * len(candidates[ranked[1]]))
        ):
            continue
        accepted[mode] = number
    duplicates = Counter(accepted.values())
    return {k: v for k, v in accepted.items() if duplicates[v] == 1}


def _resolve_overlaps(windows):
    """Keep the stronger observation, or neither when two similar kits are indistinguishable."""
    by_mode = defaultdict(list)
    for w in windows:
        by_mode[w['mode']].append(w)
    accepted = []
    for candidates in by_mode.values():
        ordered = sorted(candidates, key=lambda w: w['start_ms'])
        conflict = set()
        for i, a in enumerate(ordered):
            for j in range(i + 1, len(ordered)):
                b = ordered[j]
                if b['start_ms'] >= a['end_ms']:
                    break
                if a['strength'] < b['strength'] + 0.08:
                    conflict.add(i)
                if b['strength'] < a['strength'] + 0.08:
                    conflict.add(j)
        accepted.extend(w for i, w in enumerate(ordered) if i not in conflict)
    return sorted(accepted, key=lambda w: (w['track_id'], w['start_ms']))


def propose(keys, embeddings, colors, dark, tracks, *, keeper_tracks=(), extra=None):
    """One match and one side. Inputs sorted by video time, sampled about every 600 ms."""
    keys = np.asarray(keys)
    if keys.ndim != 2 or keys.shape[1] != 2 or keys.dtype.kind not in 'iu':
        raise ValueError('Expected integer (track_id, ms) pairs')
    if len({tuple(k) for k in keys}) != len(keys) or np.any(np.diff(keys[:, 1]) < 0):
        raise ValueError('Duplicate or unordered observations')
    if any(len(x) != len(keys) for x in (embeddings, colors, dark)):
        raise ValueError('Inconsistent observation count')
    if len(keys) < 300:
        return [], {}
    appearance = np.hstack(
        [normalize(embeddings - embeddings.mean(axis=0)), 1.18 * normalize(colors - colors.mean(axis=0))]
    )
    projection = _projection(appearance, keys)
    if projection is None:
        return [], {}
    y = normalize(appearance @ projection)
    chunks = list(_windows(keys))
    if len(chunks) < 80:
        return [], {}
    x = normalize(np.array([y[idx].mean(axis=0) for _, idx in chunks]))
    fit = _modes(x, y, keys)
    if fit is None:
        return [], {}
    quality, centers = fit
    if extra is not None:
        more, visual, kit, eligible = extra
        other = np.hstack([normalize(visual - embeddings.mean(axis=0)), 1.18 * normalize(kit - colors.mean(axis=0))])
        keys = np.vstack((keys, more))
        if len(set(map(tuple, keys))) != len(keys):
            raise ValueError('Duplicate dense observation')
        order = np.argsort(keys[:, 1], kind='stable')
        y = np.vstack((y, normalize(other @ projection)))[order]
        keys = keys[order]
        dark = np.concatenate((dark, eligible))[order]
    votes = y @ centers.T
    result = []
    # Distinct goalkeeper kits can be light. Require a pattern on several keeper tracks.
    keeper_modes = defaultdict(set)
    for (tid, _), row in zip(keys, votes, strict=True):
        if tid in keeper_tracks and row.max() >= 0.75:
            keeper_modes[int(row.argmax())].add(int(tid))
    by_track = defaultdict(list)
    for i, (tid, _) in enumerate(keys):
        if tid in tracks:
            by_track[int(tid)].append(i)
    for tid, frames in by_track.items():
        for indices in np.split(frames, np.flatnonzero(np.diff(keys[frames, 1]) > 750) + 1):
            for offset, i in enumerate(indices):
                local = indices[np.abs(keys[indices, 1] - keys[i, 1]) <= 1250]
                if len(local) < 3:
                    continue
                pooled = votes[local].mean(axis=0)
                mode = int(pooled.argmax())
                strength = float(pooled[mode])
                if strength < 0.53 or strength - np.partition(pooled, -2)[-2] < 0.18:
                    continue
                if (votes[local].argmax(axis=1) == mode).sum() < 0.6 * len(local):
                    continue
                if votes[i, mode] < 0.2 or votes[i].max() - votes[i, mode] > 0.15:
                    continue
                if dark[local].mean() < 0.5 and len(keeper_modes[mode]) < 3:
                    continue
                t = int(keys[i, 1])
                for lo, hi in tracks[tid]:
                    if not lo <= t < hi:
                        continue
                    start = max(t - 300, lo)
                    end = min(t + 300, hi)
                    if offset:
                        start = max(start, int((keys[indices[offset - 1], 1] + t) // 2))
                    if offset + 1 < len(indices):
                        end = min(end, int((keys[indices[offset + 1], 1] + t) // 2))
                    result.append(
                        dict(track_id=tid, start_ms=start, end_ms=end, mode=mode, strength=round(strength, 4))
                    )
                    break
    return _resolve_overlaps(result), dict(modes=len(centers), silhouette=round(float(quality), 4))


def make_identities(match_id, run_id, side, intervals, readings, roster=(), *, occupied=None):
    """Private candidates only. Names must come from a verified number on this match sheet."""
    if side not in ('home', 'away'):
        raise ValueError('Invalid side')
    match_id, run_id = str(UUID(str(match_id))), str(UUID(str(run_id)))
    intervals, readings = list(intervals), list(readings)
    roster = [p | {'player_id': str(UUID(str(p['player_id'])))} for p in roster]
    occupied = occupied or {}
    groups = defaultdict(list)
    for item in intervals:
        groups[item['mode']].append(item)
    numbers = number_hints(readings, intervals)
    for_roster = number_hints(readings, intervals, strict=True)
    sheet = defaultdict(list)
    for p in roster:
        if p['side'] != side or p.get('match_id') != str(match_id):
            raise ValueError('Wrong roster')
        if p.get('shirt_number') is not None:
            sheet[str(p['shirt_number'])].append(p)
    unique = Counter(str(p['player_id']) for p in roster)
    aliases = []
    hints = []
    bindings = []
    for mode, group in sorted(groups.items()):
        group.sort(key=lambda w: (w['track_id'], w['start_ms']))
        if len({w['track_id'] for w in group}) < 3:
            continue
        number = numbers.get(mode)
        possible = sheet.get(number, [])
        verified = (
            number is not None
            and for_roster.get(mode) == number
            and len(possible) == 1
            and possible[0].get('verified') is True
            and unique[possible[0]['player_id']] == 1
            and not any(
                start < w['end_ms'] and w['start_ms'] < end
                for start, end in occupied.get(possible[0]['player_id'], ())
                for w in group
            )
        )
        if verified:
            pid = str(UUID(str(possible[0]['player_id'])))
            hints.append(dict(player_id=pid, shirt_number=number, mode=mode))
        else:
            anchor = group[0]
            key = f'kit:v1:{run_id}:{side}:{anchor["track_id"]}:{anchor["start_ms"]}'
            pid = str(uuid5(UUID(str(match_id)), key))
            aliases.append(
                dict(player_id=pid, side=side, display_name=f'Игрок ID-{pid[:6].upper()}', shirt_number=number)
            )
        for seg in group:
            row = {k: seg[k] for k in ('track_id', 'start_ms', 'end_ms')}
            if (
                bindings
                and bindings[-1]['player_id'] == pid
                and bindings[-1]['track_id'] == row['track_id']
                and bindings[-1]['end_ms'] == row['start_ms']
            ):
                bindings[-1]['end_ms'] = row['end_ms']
            else:
                bindings.append(dict(row, player_id=pid))
    return dict(run_id=str(run_id), aliases=aliases, bindings=bindings, roster_candidates=hints)


def pitch_guard(intervals, state, spans, directions, pitch):
    """Exclude strong sideline-only and opposing-goal signatures. Do not infer a player's role."""
    import polars as pl

    length, width = pitch['length_m'], pitch['width_m']
    if not length > 0 or not width > 0:
        raise ValueError('Missing court geometry')
    if not intervals:
        return [], {}
    segments = pl.DataFrame(intervals).select('track_id', 'start_ms', 'end_ms', 'mode')
    real = (
        state.filter(~pl.col('interpolated'))
        .select(
            pl.col('track_id').cast(pl.Int64), (pl.col('ts') * 1000).round().cast(pl.Int64).alias('ms'), 'x_m', 'y_m'
        )
        .sort('ms')
    )
    # As-of inside a track only. Do not fill the gaps between accepted observations.
    joined = real.join_asof(
        segments.sort('start_ms'), left_on='ms', right_on='start_ms', by='track_id', check_sortedness=False
    ).filter(pl.col('ms') < pl.col('end_ms'))
    reasons = {}
    for (mode,), df in joined.group_by('mode'):
        if len(df) < 300:
            continue
        x, y, t = df['x_m'].to_numpy() / length, df['y_m'].to_numpy() / width, df['ms'].to_numpy() / 1000
        if np.mean((y < 0.05) | (y > 0.95)) > 0.18 and abs(np.median(y) - 0.5) > 0.35:
            reasons[mode] = 'sideline'
            continue
        opposing = np.zeros(len(t), dtype=bool)
        for period, (a, b) in enumerate(spans, 1):
            direction = directions.get(period)
            if direction not in ('left', 'right'):
                continue
            attack = (x < 0.125) if direction == 'left' else (x > 0.875)
            opposing |= (a <= t) & (t < b) & attack & (np.abs(y - 0.5) < 0.2)
        if opposing.mean() > 0.5:
            reasons[mode] = 'opposing_goal'
    return [s for s in intervals if s['mode'] not in reasons], reasons
