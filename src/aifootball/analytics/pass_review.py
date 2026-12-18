"""Conservative pass review on registered video, after the pressure corrections."""

from itertools import pairwise
from math import dist

import numpy as np
import polars as pl

from aifootball.analytics.events import DUEL_RADIUS_M, MIN_PASS_FLIGHT_S
from aifootball.perception.ball import KEEP_RADIUS_M, MAX_PASS_FLIGHT_S, TEAMS
from aifootball.perception.pressure import MAX_GAP, MIN_OBS, MIN_SPAN, _contacts, flight_evidence


def _overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in (a, b))
    return w * h / max(1, area - w * h)


def split_passes(events, players, tracks):
    """Reject duplicate boxes at a hand-off, without linking identities or rewriting tracks."""
    passes = [e for e in events if e['kind'] == 'pass' and e['success']]
    if not passes:
        return []
    ids = {e[k] for e in passes for k in ('track_id', 'recipient_track_id')}
    seen = players.filter(~pl.col('interpolated') & pl.col('track_id').is_in(list(ids))).sort('ts')
    ends = seen.group_by('track_id').agg(pl.col('ts').min().alias('a'), pl.col('ts').max().alias('b'))
    spans = {j: (a, b) for j, a, b in ends.iter_rows()}
    rejected = []
    for e in passes:
        s, g = e['track_id'], e['recipient_track_id']
        if s not in spans or g not in spans or s == g:
            continue
        last, first = spans[s][1], spans[g][0]
        if (
            e['end_s'] - e['start_s'] > 1.0
            or abs(first - last) > MAX_GAP
            or min(last, first) < e['start_s'] - MAX_GAP
            or max(last, first) > e['end_s'] + MAX_GAP
            or last - spans[s][0] < MIN_SPAN
            or spans[g][1] - first < MIN_SPAN
        ):
            continue
        # Compare actual boxes on every shared frame. If the hand-off occurs
        # between exposures, compare the two boundaries themselves.
        pair = seen.filter(
            pl.col('track_id').is_in([s, g]) & pl.col('ts').is_between(min(first, last), max(first, last))
        )
        if pair.is_empty() or pair['role'].n_unique() != 1 or pair['team'].unique().to_list() != [e['team']]:
            continue
        pair = pair.join(tracks.select('frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2'), on=['frame_id', 'track_id'])
        boxes = [
            {
                f: (xy[:2], xy[2:])
                for f, *xy in pair.filter(pl.col('track_id') == j)
                .select('frame_id', 'x_m', 'y_m', 'x1', 'y1', 'x2', 'y2')
                .iter_rows()
            }
            for j in (s, g)
        ]
        a, b = boxes
        if not a or not b:
            continue
        common = a.keys() & b.keys()
        checks = [(a[t], b[t]) for t in common] if last >= first else [(a[max(a)], b[min(b)])]
        if checks and all(dist(u, v) <= 1.15 and _overlap(p, q) >= 0.60 for (u, p), (v, q) in checks):
            rejected.append(e)
    return rejected


def _controls(ball, players, tracks, owners, excluded):
    """Direct contacts and confirmed possession must agree on each end of the flight."""
    people = players.filter(pl.col('team').is_in(TEAMS))
    contacts = _contacts(ball.filter(~pl.col('interpolated')), people, tracks, {})
    held = owners.select('frame_id', 'track_id', 'team')
    actual = people.filter(~pl.col('interpolated') & (pl.col('role') == 'player')).join(
        held, on=['frame_id', 'track_id', 'team']
    )
    valid = {(f, j): side for f, j, side in actual.select('frame_id', 'track_id', 'team').iter_rows()}
    ts = ball['ts'].to_numpy()
    stopped = np.zeros(len(ts), bool)
    for a, b in excluded:
        stopped |= (ts >= a) & (ts <= b)
    runs = []
    for i, f in enumerate(ball['frame_id']):
        who = contacts.get(f)
        if stopped[i]:
            continue
        if who is None:
            continue
        key = (who, valid.get((f, who)))
        if not runs or runs[-1][0] != key or ts[i] - ts[runs[-1][1][-1]] > MAX_GAP:
            runs.append((key, []))
        runs[-1][1].append(i)
    anchors = [(key, idx) for key, idx in runs if key[1] and _sustained(ts, idx)]
    return anchors, contacts


def _sustained(ts, idx):
    return (
        len(idx) >= MIN_OBS
        and ts[idx[-1]] - ts[idx[0]] >= MIN_SPAN
        and len(idx) >= 0.60 * (idx[-1] - idx[0] + 1)
        and np.diff(ts[idx]).max() <= MAX_GAP
    )


def _path(xy, duration):
    vector = xy[-1] - xy[0]
    distance = np.linalg.norm(vector)
    if distance <= KEEP_RADIUS_M or distance < 2.7 * duration:
        return False
    direction = vector / distance
    # A rolling ball must advance without a reversal or a sideways deflection.
    along = (xy - xy[0]) @ direction
    across = (xy - xy[0]) @ np.array([-direction[1], direction[0]])
    return np.max(np.maximum.accumulate(along) - along) <= 0.20 and np.abs(across).max() <= 0.40


def _candidates(ball, players, tracks, events, excluded, contacts, pairs):
    ts = ball['ts'].to_numpy()
    frames = ball['frame_id'].to_list()
    xy = ball.select('x_m', 'y_m').to_numpy()
    busy = [
        (e['start_s'], e.get('end_s', e['start_s']))
        for e in events
        if e['kind'] in ('shot', 'duel', 'pass', 'recovery')
    ]
    direct = players.filter(~pl.col('interpolated') & (pl.col('role') == 'player'))
    for ((s, team), left), ((g, other), right) in pairs:
        l, h = left[-1], right[0]
        start, end = ts[l], ts[h]
        if s == g or team != other or not MIN_PASS_FLIGHT_S <= end - start <= MAX_PASS_FLIGHT_S:
            continue
        if any(a <= end and b >= start for a, b in busy) or any(
            a <= ts[right[-1]] and b >= ts[left[0]] for a, b in excluded
        ):
            continue
        if any(contacts.get(f) not in (None, s, g) for f in frames[l + 1 : h]) or not _path(xy[l : h + 1], end - start):
            continue
        # Both players must be visible at once as separate bodies during the flight.
        pair = direct.filter(pl.col('track_id').is_in([s, g]) & pl.col('ts').is_between(start, end))
        both = pair.join(tracks.select('frame_id', 'track_id'), on=['frame_id', 'track_id'])
        if both['team'].unique().to_list() != [team]:
            continue
        a, b = [
            {f: (u, v) for f, u, v in both.filter(pl.col('track_id') == j).select('frame_id', 'x_m', 'y_m').iter_rows()}
            for j in (s, g)
        ]
        common = a.keys() & b.keys()
        if (
            len(common) < MIN_OBS
            or frames[l] not in a
            or frames[h] not in b
            or any(dist(a[k], b[k]) <= DUEL_RADIUS_M for k in common)
        ):
            continue
        event = dict(
            kind='pass',
            team=team,
            track_id=s,
            recipient_track_id=g,
            start_s=float(start),
            end_s=float(end),
            start_xy=a[frames[l]],
            end_xy=b[frames[h]],
            success=True,
            confidence=0.7,
        )
        yield event, left, right


def _confirmed(ball, candidates, video, registration, venue, recheck):
    ts = ball['ts'].to_numpy()
    frames = ball['frame_id'].to_list()
    direct = ~ball['interpolated'].to_numpy()
    sample = np.zeros(len(ts), bool)
    for _, left, right in candidates:
        sample[left[0] : right[-1] + 1] = True
    visible, rims = flight_evidence(video, ball.filter(pl.Series(sample)), registration, venue)
    # Do not let a duplicate exposure set the time of a kick. Trim only the
    # already proposed contacts, then recheck the complete flight at its new times.
    adjusted = []
    for e, left, right in candidates:
        a, b = [[j for j in idx if frames[j] in visible] for idx in (left, right)]
        if any(not _sustained(ts, idx) for idx in (a, b)):
            continue
        if ts[left[-1]] - ts[a[-1]] > MAX_GAP or ts[b[0]] - ts[right[0]] > MAX_GAP:
            continue
        adjusted.append((((e['track_id'], e['team']), a), ((e['recipient_track_id'], e['team']), b)))
    if not adjusted:
        return
    for e, left, right in recheck(adjusted):
        l, h = left[-1], right[0]
        # A patch of shorts, then a line on the floor, can both fit a circle.
        # Require the same disk-to-background contrast in all three stages.
        stages = left, range(l + 1, h), right
        signs = [sign for sign in (-1, 1) if all(sum(rims.get(frames[j]) == sign for j in idx) >= 2 for idx in stages)]
        if len(signs) != 1:
            continue
        evidence = [
            j for j in range(l, h + 1) if frames[j] in visible and (direct[j] or rims.get(frames[j]) == signs[0])
        ]
        if not _sustained(ts, evidence) or evidence[0] != l or evidence[-1] != h:
            continue
        yield (
            e,
            dict(
                observed=len(evidence),
                bridged=sum(int(not direct[j]) for j in evidence),
                max_gap_s=round(float(np.diff(ts[evidence]).max()), 6),
            ),
        )


def review_passes(video, ball, players, owners, tracks, registration, venue, events, excluded):
    if (
        registration is None
        or venue.calib is not None
        or (venue.frame_width, venue.frame_height) != (1920, 1080)
        or ball.is_empty()
        or owners.is_empty()
    ):
        return events, owners, []
    removed = split_passes(events, players, tracks)
    anchors, contacts = _controls(ball, players, tracks, owners, excluded)

    def recheck(pairs):
        return _candidates(ball, players, tracks, events, excluded, contacts, pairs)

    candidates = list(recheck(pairwise(anchors)))
    result = [e for e in events if e not in removed]
    audit = [dict(action='track_split', event=e) for e in removed]
    if candidates:
        for e, proof in _confirmed(ball, candidates, video, registration, venue, recheck):
            # Do not award the travel time to either player or to a passer-by.
            flight = pl.col('ts').is_between(e['start_s'], e['end_s'], closed='none')
            released = owners.filter(flight).height
            owners = owners.filter(~flight)
            result.append(e)
            audit.append(dict(action='flight', event=e, released=released, **proof))
    return sorted(result, key=lambda e: e['start_s']), owners, audit
