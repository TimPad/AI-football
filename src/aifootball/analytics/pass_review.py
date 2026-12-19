"""Conservative pass review on registered video, after the pressure corrections."""

from itertools import pairwise
from math import dist

import numpy as np
import polars as pl

from aifootball.analytics.events import DUEL_RADIUS_M, MIN_PASS_FLIGHT_S
from aifootball.perception.ball import KEEP_RADIUS_M, MAX_BALL_SPEED_MS, MAX_PASS_FLIGHT_S, TAKE_RADIUS_M, TEAMS
from aifootball.perception.ball_scale import R, edge_speeds
from aifootball.perception.pressure import MAX_GAP, MIN_OBS, MIN_SPAN, _contacts, flight_evidence

MIN_PASS_SPEED = 2.7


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
    if distance <= KEEP_RADIUS_M or distance < MIN_PASS_SPEED * duration:
        return False
    return _straight(xy, vector)


def _straight(xy, vector):
    direction = vector / np.linalg.norm(vector)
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
        proof = _flight(ts, direct, frames, visible, rims, l, h, signs[0])
        if proof:
            yield e, proof


def _flight(ts, direct, frames, visible, rims, l, h, sign):
    evidence = [j for j in range(l, h + 1) if frames[j] in visible and (direct[j] or rims.get(frames[j]) == sign)]
    if not _sustained(ts, evidence) or evidence[0] != l or evidence[-1] != h:
        return None
    return dict(
        observed=len(evidence),
        bridged=sum(int(not direct[j]) for j in evidence),
        max_gap_s=round(float(np.diff(ts[evidence]).max()), 6),
    )


def _receipt_pairs(ball, players, owners, anchors, contacts, events, excluded):
    """Separate the edges of a pass from the runs that prove control."""
    ts = ball['ts'].to_numpy()
    frames = ball['frame_id'].to_list()
    xy = ball.select('x_m', 'y_m').to_numpy()
    # Follow the same measured player without assigning any new positions.
    held = owners.join(
        players.filter(~pl.col('interpolated') & (pl.col('role') == 'player')), on=['frame_id', 'team', 'track_id']
    ).join(ball.select('frame_id', bx='x_m', by='y_m'), on='frame_id')
    valid = held.filter((pl.col('x_m') - pl.col('bx')) ** 2 + (pl.col('y_m') - pl.col('by')) ** 2 <= TAKE_RADIUS_M**2)
    by_frame = {f: (j, t) for f, j, t in valid.select('frame_id', 'track_id', 'team').iter_rows()}
    blocked = np.zeros(len(ts), bool)
    for a, b in excluded:
        blocked |= (ts >= a) & (ts <= b)
    for e in events:
        if e['kind'] in ('shot', 'duel', 'pass', 'recovery'):
            blocked |= (ts >= e['start_s']) & (ts <= e.get('end_s', e['start_s']))

    def follow(start, step, player):
        for i in range(start, len(ts) if step > 0 else -1, step):
            f = frames[i]
            if (
                blocked[i]
                or by_frame.get(f) != player
                or contacts.get(f, player[0]) != player[0]
                or abs(ts[i] - ts[start]) > MAX_PASS_FLIGHT_S
                or (i != start and abs(ts[i] - ts[i - step]) > MAX_GAP)
            ):
                break
            yield i

    for (s, left), (g, right) in pairwise(anchors):
        l, h = left[-1], right[0]
        if s == g or s[1] != g[1] or not MIN_PASS_FLIGHT_S <= ts[h] - ts[l] <= MAX_PASS_FLIGHT_S:
            continue
        if any(a <= ts[h] and b >= ts[l] for a, b in excluded) or blocked[l : h + 1].any():
            continue
        # The earliest close contact before a later dribble and the last
        # close contact of the sender must both be original observations.
        arrival = [i for i in follow(h, -1, g) if frames[i] in contacts]
        if not arrival or ts[h] - ts[arrival[-1]] <= MAX_GAP:
            continue
        release = [i for i in follow(l, 1, s) if frames[i] in contacts]
        if not release:
            continue
        low, high = release[-1], arrival[-1]
        if not MIN_PASS_FLIGHT_S <= ts[high] - ts[low] <= MAX_PASS_FLIGHT_S:
            continue
        before = list(follow(low, -1, s))
        after = list(follow(high, 1, g))
        if not before or not after or before[-1] > left[0] or after[-1] < h or ts[after[-1]] - ts[high] < MIN_SPAN:
            continue
        # The ball must slow down after the proposed first touch.
        k = next(i for i in after if ts[i] - ts[high] >= MIN_SPAN)
        if np.linalg.norm(xy[k] - xy[high]) >= MIN_PASS_SPEED * (ts[k] - ts[high]):
            continue
        yield ((s, [low]), (g, [high])), before, after, h


def _control_proof(ts, indices, hits, optical, signs, sign, *, accept=None):
    """Measure a separate control interval, never setting an edge by interpolation.

    The first two contacts pin down release or reception. A later (earlier
    for the sender) run must independently meet every control threshold.
    Only fresh, measured rims at the same player's feet can fill the interior.
    """
    raw = [i for i in indices if i in hits]
    if len(raw) < MIN_OBS or raw[0] != indices[0] or abs(ts[raw[1]] - ts[raw[0]]) > MAX_GAP:
        return None
    for end in range(MIN_OBS, len(raw) + 1):
        for start in range(end - MIN_OBS + 1):
            segment = raw[start:end]
            if abs(ts[segment[-1]] - ts[segment[0]]) < MIN_SPAN:
                break
            if sum(signs.get(i) == sign for i in segment) < 2:
                continue
            a, b = sorted((segment[0], segment[-1]))
            observed = sorted(segment + [i for i in optical if a < i < b and signs.get(i) == sign])
            if _sustained(ts, observed) and (accept is None or accept(observed)):
                return dict(
                    start_s=float(ts[a]), end_s=float(ts[b]), direct=len(segment), measured=len(observed) - len(segment)
                )
    return None


def _linked_contacts(ts, indices, who, frames, contacts, visible, signs, direct, extra):
    """Stop following an existing dribble at a competing touch or an observation gap."""
    hits = set()
    optical = set()
    last = indices[0]
    for i in indices:
        f = frames[i]
        if abs(ts[i] - ts[last]) > MAX_GAP or extra.get(f, who) != who:
            break
        if f not in visible:
            continue
        if direct[i] or i in signs:
            last = i
        if contacts.get(f) == who:
            hits.add(i)
        elif extra.get(f) == who:
            optical.add(i)
    return hits, optical


def _receipts(video, ball, players, owners, tracks, registration, venue, events, excluded, anchors, contacts):
    proposed = _receipt_pairs(ball, players, owners, anchors, contacts, events, excluded)
    ts = ball['ts'].to_numpy()
    frames = ball['frame_id'].to_list()
    direct = ~ball['interpolated'].to_numpy()
    for pair, before, after, anchor in proposed:
        # Keep every existing flight, geometry, event and third-touch check.
        check = _candidates(ball, players, tracks, events, excluded, contacts, [pair])
        item = next(check, None)
        if item is None:
            continue
        e, [l], [h] = item
        cut = ball.slice(before[-1], after[-1] - before[-1] + 1)
        measured = {}
        visible, rims = flight_evidence(video, cut, registration, venue, measured=measured)
        missing = cut.filter(pl.col('interpolated') & pl.col('frame_id').is_in(list(measured)))
        extra = (
            _contacts(missing, players.filter(pl.col('team').is_in(TEAMS)), tracks, measured) if len(missing) else {}
        )
        if any(extra.get(f) not in (None, e['track_id'], e['recipient_track_id']) for f in frames[l : h + 1]):
            continue
        signs = {j: rims[frames[j]] for j in range(before[-1], after[-1] + 1) if frames[j] in rims}

        context = frames, contacts, visible, signs, direct, extra
        outgoing = _linked_contacts(ts, before, e['track_id'], *context)
        incoming = _linked_contacts(ts, after, e['recipient_track_id'], *context)
        possible = []
        for sign in (-1, 1):
            if sum(signs.get(j) == sign for j in range(l + 1, h)) < 2:
                continue
            sender = _control_proof(ts, before, *outgoing, signs, sign)
            receiver = _control_proof(ts, after, *incoming, signs, sign)
            if sender and receiver:
                possible.append((sign, sender, receiver))
        if len(possible) != 1:
            continue
        sign, sender, receiver = possible[0]
        flight = _flight(ts, direct, frames, visible, rims, l, h, sign)
        if flight:
            flight['receipt'] = dict(anchor_s=float(ts[anchor]), sender=sender, receiver=receiver)
            yield e, flight


def _set_ball(ts, xy, indices, width):
    """Require a stationary spell at a touchline, not just a wide pass."""
    for k, i in enumerate(indices):
        if min(abs(xy[i, 1]), abs(width - xy[i, 1])) > 2 * R:
            continue
        run = []
        for j in indices[k:]:
            if np.linalg.norm(xy[j] - xy[i]) > R or min(abs(xy[j, 1]), abs(width - xy[j, 1])) > 2 * R:
                break
            run.append(j)
            if _sustained(ts, run):
                return True
    return False


def _kick_in_proof(trial, a, b, width):
    """Check that the re-detected ball belongs to the confirmed control or flight."""
    local, visible, rims, confirmed = trial
    frames = local['frame_id'].to_list()
    t = local['ts'].to_numpy()
    xy = local.select('x_m', 'y_m').to_numpy()
    l, h = a[-1], b[0]
    signs = {j: rims[f] for j, f in enumerate(frames) if f in rims}
    possible = []

    # The shortest proof may start just after the ball began moving.
    # Extend inside the same control run until it also proves the setup.
    def ready(run):
        return run[-1] == l and _set_ball(t, xy, run, width)

    for sign in (-1, 1):
        if sum(signs.get(j) == sign for j in range(l + 1, h)) < 2:
            continue
        before = _control_proof(t, a[::-1], set(a), set(), signs, sign, accept=ready)
        after = _control_proof(t, b, set(b), set(), signs, sign)
        if before and after:
            possible.append((sign, before, after))
    if len(possible) != 1:
        return None
    sign, before, after = possible[0]
    if before['end_s'] != t[l] or after['start_s'] != t[h]:
        return None
    proof = _flight(t, ~local['interpolated'].to_numpy(), frames, visible, rims, l, h, sign)
    if not proof:
        return None
    # Keep at least five original contacts on each side. The re-detection
    # must contribute to a confirmed stage, not just fall in its time range.
    pre = [i for i in a if before['start_s'] <= t[i]]
    post = [i for i in b if t[i] <= after['end_s']]
    if any(sum(frames[i] not in confirmed for i in run) < MIN_OBS for run in (pre, post)):
        return None
    support = [*pre, *range(l + 1, h), *post]
    refreshed = [
        dict(
            frame_id=frames[i],
            ts=float(t[i]),
            confidence=round(confirmed[frames[i]], 6),
            x_m=round(float(xy[i, 0]), 4),
            y_m=round(float(xy[i, 1]), 4),
        )
        for i in support
        if frames[i] in confirmed
    ]
    if not any(rims.get(row['frame_id']) == sign for row in refreshed):
        return None
    proof['kick_in'] = dict(sender=before, receiver=after, redetected=refreshed, polarity=sign)
    return proof


def _departure(t, xy, a, following, feet):
    """Bracket release by the last close observation and two measurements moving away."""
    l = a[-1]
    if len(following) < 2:
        return None
    j, k = following[:2]
    if t[k] - t[l] > MAX_GAP or any(i not in feet for i in (l, j, k)):
        return None
    near, first, second = [dist(xy[i], feet[i]) for i in (l, j, k)]
    if near > 2 * R or first - near < 2 * R or second <= first:
        return None
    for i in (j, k):
        if dist(xy[i], xy[l]) < MIN_PASS_SPEED * (t[i] - t[l]):
            return None
    return dict(
        last_close_s=float(t[l]), first_away_s=float(t[j]), distances_m=[round(d, 4) for d in (near, first, second)]
    )


def _adjacent_proof(trial, a, b, players, tracks, event, width):
    local, visible, rims, extra, matrices = trial
    frames = local['frame_id'].to_list()
    t = local['ts'].to_numpy().copy()
    xy = local.select('x_m', 'y_m').to_numpy().copy()
    l, h = a[-1], b[0]
    direct = ~local['interpolated'].to_numpy()
    observed = [i for i in range(l + 1, h) if frames[i] in visible and direct[i]]
    if _sustained(t, [l, *observed, h]):
        return None
    # Use actual boxes in the original frames: the smoothed state can be
    # interpolated during a kick even when the feet were detected.
    by_id = {f: i for i, f in enumerate(frames)}
    feet, others = {}, {}
    sender_boxes = tracks.filter(
        (pl.col('track_id') == event['track_id']) & pl.col('frame_id').is_in([frames[j] for j in [l, *observed[:2]]])
    )
    for f, ts, x1, x2, y2 in sender_boxes.select('frame_id', 'ts', 'x1', 'x2', 'y2').iter_rows():
        i = by_id[f]
        point = matrices[i] @ [(x1 + x2) / 2, y2, 1.0]
        if i in feet or abs(ts - t[i]) > 0.001 or not np.isfinite(point).all() or abs(point[2]) < 1e-9:
            return None
        feet[i] = point[:2] / point[2]
    positions = players.filter(
        pl.col('frame_id').is_between(frames[l], frames[h])
        & ~pl.col('track_id').is_in([event['track_id'], event['recipient_track_id']])
    )
    for f, x, y in positions.select('frame_id', 'x_m', 'y_m').iter_rows():
        if f in by_id:
            others.setdefault(by_id[f], []).append((x, y))
    departure = _departure(t, xy, a, observed, feet)
    if not departure:
        return None
    signs = {i: rims[f] for i, f in enumerate(frames) if f in rims}

    def ready(run):
        if run[-1] != l or dist(xy[run[0]], xy[l]) >= MIN_PASS_SPEED * (t[l] - t[run[0]]):
            return False
        return min(abs(xy[l, 1]), abs(width - xy[l, 1])) > 2 * R or _set_ball(t, xy, run, width)

    # Require the same disk polarity through control, travel and reception.
    available = []
    for sign in (-1, 1):
        if sum(signs.get(i) == sign for i in observed) < 2:
            continue
        sender = _control_proof(t, a[::-1], set(a), set(), signs, sign, accept=ready)
        receiver = _control_proof(t, b, set(b), set(), signs, sign)
        if sender and receiver and receiver['start_s'] == t[h]:
            available.append((sign, sender, receiver))
    if len(available) != 1:
        return None
    sign, sender, receiver = available[0]
    records = []
    evidence = set(visible)
    colors = dict(rims)
    for i in range(l + 1, h):
        f = frames[i]
        hit = extra.get(f)
        if hit is None or f in visible or hit['sign'] != sign:
            continue
        if not t[i] < hit['ts'] < t[i + 1] or any(
            dist(hit['xy'], p) <= TAKE_RADIUS_M for j in (i, i + 1) for p in others.get(j, [])
        ):
            return None
        # Replace just one unavailable slot. Only the true presentation time
        # counts towards the gap check, with no change to the denominator.
        t[i], xy[i], direct[i] = hit['ts'], hit['xy'], False
        evidence.add(f)
        colors[f] = sign
        records.append(
            dict(
                frame_id=hit['frame_id'],
                ts=float(t[i]),
                replaces=f,
                confidence=round(hit['confidence'], 6),
                x_m=round(float(xy[i, 0]), 4),
                y_m=round(float(xy[i, 1]), 4),
            )
        )
    journey = xy[l : h + 1]
    if (
        len(records) < 2
        or not _path(journey, t[h] - t[l])
        or np.any(edge_speeds(t[l : h + 1], journey) > MAX_BALL_SPEED_MS)
    ):
        return None
    proof = _flight(t, direct, frames, evidence, colors, l, h, sign)
    if proof:
        proof['adjacent'] = dict(
            sender=sender, receiver=receiver, departure=departure, redetected=records, polarity=sign
        )
        return proof


def _video_passes(ball, players, owners, tracks, venue, events, excluded, candidates, reconstruct, *, adjacent=False):
    ts = ball['ts'].to_numpy()
    y = ball['y_m'].to_numpy()
    for e, left, right in candidates:
        # Keep the original tracking and event gates in addition to the local recheck.
        if adjacent:
            if not ball['interpolated'][left[-1] : right[0]].any():
                continue
        elif min(y[left].min(), venue.width_m - y[left].max()) > TAKE_RADIUS_M:
            continue
        if any(
            x['kind'] in ('shot', 'duel', 'pass', 'recovery')
            and x['start_s'] <= ts[right[-1]]
            and x.get('end_s', x['start_s']) >= ts[left[0]]
            for x in events
        ):
            continue
        first = next(j for j in left if ts[left[-1]] - ts[j] <= MAX_PASS_FLIGHT_S)
        last = next(j for j in reversed(right) if ts[j] - ts[right[0]] <= MAX_PASS_FLIGHT_S)
        segment = ball.slice(first, last - first + 1)
        if not segment['interpolated'].any():
            continue
        trial = reconstruct(segment)
        if trial is None:
            continue
        local, visible, _, confirmed = trial[:4]
        if not confirmed:
            continue
        frames = local['frame_id'].to_list()
        t = local['ts'].to_numpy()
        sides = (e['track_id'], e['team']), (e['recipient_track_id'], e['team'])
        anchors, contacts = _controls(local, players, tracks, owners, excluded)
        for (s, sender), (g, receiver) in pairwise(anchors):
            if (s, g) != sides:
                continue
            l0, h0 = left[-1] - first, right[0] - first
            # Re-detection can fill a hole but cannot supply either boundary.
            a = [j for j in sender if j <= l0 and frames[j] in visible]
            b = [j for j in receiver if j >= h0 and frames[j] in visible]
            if not a or not b or frames[a[-1]] in confirmed or frames[b[0]] in confirmed:
                continue
            l, h = a[-1], b[0]
            if t[l0] - t[l] > MAX_GAP or t[h] - t[h0] > MAX_GAP:
                continue
            pair = ((s, [l]), (g, [h]))
            item = next(_candidates(local, players, tracks, events, excluded, contacts, [pair]), None)
            if item is None:
                continue
            proof = (
                _adjacent_proof(trial, a, b, players, tracks, item[0], venue.width_m)
                if adjacent
                else _kick_in_proof(trial, a, b, venue.width_m)
            )
            if proof:
                yield item[0], proof
                break


def review_passes(
    video, ball, players, owners, tracks, registration, venue, events, excluded, *, reconstruct=None, neighbors=None
):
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
    accepted = list(_confirmed(ball, candidates, video, registration, venue, recheck)) if candidates else []
    if len(anchors) > 1:
        occupied = events + [e for e, _ in accepted]
        accepted.extend(
            _receipts(video, ball, players, owners, tracks, registration, venue, occupied, excluded, anchors, contacts)
        )
    if reconstruct is not None and candidates:
        occupied = events + [e for e, _ in accepted]
        accepted.extend(
            _video_passes(ball, players, owners, tracks, venue, occupied, excluded, candidates, reconstruct)
        )
    if neighbors is not None and candidates:
        occupied = events + [e for e, _ in accepted]
        accepted.extend(
            _video_passes(
                ball, players, owners, tracks, venue, occupied, excluded, candidates, neighbors, adjacent=True
            )
        )
    for e, proof in accepted:
        # Do not award the travel time to either player or to a passer-by.
        flight = pl.col('ts').is_between(e['start_s'], e['end_s'], closed='none')
        released = owners.filter(flight).height
        owners = owners.filter(~flight)
        result.append(e)
        audit.append(dict(action='flight', event=e, released=released, **proof))
    return sorted(result, key=lambda e: e['start_s']), owners, audit
