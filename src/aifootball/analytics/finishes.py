"""Private, scoreboard-anchored finish review. No protocol or roster input.

A scoreboard change is a search window, not a shot time. Search each end
separately because the processor doesn't know which colour is the home team.
"""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from math import hypot

import polars as pl

from aifootball.analytics.periods import in_period
from aifootball.geometry.registration import frame_homographies
from aifootball.perception.teams import defending_sides


@dataclass(frozen=True)
class Ball:
    t: float
    x: float
    y: float
    u: float
    v: float
    conf: float


def ball_points(samples, registration, venue, replays):
    homographies = frame_homographies(registration)
    reference = venue.require_homography()
    for frame, t, x, y, confidence in samples:
        if confidence < 0.35 or frame not in homographies or any(a <= t <= b for a, b in replays):
            continue
        u, v, w = reference @ homographies[frame] @ [x, y, 1]
        if abs(w) < 1e-8:
            continue
        u, v = float(u / w), float(v / w)
        if -3 < u < venue.length_m + 3 and -3 < v < venue.width_m + 1:
            yield Ball(t, x, y, u, v, confidence)


def live_markers(board, replays, spans):
    """Match a change to the live play before a replay. Handle late double increments."""
    goals = board['goals']
    markers = [g['t_s'] for g in goals]
    for period, (start, end) in enumerate(spans, 1):
        ids = [i for i, g in enumerate(goals) if g['period'] == period]
        remaining = {a for a, b in replays if start < a < end}
        for i in ids:
            t = markers[i]
            near = min((a for a in remaining if -32 <= a - t <= 6), default=None)
            if near is not None:
                markers[i] = min(t, near)
                remaining.remove(near)
        # One missed update, then two increments on the same plate around
        # one replay. Only move the first when exactly one replay is orphaned.
        if len(remaining) == 1:
            lost = next(iter(remaining))
            pairs = [
                i
                for i, j in zip(ids, ids[1:])
                if goals[i]['side'] == goals[j]['side']
                and 0 < markers[j] - markers[i] < 10
                and 25 < markers[i] - lost < 300
            ]
            if len(pairs) == 1:
                markers[pairs[0]] = lost
    return markers


class Contacts:
    def __init__(self, tracks, index):
        self.by_time = defaultdict(list)
        self.index = index
        for t, k, x1, y1, x2, y2 in tracks.select('ts', 'track_id', 'x1', 'y1', 'x2', 'y2').iter_rows():
            if k in index and index[k]['role'] in ('player', 'goalkeeper'):
                self.by_time[t].append((k, (x1 + x2) / 2, y2, max(50, y2 - y1), x2 - x1))
        self.times = sorted(self.by_time)

    def distances(self, p, team, body=False):
        result = {}
        for t in self.times[bisect_left(self.times, p.t - 0.105) : bisect_right(self.times, p.t + 0.105)]:
            for k, x, y, height, width in self.by_time[t]:
                tr = self.index[k]
                if tr['team'] != team or (body and tr['role'] != 'goalkeeper'):
                    continue
                dx = max(0, abs(p.x - x) - width * 0.25)
                dy = max(0, y - p.y - height * 0.80, p.y - y) if body else abs(p.y - y)
                d = hypot(dx, dy) / height + abs(t - p.t) * 1.5
                if d > 0.62 or not any(a <= p.t < b for a, b in tr['intervals']):
                    continue
                result[k] = min(d, result.get(k, 1))
        return sorted((d, k) for k, d in result.items())


def last_pass(samples, contacts, team, tid, t, rows):
    """Check direct receipt, then look for the last release before the finish."""
    before = [r for r in rows if t - 6 < r['start_ms'] / 1000 < t and not r['excluded']]
    other = 'B' if team == 'A' else 'A'
    turnover = max(
        (
            r['start_ms'] / 1000
            for r in before
            if r['team'] == other
            and (r['kind'] in ('save', 'interception', 'tackle') or r['kind'] == 'pass' and r['success'])
        ),
        default=t - 6,
    )
    for r in reversed(before):
        if r['start_ms'] / 1000 < turnover:
            break
        if r['team'] != team:
            continue
        if r['kind'] == 'pass':
            giver = r['track_id']
            if (
                giver != tid
                and r['recipient_track_id'] == tid
                and r['success']
                and r['end_ms'] <= round(t * 1000) + 200
            ):
                # A goalkeeper standing near a spare ball is not a long pass.
                if contacts.index.get(giver, {}).get('role') != 'goalkeeper' or any(
                    abs(p.t - r['start_ms'] / 1000) < 0.4
                    and any(j == giver and d < 0.3 for d, j in contacts.distances(p, team))
                    for p in samples
                ):
                    return giver, r['start_ms']
            break
        if r['kind'] == 'shot' and r['track_id'] != tid:
            # A hard cross is often recorded as a shot. Only accept a direct
            # redirection, never a rebound after an intervening save.
            if 0.24 < t - r['start_ms'] / 1000 < 1.65 and r['on_target'] is not False:
                return r['track_id'], r['start_ms']
            break
    prior = defaultdict(list)
    enemy = []
    for p in samples:
        if not turnover < p.t < t - 0.16 or p.conf < 0.42:
            continue
        own = contacts.distances(p, team)
        opp = contacts.distances(p, other)
        if opp and opp[0][0] < 0.16 and (not own or own[0][0] > opp[0][0] + 0.10):
            enemy.append(p.t)
        if not own or own[0][0] > 0.38:
            continue
        dist, k = own[0]
        if k != tid and (not opp or opp[0][0] > dist - 0.02):
            prior[k].append(p)
    for k in sorted(prior, key=lambda j: -prior[j][-1].t):
        group = prior[k]
        contact = group[-1]
        if t - contact.t < 0.26 or len({p.t for p in group if p.t >= contact.t - 0.5}) < 2:
            continue
        if t - contact.t > 1.5 and len(group) < 4:
            continue
        # For a short wall pass we have independent evidence of the first leg.
        wall = any(
            r['kind'] == 'pass'
            and r['success']
            and r['track_id'] == tid
            and r['recipient_track_id'] == k
            and r['end_ms'] / 1000 <= contact.t
            for r in before
        )
        if not wall and t - contact.t > 0.9 and group[-1].t - group[0].t < 0.2:
            continue
        if not any(a <= contact.t + 0.4 < b for a, b in contacts.index[tid]['intervals']):
            break
        if t - contact.t > 3.5:
            break
        if any(r['kind'] == 'shot' and r['track_id'] == k and r['on_target'] is False for r in before):
            break
        if any(
            r['kind'] == 'carry' and r['track_id'] == tid and r['start_ms'] / 1000 < contact.t - 0.2 for r in before
        ):
            break
        if any(sum(q <= z <= q + 0.35 for z in enemy) >= 5 for q in enemy if contact.t + 0.1 < q < t - 0.25):
            return None, None
        if any(r['kind'] in ('save', 'shot') and contact.t + 0.10 < r['start_ms'] / 1000 < t - 0.22 for r in before):
            return None, None
        if any(
            contact.t + 0.12 < p.t <= t + 0.24
            and hypot(p.u - contact.u, p.v - contact.v) > 1.8
            and any(j == tid and d < 0.55 for d, j in contacts.distances(p, team))
            for p in samples
        ):
            return k, round(contact.t * 1000)
    return None, None


def finish(samples, contacts, team, gx, width, rows, marker, has_replays):
    """Rank the final release toward goal; discard stationary objects and contacts after arrival."""

    def depth(p):
        return abs(p.u - gx)

    def offset(p):
        return abs(p.v - width / 2)

    mouth = [p for p in samples if depth(p) < 2.05 and offset(p) < 2.2]
    choices = []
    saves = [r['start_ms'] / 1000 for r in rows if r['kind'] == 'save' and r['team'] != team and not r['excluded']]

    def rate(score, k, t, method):
        if any(t - 0.9 < z < t + 3.0 for z in saves):
            return
        if has_replays:
            # Favour the latest attack, especially when an earlier shot was stopped.
            score -= max(0, marker - t - 12) * 0.095
        if any(
            r['kind'] == 'pass'
            and r['success']
            and r['recipient_track_id'] == k
            and -0.2 < t - r['end_ms'] / 1000 < 2.8
            and not r['excluded']
            for r in rows
        ):
            score += 0.55
        choices.append((score, k, t, method))

    shots = [
        r
        for r in rows
        if r['kind'] == 'shot'
        and not r['excluded']
        and r['team'] == team
        and r['track_id'] is not None
        and r['start_ms'] / 1000 >= samples[0].t - 0.25
    ]
    for p in samples:
        d = depth(p)
        if not 1.15 < d < 21 or p.conf < 0.42:
            continue
        end = [r for r in mouth if 0.065 < r.t - p.t < 1.55 and 2.5 < (d - depth(r)) / (r.t - p.t) < 36]
        if not end:
            # A slow finish can disappear behind the keeper until it settles.
            end = [r for r in mouth if 0.15 < r.t - p.t < 2.4 and d - depth(r) > 1.5]
            if len(end) < 5:
                continue
        hits = contacts.distances(p, team)
        if not hits:
            continue
        dist, k = hits[0]
        if dist > 0.60:
            continue
        support = [
            r
            for r in samples
            if 0.022 < r.t - p.t < 0.50
            and 0.35 < d - depth(r)
            and 5 < (d - depth(r)) / (r.t - p.t) < 36
            and offset(r) < max(2.5, offset(p) + 0.45)
        ]
        aligned = any(r['track_id'] == k and abs(r['start_ms'] / 1000 - p.t) < 0.4 for r in shots)
        arrival = min(end, key=lambda r: r.t)
        cluster = {r.t for r in mouth if 0 <= r.t - arrival.t < 1.0}
        if len(cluster) < 2 or not (aligned or support or len(cluster) >= 3):
            continue
        already = sum(1 for r in mouth if 0.02 < p.t - r.t < 0.45 and depth(r) < 1.35)
        if already >= 3:
            # There may be multiple balls at the edge of frame. A return
            # from the goal line needs positive evidence of a redirection.
            if not (
                d > 3 and any(0.05 < p.t - r.t < 0.25 and depth(r) < d - 1 and abs(r.x - p.x) < 175 for r in samples)
            ):
                continue
            already = 1
        reverse = any(
            0.03 < p.t - r.t < 0.24 and depth(r) < d - 0.55 and abs(r.v - p.v) < 1.9 and abs(r.x - p.x) < 165
            for r in samples
        )
        flight = (d - depth(arrival)) / (arrival.t - p.t)
        score = (
            1.0
            + p.conf
            - dist
            + min(0.45, len(support) / 12)
            + 0.2 * reverse
            + 0.95 * aligned
            + 0.5 * (min(map(depth, end)) < 1)
        )
        score += min(len(cluster) / 12, 0.75) + 0.4 * (6 < flight < 26) - 0.35 * already
        rate(score, k, p.t, 'redirect' if reverse else 'flight')
    for shot in shots:
        t = shot['start_ms'] / 1000
        if len({p.t for p in mouth if t < p.t < t + 1.6}) < 2:
            continue
        rate(3.45 if shot['on_target'] is not False else 2.0, shot['track_id'], t, 'shot')
    # Long goalkeeper releases can leave the frame during the camera pan.
    held = defaultdict(list)
    for p in samples:
        if depth(p) < 25 or offset(p) > 5 or p.conf < 0.5:
            continue
        for dist, k in contacts.distances(p, team, body=True):
            if dist < 0.50:
                held[k].append(p.t)
    for k, seen in held.items():
        t = max(seen)
        if (
            len(set(seen)) >= 4
            and len({p.t for p in mouth if 1.15 < p.t - t < 3.8}) >= 2
            and not any(t + 0.2 < q[2] < t + 3 for q in choices)
        ):
            rate(2.7, k, t, 'keeper')
    # A distant outfield shot at an empty goal: require an observed release
    # followed by a fast downfield flight, then the ball at the far post.
    for p in samples:
        if depth(p) < 25 or p.conf < 0.52:
            continue
        hits = contacts.distances(p, team)
        if not hits or hits[0][0] > 0.24 or contacts.index[hits[0][1]]['role'] == 'goalkeeper':
            continue
        if not any(
            0.12 < r.t - p.t < 0.55 and 8 < (depth(p) - depth(r)) / (r.t - p.t) < 32 and offset(r) < offset(p)
            for r in samples
        ):
            continue
        if len({r.t for r in mouth if 1.4 < r.t - p.t < 3.8}) < 4:
            continue
        if any(p.t < q[2] < p.t + 3.8 for q in choices):
            continue
        rate(2.3 + p.conf - hits[0][0], hits[0][1], p.t, 'flight')
    if not choices:
        return None
    best = max(choices)
    # A close-range touch may redirect a cross already travelling on goal.
    aligned_shots = [
        r['start_ms'] / 1000 for r in shots if r['track_id'] == best[1] and abs(r['start_ms'] / 1000 - best[2]) < 0.4
    ]
    release = aligned_shots[0] if aligned_shots else best[2]
    # Two distinct shot assignments inside one continuous flight are
    # ambiguous. Do not select either one from a cluster of spare balls.
    if aligned_shots and any(r['track_id'] != best[1] and 0 < abs(release - r['start_ms'] / 1000) < 1.5 for r in shots):
        return None
    gap = 0.25 if aligned_shots else 0.35
    later = [
        q
        for q in choices
        if release + gap < q[2] < release + 1.65
        and q[0] >= 2.0
        and q[1] != best[1]
        and (q[3] == 'redirect' or sum(release + 0.1 < r.t < q[2] - 0.1 and depth(r) < 1.05 for r in mouth) < 3)
    ]
    if later:
        best = max(later)
    continued = [
        q
        for q in choices
        if q[1] == best[1]
        and best[2] + 0.65 < q[2] < best[2] + 3.0
        and q[0] >= best[0] - 0.65
        and not any(r['track_id'] != q[1] and best[2] < r['start_ms'] / 1000 < q[2] for r in shots)
    ]
    if continued:
        best = max(continued, key=lambda q: q[2])
    _, tid, t, method = best
    matching = [r for r in shots if r['track_id'] == tid and abs(r['start_ms'] / 1000 - t) < 0.40]
    if len(matching) == 1:
        t = matching[0]['start_ms'] / 1000
        method = 'shot'
    giver, ms = (None, None) if method == 'keeper' else last_pass(samples, contacts, team, tid, t, rows)
    return dict(team=team, track_id=tid, at_ms=round(t * 1000), evidence=method, assist_track_id=giver, assist_ms=ms)


def detect_finishes(board, samples, state, tracks, index, spans, replays, ledger, length, width):
    markers = live_markers(board, replays, spans)
    ends = {i: defending_sides(in_period(state, [span])) for i, span in enumerate(spans, 1)}
    points = sorted(samples, key=lambda p: p.t)
    used = set()
    out = []
    for goal, marker in sorted(zip(board['goals'], markers, strict=True), key=lambda pair: pair[1]):
        period = goal['period']
        if not ends.get(period):
            continue
        lo, hi = spans[period - 1]
        lo = max(lo, marker - (22 if replays else 35), max((b for a, b in replays if b <= marker), default=0))
        hi = min(hi, marker + 0.5)
        window = [p for p in points if lo <= p.t < hi]
        if not window:
            continue
        contacts = Contacts(tracks.filter(pl.col('ts').is_between(lo, hi)), index)
        rows = [
            r
            for r in ledger
            if r['period'] == period
            and lo - 6 <= r['start_ms'] / 1000 < hi
            and not any(a <= r['start_ms'] / 1000 <= b for a, b in replays)
        ]
        for team, gx in zip(ends[period], (length, 0.0), strict=True):
            pick = finish(window, contacts, team, gx, width, rows, marker, bool(replays))
            if not pick or any(team == s and abs(pick['at_ms'] - t) < 2500 for s, t in used):
                continue

            def active(track, ms, team=team):
                entry = index.get(track)
                return entry and entry['team'] == team and any(a <= ms / 1000 < b for a, b in entry['intervals'])

            if not active(pick['track_id'], pick['at_ms']):
                continue
            if pick['assist_track_id'] == pick['track_id'] or not active(pick['assist_track_id'], pick['assist_ms']):
                pick.update(assist_track_id=None, assist_ms=None)
            used.add((team, pick['at_ms']))
            out.append(dict(period=period, plate=goal['side'], board_ms=round(goal['t_s'] * 1000), **pick))
    return out
