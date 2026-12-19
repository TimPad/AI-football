"""Reconcile disputed possession changes in one period of the private ledger."""

from math import dist

import numpy as np

from aifootball.analytics.action_ledger import _ms, _point
from aifootball.analytics.events import CARRY_MIN_M, MIN_PASS_FLIGHT_S
from aifootball.analytics.interceptions import (
    CONTROL_WINDOW_S,
    TOUCH_AFTER_S,
    TOUCH_BEFORE_S,
    _changes_motion,
    _foot_distance,
    _near_body,
)
from aifootball.analytics.pass_review import MIN_PASS_SPEED, _path, _sustained
from aifootball.analytics.team_transfer import _spell
from aifootball.perception.ball import KEEP_RADIUS_M, MAX_BALL_SPEED_MS, MAX_PASS_FLIGHT_S, TAKE_RADIUS_M
from aifootball.perception.pressure import MAX_GAP, MIN_OBS, MIN_SPAN


def _measured(obs, start, end):
    return [i for i in obs.range(start, end) if obs.direct[i]]


def _flight(obs, ids):
    t = obs.times[ids]
    return (
        _sustained(obs.times, ids)
        and MIN_PASS_FLIGHT_S <= t[-1] - t[0] <= MAX_PASS_FLIGHT_S
        and np.all(np.linalg.norm(np.diff(obs.points[ids], axis=0), axis=1) <= MAX_BALL_SPEED_MS * np.diff(t))
    )


def _high_touch(obs, i, j, opponent, team, end):
    """A descending ball reverses at a single raised leg before bouncing away.

    Use height relative to the moving box. The floor projection of a high
    ball can be metres away from the receiver even at contact.
    """
    t = obs.times
    before = _measured(obs, t[i] - TOUCH_BEFORE_S, t[i])
    after = _measured(obs, t[i], min(end, t[i] + TOUCH_AFTER_S))
    if len(before) < 3 or not _sustained(t, after):
        return False
    heights = {}
    for z in before + after[1:]:
        players = obs.people[obs.frames[z]]
        if j not in players or opponent not in players:
            return False
        side, role, xy, box = players[j]
        rival, other_role, other_xy, _ = players[opponent]
        if (
            (side, role) != (team, 'player')
            or rival == team
            or other_role != 'player'
            or dist(xy, other_xy) > TAKE_RADIUS_M
        ):
            return False
        x1, y1, x2, y2 = box
        x, y = obs.pixels[z]
        height = max(8, y2 - y1)
        heights[z] = (y - y1) / height
        if z >= i:
            if max(x1 - x, x - x2) > 0.42 * height or not 0.25 <= heights[z] <= 0.75:
                return False
            if any(k != j and _near_body(obs.pixels[z], p[3]) for k, p in players.items()):
                return False
    # A pass simply crossing a player's silhouette, or a ground bounce,
    # cannot prove a reception. Require a turn at the contact itself.
    return (
        heights[i] - heights[before[0]] >= 0.20
        and heights[i] > heights[before[-2]]
        and heights[i] > max(heights[z] for z in after[1:3])
        and _changes_motion(t, obs.points, i, before[0], after[-1])
    )


def _receipt(obs, p, left, right, track_ids, length, width):
    t = obs.times
    a, b = left['ts_end'], right['ts_start']
    launch, gain = _spell(obs, left, ending=True), _spell(obs, right, ending=False)
    if (
        not launch
        or not gain
        or obs.blocked(t[launch[0]], t[gain[-1]])
        or not obs.touches(p['track_id'], a - TOUCH_BEFORE_S, a)
    ):
        return None
    ids = _measured(obs, a, b)
    if not ids or t[ids[0]] - a > MIN_PASS_FLIGHT_S or b - t[ids[-1]] > MAX_GAP:
        return None
    sender, opponent = p['track_id'], p['opponent_track_id']
    if any(obs.contacts.get(obs.frames[i]) is not None for i in ids if a < t[i] < b):
        return None
    hits = []
    for pos, i in enumerate(ids):
        if not MIN_SPAN <= b - t[i] <= CONTROL_WINDOW_S or t[i] - a < MIN_PASS_FLIGHT_S:
            continue
        for j, (side, role, xy, box) in obs.people[obs.frames[i]].items():
            if j in (sender, opponent) or side != p['team'] or role != 'player' or not _near_body(obs.pixels[i], box):
                continue
            if (
                _high_touch(obs, i, j, opponent, side, b)
                and _flight(obs, ids[: pos + 1])
                and _sustained(t, ids[pos:])
                and dist(obs.points[launch[-1]], xy) > max(KEEP_RADIUS_M, MIN_PASS_SPEED * (t[i] - a))
            ):
                hits.append((j, _ms(t[i]), _point(xy, length, width)))
    if len(hits) == 1 and hits[0][0] in track_ids and hits[0][2] is not None:
        return hits[0]
    return None


def _after_pass(rows, obs, track_ids, length, width):
    for p in rows:
        if p['kind'] != 'pass' or p['success'] or p.get('evidence') or p['end_ms'] != p['opponent_ms']:
            continue
        start = p['track_id'], p['start_ms']
        end = p['opponent_track_id'], p['end_ms']
        left, right = obs.ends.get(start), obs.starts.get(end)
        if not left or not right or left['team'] != p['team'] or right['team'] == p['team']:
            continue
        group = [r for r in rows if r is not p and p['start_ms'] <= r['start_ms'] < p['end_ms']]
        if len(group) != 1 or group[0].get('evidence') != 'no_control':
            continue
        loss = group[0]
        if (loss['track_id'], loss['start_ms']) != start or (loss['opponent_track_id'], loss['opponent_ms']) != end:
            continue
        gain = next((r for r in rows if r['kind'] == 'recovery' and (r['track_id'], r['start_ms']) == end), None)
        if (
            not gain
            or gain.get('evidence')
            or not gain['start_xy']
            or not p['start_xy']
            or loss['team'] != p['team']
            or (gain['opponent_track_id'], gain['opponent_ms']) != start
            or gain['team'] != right['team']
        ):
            continue
        result = _receipt(obs, p, left, right, track_ids, length, width)
        if result is None:
            continue
        j, ms, xy = result
        # Redirect the existing pair atomically. No second charge to the sender.
        proof = 'aerial_receipt'
        p.update(
            success=True,
            recipient_track_id=j,
            end_ms=ms,
            end_xy=xy,
            opponent_track_id=None,
            opponent_ms=None,
            sequence=None,
            evidence=proof,
        )
        loss.update(
            track_id=j, start_ms=ms, start_xy=xy, end_ms=end[1], end_xy=gain['start_xy'], sequence=None, evidence=proof
        )
        gain.update(opponent_track_id=j, opponent_ms=ms, evidence=proof)


def _approach(obs, j, team, first, last):
    """The same player was already following the moving ball before the final challenge."""
    t = obs.times
    window = []
    for i in reversed(obs.range(t[first] - MAX_PASS_FLIGHT_S, t[first])):
        f = obs.frames[i]
        player = obs.people[f].get(j)
        if not player or player[:2] != (team, 'player') or obs.blocked(t[i], t[first]):
            break
        if not obs.direct[i]:
            continue
        if (
            dist(player[2], obs.points[i]) > TAKE_RADIUS_M
            or _foot_distance(obs.pixels[i], player[3]) > 0.42
            or obs.contacts.get(f) not in (None, j)
            or (window and t[window[-1]] - t[i] > MAX_GAP)
        ):
            window.clear()
            continue
        window.append(i)
        if (
            _sustained(t, window[::-1])
            and dist(obs.points[i], obs.points[last]) >= CARRY_MIN_M
            and dist(obs.points[window[0]], obs.points[last]) < dist(obs.points[i], obs.points[last])
        ):
            return True
    return False


def _at_line(obs, recovery, pause, width):
    """Last measured joint challenge. Never extrapolate to an alleged ball outside the court."""
    t, j = recovery['start_ms'] / 1000, recovery['track_id']
    ids = []
    for i in _measured(obs, t - TOUCH_BEFORE_S, pause):
        f = obs.frames[i]
        p = obs.people[f].get(j)
        if (
            p
            and p[:2] == (recovery['team'], 'player')
            and dist(p[2], obs.points[i]) <= 1.05
            and _foot_distance(obs.pixels[i], p[3]) <= 0.13
        ):
            ids.append(i)
    if not _sustained(obs.times, ids) or not obs.times[ids[0]] <= t < obs.times[ids[-1]]:
        return None
    first, last = ids[0], ids[-1]
    line = 0 if obs.points[last, 1] < width / 2 else width
    if not (
        pause - obs.times[last] <= TOUCH_AFTER_S
        and abs(obs.points[last, 1] - line) <= TAKE_RADIUS_M < abs(obs.points[first, 1] - line)
    ):
        return None
    rival = recovery['opponent_track_id']
    closer = 0
    for i in ids:
        f = obs.frames[i]
        if obs.contacts.get(f) not in (None, j):
            return None
        people = obs.people[f]
        others = {k for k, p in people.items() if k != j and dist(p[2], obs.points[i]) <= TAKE_RADIUS_M}
        if others - {rival}:
            return None
        if (
            rival in others
            and people[rival][0] != recovery['team']
            and dist(people[j][2], obs.points[i]) < dist(people[rival][2], obs.points[i])
        ):
            closer += 1
    if closer >= MIN_OBS and closer >= 0.60 * len(ids) and _approach(obs, j, recovery['team'], first, last):
        return first, last, line
    return None


def _opposing_restart(obs, a, b, last, line, team):
    """Require a placed ball, two contacts by one taker and a clean path to sustained live possession."""
    t, xy = obs.times, obs.points
    run = next((r for r in obs.runs if r['ts_end'] > b), None)
    if not run or run['team'] == team or run['role'] != 'player' or abs(run['ts_start'] - b) > CONTROL_WINDOW_S:
        return None
    controlled = _spell(obs, dict(run, ts_start=max(b + 0.001, run['ts_start'])), ending=False)
    if (
        not controlled
        or obs.blocked(b + 0.001, t[controlled[-1]])
        or obs.blocked(a, t[controlled[-1]], replay_only=True)
    ):
        return None
    target = run['track_id']
    live = next((z for z in controlled if t[z] > b and obs.contacts.get(obs.frames[z]) == target), None)
    if live is None:
        return None
    placed = [
        i
        for i in _measured(obs, a, min(b, t[live]))
        if abs(xy[i, 1] - line) <= 1.0 and dist(xy[i], xy[last]) <= TAKE_RADIUS_M
    ]
    release = next((i for i in reversed(placed) if obs.contacts.get(obs.frames[i]) is not None), None)
    if release is None:
        return None
    still = [i for i in placed if t[release] - TOUCH_AFTER_S <= t[i] <= t[release] and dist(xy[i], xy[release]) <= 0.20]
    kicks = [(i, j) for i in still if (j := obs.contacts.get(obs.frames[i])) is not None]
    if not _sustained(t, still) or len(kicks) < 2 or len({j for i, j in kicks}) != 1:
        return None
    if any(j == target or obs.people[obs.frames[i]].get(j, ())[:2] != (run['team'], 'player') for i, j in kicks):
        return None
    path = _measured(obs, t[release], t[live])
    if (
        not _flight(obs, path)
        or not _path(xy[path], t[live] - t[release])
        or abs(xy[live, 1] - line) < CARRY_MIN_M
        or any(obs.contacts.get(obs.frames[i]) not in (None, target) for i in path[1:])
    ):
        return None
    return target, run['team'], _ms(t[live])


def review_losses(rows, obs, action, track_ids, length, width):
    live = [r for r in rows if not r['excluded']]
    _after_pass(live, obs, track_ids, length, width)
    for a, b in obs.stops:
        candidates = [
            r for r in live if r['kind'] == 'recovery' and not r.get('evidence') and a - 1 <= r['start_ms'] / 1000 < a
        ]
        if len(candidates) != 1:
            continue
        r = candidates[0]
        j, team = r['track_id'], r['team']
        if j not in track_ids or (j, r['start_ms']) not in obs.starts or not (edge := _at_line(obs, r, a, width)):
            continue
        first, last, line = edge
        restart = _opposing_restart(obs, a, b, last, line, team)
        if not restart or obs.blocked(obs.times[first], a - 0.001):
            continue
        receiver, other, ms = restart
        if (
            receiver not in track_ids
            or receiver == j
            or any(x is not r and _ms(obs.times[first]) <= x['start_ms'] <= ms for x in live)
        ):
            continue
        loss = action('turnover', team, r['start_ms'], j, 'touchline_loss')
        loss['start_xy'] = r['start_xy']
        gain = action('recovery', other, ms, receiver, 'touchline_loss')
        end_xy = _point(obs.points[last].tolist(), length, width)
        if loss['excluded'] or gain['excluded'] or not loss['start_xy'] or not gain['start_xy'] or not end_xy:
            continue
        loss.update(
            end_ms=_ms(obs.times[last]),
            end_xy=end_xy,
            opponent_track_id=receiver,
            opponent_ms=ms,
        )
        gain.update(opponent_track_id=j, opponent_ms=loss['start_ms'])
        rows.extend([loss, gain])
