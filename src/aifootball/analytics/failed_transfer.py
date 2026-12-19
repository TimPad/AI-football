"""Corroborate an incomplete pass and a change of team in the private ledger."""

from math import dist

import numpy as np
import polars as pl

from aifootball.analytics.events import MIN_PASS_FLIGHT_S, SHOT_SPEED_MS, SHOT_WINDOW_S
from aifootball.analytics.interceptions import CONTROL_WINDOW_S
from aifootball.analytics.pass_review import MIN_PASS_SPEED, _straight, _sustained
from aifootball.analytics.team_transfer import _available, _spell
from aifootball.perception.ball import (
    KEEP_RADIUS_M,
    MAX_BALL_GAP_S,
    MAX_BALL_SPEED_MS,
    MAX_PASS_FLIGHT_S,
    TAKE_RADIUS_M,
    TEAMS,
)
from aifootball.perception.ball_scale import R
from aifootball.perception.pressure import MAX_GAP, _contacts


def _record(rows, action, source, release, loss, position, opponent, gain, proof):
    """The pass and the loss belong to the sender. Control can be confirmed later."""
    j, team = source
    k, other = opponent
    start, end, received = (round(1000 * float(t)) for t in (release, loss, gain))
    attempt = action('pass', team, start, j, proof)
    turnover = action('turnover', team, start, j, proof)
    recovery = action('recovery', other, received, k, proof)
    for r in (attempt, turnover):
        r.update(end_ms=end, end_xy=position, excluded=False)
    attempt.update(success=False)
    turnover.update(opponent_track_id=k, opponent_ms=received)
    recovery.update(excluded=False, opponent_track_id=j, opponent_ms=start)
    if received == end:
        recovery['start_xy'] = position
    rows.extend((attempt, turnover, recovery))


def _held(obs, raw, start, side, goal, threshold):
    """Confirm a moving hold on a single keeper track after the ball reappears.

    Projecting a carried ball onto the floor can put it far from the keeper's
    feet. Use its measured centre relative to the torso in the original frames.
    """
    t = obs.times
    window = obs.range(start, start + CONTROL_WINDOW_S)
    boxes = {}
    for f, x, y, w, h in (
        raw.filter(
            (pl.col('cls') == 'ball')
            & (pl.col('conf') >= threshold)
            & pl.col('frame_id').is_between(obs.frames[window.start], obs.frames[window.stop - 1])
        )
        .select('frame_id', 'x1', 'y1', 'x2', 'y2')
        .iter_rows()
    ):
        boxes.setdefault(f, []).append(((x + w) / 2, h, (y + h) / 2))
    seq, offsets = [], []
    keeper = None
    for i in window:
        f = obs.frames[i]
        if not obs.direct[i]:
            continue
        hits = [(x, y) for x, b, y in boxes.get(f, ()) if dist((x, b), obs.pixels[i]) < 0.01]
        if len(hits) != 1:
            continue
        u, v = hits[0]
        candidates = []
        for j, (team, role, pt, rect) in obs.people[f].items():
            if team != side or role != 'goalkeeper' or abs(pt[0] - goal) > 2 * KEEP_RADIUS_M:
                continue
            l, a, r, b = rect
            size = max(b - a, r - l)
            if size < 35 or not l <= u <= r or not a <= v <= b:
                continue
            offset = (np.array([u, v]) - [(l + r) / 2, (a + b) / 2]) / size
            if np.linalg.norm(offset) <= 0.45:
                candidates.append((j, offset))
        if not candidates:
            continue
        if len(candidates) != 1:
            return None
        j, p = candidates[0]
        if keeper is not None and j != keeper:
            return None
        keeper = j
        if seq and (t[i] - t[seq[-1]] > MAX_GAP or dist(p, offsets[0]) > 0.22):
            seq, offsets = [], []
        seq.append(i)
        offsets.append(p)
        if _sustained(t, seq) and dist(obs.pixels[i], obs.pixels[seq[0]]) >= 0.22 * size:
            return keeper, seq[0], seq[-1]
    return None


def recover_crosses(rows, obs, action, raw, attack, width, track_ids, threshold):
    """A kick-in rejected as a shot, a defensive touch, then a secure keeper hold."""
    if not attack or raw is None:
        return
    t = obs.times
    for shot in [r for r in rows if r.get('evidence') == 'restart_cross' and r['on_target'] is False]:
        j, team = shot['track_id'], shot['team']
        goal = attack.get(team)
        run = obs.ends.get((j, shot['start_ms']))
        if not run or goal is None or j not in track_ids or run['role'] != 'player':
            continue
        before = _spell(obs, run, ending=True)
        if not before:
            continue
        first = next(i for i in reversed(before) if obs.contacts.get(obs.frames[i]) == j)
        a = t[first]
        x, y = obs.points[first]
        if min(abs(y), abs(width - y)) > 0.6 or run['ts_end'] - a > CONTROL_WINDOW_S:
            continue
        # Both a close contact and a direct measurement of the new owner are
        # required. A ball simply passing the defender cannot establish a loss.
        hits = []
        for i in obs.range(a + MIN_PASS_FLIGHT_S, a + SHOT_WINDOW_S):
            f = obs.frames[i]
            k = obs.contacts.get(f)
            if not obs.direct[i] or k not in obs.people[f]:
                continue
            side, role, _, _ = obs.people[f][k]
            if side != team and role == 'player' and obs.owner.get(f) == (k, side):
                hits.append((i, k, side))
        if len(hits) < 2 or len({k for _, k, _ in hits}) != 1 or t[hits[1][0]] - t[hits[0][0]] > MAX_GAP:
            continue
        i, k, side = hits[0]
        b = t[i]
        p = obs.points[i]
        if not (
            abs(p[0] - goal) <= KEEP_RADIUS_M < abs(x - goal)
            and abs(p[1] - width / 2) <= KEEP_RADIUS_M
            and SHOT_SPEED_MS <= dist(obs.points[first], p) / (b - a) <= MAX_BALL_SPEED_MS
        ):
            continue
        held = _held(obs, raw, b, side, goal, threshold)
        if not held:
            continue
        keeper, gain, last = held
        if (
            keeper not in track_ids
            or t[gain] - a > MAX_PASS_FLIGHT_S
            or obs.blocked(t[before[0]], t[last], replay_only=True)
        ):
            continue
        # The stop must already have ended by the hold. Do not join two restarts.
        stops = [(l, h) for l, h in obs.stops if h >= a and l <= t[last]]
        if len(stops) != 1 or not stops[0][0] <= a < b <= stops[0][1] <= t[gain]:
            continue
        if not _available((r for r in rows if r is not shot), a, t[last]):
            continue
        if any(obs.contacts.get(obs.frames[q]) not in (None, j) for q in obs.range(a, run['ts_end'])):
            continue
        if any(obs.contacts.get(obs.frames[q]) not in (None, k, keeper) for q in obs.range(run['ts_end'], t[last])):
            continue
        _record(rows, action, (j, team), a, b, p.round(3).tolist(), (keeper, side), t[gain], 'cross_claim')


def _contest(samples, ts, ids, people, hits, sender, defender):
    """Check a ball reversal under pressure, independent of the legacy owner hold.

    Keep both players in the distance ranking. Require a sustained series of
    unambiguous contacts spanning the turn AND a sustained interval nearest
    the defender after the ball has left the passer's retention radius.
    """
    if 0 not in samples or hits.get(ids[0]) != sender:
        return None
    flight, close, touches = [], [], []
    exited = None
    for i, (point, _) in sorted(samples.items()):
        f = ids[i]
        who = hits.get(f)
        boxes = people[f]
        if sender not in boxes or defender not in boxes:
            return None
        if flight and ts[i] - ts[flight[-1]] > MAX_GAP:
            return None
        if who not in (sender, defender, None) or (touches and who == sender):
            return None
        if who == defender:
            touches.append(i)
        if exited is None and dist(point, boxes[sender][2]) > KEEP_RADIUS_M:
            exited = i
        flight.append(i)
        if exited is None:
            continue
        d = dist(point, boxes[defender][2])
        if d > TAKE_RADIUS_M or any(dist(point, p[2]) <= d for k, p in boxes.items() if k != defender):
            return None
        close.append(i)
        if not (_sustained(ts, close) and _sustained(ts, touches)):
            continue
        # The challenge must turn the ball back away from the intended path.
        # Passing near a defender without a change of motion is insufficient.
        turn = max(close, key=lambda j: dist(samples[j][0], samples[0][0]))
        incoming = [j for j in flight if j <= turn]
        before = [j for j in touches if j < turn]
        after = [j for j in touches if j > turn]
        if len(before) < 2 or len(after) < 2 or not _sustained(ts, incoming):
            continue
        path = np.array([samples[j][0] for j in incoming])
        move = path[-1] - path[0]
        outgoing = point - path[-1]
        duration = ts[turn] - ts[0]
        if (
            not MIN_PASS_FLIGHT_S <= duration <= CONTROL_WINDOW_S
            or np.linalg.norm(move) < MIN_PASS_SPEED * duration
            or np.linalg.norm(outgoing) < MIN_PASS_SPEED * (ts[i] - ts[turn])
            or move @ outgoing >= 0
        ):
            return None
        if not _straight(path, move):
            return None
        contact = after[0]
        # Do not backdate the loss to the first proximity on the incoming leg.
        if dist(samples[contact][0], people[ids[contact]][sender][2]) <= KEEP_RADIUS_M:
            return None
        return float(ts[contact]), samples[contact][0].round(3).tolist()
    return None


def recover_contests(rows, obs, action, players, tracks, track_ids, measure):
    if measure is None:
        return
    times = obs.times
    for i in np.flatnonzero(np.diff(times) > MAX_BALL_GAP_S):
        f, t = obs.frames[i], times[i]
        if not obs.direct[i] or f not in obs.owner:
            continue
        j, team = obs.owner[f]
        k = obs.contacts.get(f)
        if (
            k not in track_ids
            or j not in track_ids
            or k not in obs.people[f]
            or j not in obs.people[f]
            or obs.people[f][k][0] == team
            or obs.people[f][k][1] != 'player'
            or obs.people[f][j][1] != 'player'
        ):
            continue
        side = obs.people[f][k][0]
        left = obs.touches(j, t - CONTROL_WINDOW_S, t)
        if not left or len(obs.touches(k, t - MIN_PASS_FLIGHT_S, t)) < 2:
            continue
        start = times[left[-1]]
        run = next((a for a in obs.runs if a['track_id'] == j and a['ts_start'] <= start <= a['ts_end']), None)
        if run is None or t - start < MIN_PASS_FLIGHT_S or obs.blocked(start, start):
            continue
        support = _spell(obs, dict(run, ts_end=start), ending=True)
        end = t + 2 * MIN_PASS_FLIGHT_S
        if (
            not support
            or obs.blocked(times[support[0]], start)
            or obs.blocked(start, end, replay_only=True)
            or any(not (start < l <= t < h) for l, h in obs.stops if h >= start and l <= end)
            or any(obs.contacts.get(obs.frames[q]) not in (None, j) for q in range(support[-1], left[-1]))
            or not _available(rows, start, end)
            or any(obs.contacts.get(obs.frames[q]) not in (None, k) for q in range(left[-1] + 1, i + 1))
        ):
            continue
        # A pause can begin during the flight when the trajectory later dies.
        # Never resume a ball that was already dead at release.
        window = measure(start, end, obs.pixels[i], f)
        if window is None:
            continue
        ts, ids, samples = window
        if ids[0] != obs.frames[left[-1]] or dist(samples[0][0], obs.points[left[-1]]) > 2 * R:
            continue
        data = pl.DataFrame(
            [(ids[q], *xy, *pixel) for q, (xy, pixel) in samples.items()],
            schema=['frame_id', 'x_m', 'y_m', 'image_x', 'image_y'],
            orient='row',
        ).cast({'frame_id': pl.Int32})
        hits = _contacts(data, players.filter(pl.col('team').is_in(TEAMS)), tracks, {})
        if any(
            obs.people[u].get(k, (None, None))[:2] != (side, 'player')
            or obs.people[u].get(j, (None, None))[:2] != (team, 'player')
            for u in ids
        ):
            continue
        result = _contest(samples, ts, ids, obs.people, hits, j, k)
        if result is not None:
            contact, position = result
            _record(rows, action, (j, team), start, contact, position, (k, side), contact, 'contest_turn')
