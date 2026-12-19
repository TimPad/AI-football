"""Verify restarts inside a detected pause using the next live pass as a witness."""

from itertools import pairwise
from math import dist

import numpy as np
import polars as pl

from aifootball.analytics.events import MIN_PASS_FLIGHT_S
from aifootball.analytics.interceptions import CONTROL_WINDOW_S, _foot_distance
from aifootball.analytics.pass_review import _path, _set_ball, _sustained
from aifootball.analytics.team_transfer import _available, _flight, _spell
from aifootball.perception.ball import KEEP_RADIUS_M, MAX_BALL_SPEED_MS, MAX_PASS_FLIGHT_S, MIN_RUN_S
from aifootball.perception.ball_scale import R, edge_speeds
from aifootball.perception.pressure import MAX_GAP


def _onward(obs, run, following, receipt, pause_end, length, width):
    """The same receiver plays on across the end of the pause to a controlled teammate."""
    t = obs.times
    j, k = run['track_id'], following['track_id']
    if (
        j == k
        or run['team'] != following['team']
        or following['role'] != 'player'
        or not run['ts_end'] < pause_end <= following['ts_end']
        or pause_end - t[receipt[-1]] > CONTROL_WINDOW_S
        or not 0 < following['ts_start'] - run['ts_end'] <= MAX_PASS_FLIGHT_S
    ):
        return False
    right = _spell(obs, following, ending=False)
    if not right or obs.blocked(pause_end + 0.001, t[right[-1]]):
        return False
    last = obs.touches(k, following['ts_start'], t[right[-1]])[0]
    if t[last] < pause_end:
        return False
    # The release can be obscured. Only use a measured position still within
    # the receiver's hold radius. Do not book a second pass from this evidence.
    for i in reversed(obs.range(t[receipt[0]], run['ts_end'])):
        f = obs.frames[i]
        player = obs.people[f].get(j)
        if (
            obs.direct[i]
            and player
            and obs.owner.get(f) == (j, run['team'])
            and dist(obs.points[i], player[2]) <= KEEP_RADIUS_M
            and t[i] <= pause_end
            and _flight(obs, i, last, j, k, length, width)
        ):
            return True
    return False


def _kickoff(obs, previous, run, receive, length, width, measure):
    """Measure the launch up to the edge of frame, never interpolate the pan."""
    t = obs.times
    j, k = previous['track_id'], run['track_id']
    mid = np.array([length / 2, width / 2])
    held = _spell(obs, previous, ending=True)
    if not held or not all(dist(obs.points[i], mid) <= 3 * R for i in held):
        return None
    if np.max(np.linalg.norm(obs.points[held] - obs.points[held[0]], axis=1)) > R:
        return None
    measured = [i for i in range(held[-1] + 1, receive) if obs.direct[i]]
    if not measured:
        return None
    first, last = measured[0], measured[-1]
    if (
        obs.contacts.get(obs.frames[first]) != j
        or min(obs.pixels[last, 0], 1920 - obs.pixels[last, 0]) > 0.05 * 1920
        or t[receive] - t[last] > CONTROL_WINDOW_S
        or any(obs.contacts.get(obs.frames[i]) not in (None, j) for i in measured)
    ):
        return None
    proof = measure(
        t[first] - MAX_GAP,
        t[last],
        obs.pixels[last],
        sideline=False,
        launch=(obs.frames[first], obs.pixels[held[-1]], obs.pixels[first]),
    )
    if not proof:
        return None
    ts, frames, samples = proof
    # Time the pass at the last measured ball on the centre mark.
    still = [i for i in sorted(samples) if ts[i] < t[first] and dist(samples[i][0], mid) <= 2 * R]
    if not still:
        return None
    ids = [i for i in sorted(samples) if i >= still[-1]]
    if not _sustained(ts, ids) or frames[ids[-1]] != obs.frames[last]:
        return None
    xy = np.array([samples[i][0] for i in ids])
    dt = ts[ids[-1]] - ts[ids[0]]
    if (
        not _path(xy, dt)
        or np.any(edge_speeds(ts[ids], xy) > MAX_BALL_SPEED_MS)
        or not MIN_PASS_FLIGHT_S <= t[receive] - ts[ids[0]] <= CONTROL_WINDOW_S
    ):
        return None
    sender = obs.people[frames[ids[0]]].get(j)
    if any(
        f not in obs.people or j not in obs.people[f] or obs.people[f][j][:2] != (previous['team'], 'player')
        for f in (frames[i] for i in still)
    ):
        return None
    if not sender or _foot_distance(samples[ids[0]][1], sender[3]) > 0.42:
        return None
    # Only accept a unique teammate on the outgoing ray when the camera catches up.
    visible = next((i for i in range(last + 1, receive + 1) if k in obs.people[obs.frames[i]]), None)
    if visible is None:
        return None
    people = obs.people[obs.frames[visible]]
    velocity = (xy[-1] - xy[0]) / dt
    if people[k][:2] != (run['team'], 'player'):
        return None
    target = people[k][2]
    travel = (target - xy[-1]) @ velocity / (velocity @ velocity)
    if (
        not 0 < travel <= MIN_PASS_FLIGHT_S
        or abs(t[visible] - ts[ids[-1]] - travel) > MIN_PASS_FLIGHT_S
        or not _path(np.vstack([xy, target]), dt + travel)
        or any(q != k and dist(p[2], target) <= KEEP_RADIUS_M for q, p in people.items())
    ):
        return None
    return j, round(ts[ids[0]] * 1000), xy[0].round(3).tolist(), 'kickoff'


def _placement(obs, boxes, release, receive, width, measure):
    t = obs.times[release]
    proof = measure(t - 2 * MIN_RUN_S, t - 0.045, obs.pixels[release], sideline=True)
    if not proof:
        return False
    ts, frames, samples = proof
    ids = sorted(samples)
    if not _sustained(ts, ids):
        return False
    xy = np.zeros((len(ts), 2))
    for i, (point, uv) in samples.items():
        f = frames[i]
        if (
            f not in boxes
            or _foot_distance(uv, boxes[f]) > 0.42
            or any(_foot_distance(uv, p[3]) <= 0.42 for p in obs.people[f].values())
        ):
            return False
        xy[i] = point
    gap = t - ts[ids[-1]]
    delta = dist(xy[ids[-1]], obs.points[release])
    direct = [i for i in range(release, receive + 1) if obs.direct[i]]
    return (
        0 < gap <= MAX_GAP
        and 2 * R < delta <= MAX_BALL_SPEED_MS * gap
        and _set_ball(ts, xy, ids, width)
        and _path(np.vstack([xy[ids[-1]], obs.points[direct]]), obs.times[receive] - ts[ids[-1]])
    )


def _kick_in(obs, candidates, tracks, run, receive, start, length, width, measure):
    """Require the taker to be back on the pitch by receipt, on the same continuous track."""
    t = obs.times
    k = run['track_id']
    for i in obs.range(max(start, t[receive] - CONTROL_WINDOW_S), t[receive] - MIN_PASS_FLIGHT_S):
        if not obs.direct[i] or min(abs(obs.points[i, 1]), abs(width - obs.points[i, 1])) > 0.60:
            continue
        near = [j for j, box in candidates.get(obs.frames[i], {}).items() if _foot_distance(obs.pixels[i], box) <= 0.42]
        if len(near) != 1 or t[i] - 2 * MIN_RUN_S < start:
            continue
        j = near[0]
        if (
            j == k
            or j not in obs.people[obs.frames[receive]]
            or obs.people[obs.frames[receive]][j][:2] != (run['team'], 'player')
            or not _flight(obs, i, receive, j, k, length, width)
        ):
            continue
        a = t[i] - 2 * MIN_RUN_S
        tr = tracks.filter((pl.col('track_id') == j) & pl.col('ts').is_between(a - 1e-6, t[receive] + 1e-6)).sort('ts')
        if (
            not len(tr)
            or set(tr['team']) != {run['team']}
            or set(tr['role']) != {'player'}
            or tr['ts'][0] - a > MAX_GAP
            or tr['frame_id'][-1] != obs.frames[receive]
            or not _sustained(tr['ts'].to_numpy(), list(range(len(tr))))
            or tr['frame_id'][1] <= tr['frame_id'][0]
            or np.any(np.diff(tr['frame_id']) != tr['frame_id'][1] - tr['frame_id'][0])
        ):
            return None
        rects = tr.select('x1', 'y1', 'x2', 'y2').rows()
        if any(min(p[2], q[2]) <= max(p[0], q[0]) or min(p[3], q[3]) <= max(p[1], q[1]) for p, q in pairwise(rects)):
            return None
        boxes = {
            f: box for f, *box in tr.filter(~pl.col('in_pitch')).select('frame_id', 'x1', 'y1', 'x2', 'y2').iter_rows()
        }
        if _placement(obs, boxes, i, receive, width, measure):
            return j, round(t[i] * 1000), obs.points[i].round(3).tolist(), 'kick_in_return'
        return None
    return None


def recover_restarts(rows, obs, action, tracks, track_ids, length, width, measure):
    outside = {}
    for f, j, *bb in (
        tracks.filter((~pl.col('in_pitch')) & (pl.col('role') == 'player'))
        .select('frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2')
        .iter_rows()
    ):
        outside.setdefault(f, {})[j] = bb
    t = obs.times
    for previous, run, following in zip(obs.runs, obs.runs[1:], obs.runs[2:], strict=False):
        k = run['track_id']
        if run['role'] != 'player' or k not in track_ids:
            continue
        pause = next(((a, b) for a, b in obs.stops if a < run['ts_start'] < b and run['ts_end'] < b), None)
        if not pause or obs.blocked(pause[0], following['ts_end'], replay_only=True):
            continue
        spell = _spell(obs, run, ending=False)
        if not spell or not _onward(obs, run, following, spell, pause[1], length, width):
            continue
        end = obs.touches(k, run['ts_start'], t[spell[-1]])[0]
        if not _available(rows, run['ts_start'], t[end]):
            continue
        proof = None
        if (
            previous['team'] == run['team']
            and previous['role'] == 'player'
            and previous['track_id'] != k
            and pause[0] < previous['ts_end'] < run['ts_start']
            and run['ts_start'] - previous['ts_end'] <= MAX_PASS_FLIGHT_S
        ):
            proof = _kickoff(obs, previous, run, end, length, width, measure)
        if proof is None:
            proof = _kick_in(obs, outside, tracks, run, end, max(pause[0], previous['ts_end']), length, width, measure)
        if not proof:
            continue
        j, ms, xy, reason = proof
        # Even a previously excluded pass must retain its unique source key.
        if (
            j not in track_ids
            or ms <= 1000 * pause[0]
            or not _available(rows, ms / 1000, t[end])
            or any(r['kind'] == 'pass' and r['track_id'] == j and r['start_ms'] == ms for r in rows)
        ):
            continue
        row = action('pass', run['team'], ms, j, reason)
        row.update(
            success=True,
            excluded=False,
            start_xy=xy,
            end_ms=round(t[end] * 1000),
            recipient_track_id=k,
            end_xy=obs.points[end].round(3).tolist(),
        )
        rows.append(row)
