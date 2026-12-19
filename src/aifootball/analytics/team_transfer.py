"""Check gaps between control runs for the private ledger only."""

from itertools import pairwise
from math import dist

import numpy as np
import polars as pl

from aifootball.analytics.events import CARRY_MIN_M, MIN_PASS_FLIGHT_S
from aifootball.analytics.interceptions import CONTROL_WINDOW_S, _foot_distance
from aifootball.analytics.pass_review import _path, _set_ball, _sustained
from aifootball.perception.ball import KEEP_RADIUS_M, MAX_BALL_SPEED_MS, MAX_PASS_FLIGHT_S
from aifootball.perception.ball_scale import R, geometry
from aifootball.perception.pressure import MAX_GAP, MIN_OBS


def _spell(obs, run, *, ending):
    """Measured support inside one qualifying owner run, including contact at the feet.

    Search from the transfer inward. Never combine observations across a dropout.
    """
    t = obs.times
    a, b = run['ts_start'], run['ts_end']
    j = run['track_id']
    if ending:
        a = max(a, b - CONTROL_WINDOW_S)
    else:
        b = min(b, a + CONTROL_WINDOW_S)
    ids = obs.range(a, b)
    seq = []
    for i in reversed(ids) if ending else ids:
        f = obs.frames[i]
        if obs.owner.get(f) != (j, run['team']):
            break
        if not obs.direct[i] or j not in obs.people[f]:
            continue
        if seq and abs(t[i] - t[seq[-1]]) > MAX_GAP:
            seq = []
        seq.append(i)
        observed = seq[::-1] if ending else seq
        if _sustained(t, observed) and sum(obs.contacts.get(obs.frames[k]) == j for k in seq) >= 2:
            return observed
    return []


def _flight(obs, first, last, sender, receiver, length, width):
    """One direct run must independently prove the path, even if an endpoint is occluded."""
    t = obs.times
    duration = t[last] - t[first]
    if not MIN_PASS_FLIGHT_S <= duration <= MAX_PASS_FLIGHT_S:
        return False
    direct = [i for i in range(first, last + 1) if obs.direct[i]]
    if any(obs.contacts.get(obs.frames[i]) not in (None, sender, receiver) for i in direct):
        return False
    if any(obs.owner.get(obs.frames[i], (None,))[0] not in (None, sender, receiver) for i in direct):
        return False
    if len(direct) < MIN_OBS:
        return False
    xy = obs.points[direct]
    if not all(0 <= x <= length and 0 <= y <= width for x, y in xy) or not _path(xy, duration):
        return False
    if np.any(np.linalg.norm(np.diff(xy, axis=0), axis=1) > MAX_BALL_SPEED_MS * np.diff(t[direct])):
        return False
    sections = []
    for i in direct:
        if not sections or t[i] - t[sections[-1][-1]] > MAX_GAP:
            sections.append([])
        sections[-1].append(i)
    good = [s for s in sections if _sustained(t, s) and _path(obs.points[s], t[s[-1]] - t[s[0]])]
    return len(good) == 1 and max(t[good[0][0]] - t[first], t[last] - t[good[0][-1]]) <= MIN_PASS_FLIGHT_S


def _available(rows, start, end):
    return not any(
        r['kind'] in ('pass', 'recovery', 'shot', 'turnover', 'save', 'tackle', 'interception')
        and not r['excluded']
        and r['start_ms'] <= end * 1000
        and r['end_ms'] >= (start - 0.05) * 1000
        for r in rows
    )


def _restart(obs, start, end, run, length, width, attack, xy):
    pauses = [(a, b) for a, b in obs.stops if a <= end and b >= start]
    if not pauses:
        return True
    if len(pauses) != 1:
        return False
    a, b = pauses[0]
    if not a < start or b > end + CONTROL_WINDOW_S or run['ts_end'] < b:
        return False
    # In the corner, fetching an out-of-play ball for the keeper looks just like a pass.
    # Require the return to play to be distinct from that exchange.
    gx = (attack or {}).get(run['team'])
    if gx is None:
        return False
    own = length - gx
    return not (abs(xy[0] - own) <= KEEP_RADIUS_M and min(xy[1], width - xy[1]) <= KEEP_RADIUS_M)


def _complete(rows, obs, action, a, b, first, last, length, width, attack, evidence):
    t = obs.times
    j, k = a['track_id'], b['track_id']
    if not _available(rows, t[first], t[last]) or not _flight(obs, first, last, j, k, length, width):
        return False
    if not _restart(obs, t[first], t[last], b, length, width, attack, obs.points[first]):
        return False
    row = action('pass', a['team'], round(t[first] * 1000), j, evidence)
    # This decision is local. Never lift a stoppage for other actions or join possession chains across it.
    row.update(
        success=True,
        excluded=False,
        recipient_track_id=k,
        end_ms=round(t[last] * 1000),
        end_xy=obs.points[last].round(3).tolist(),
    )
    rows.append(row)
    return True


def _corner_loss(rows, obs, action, a, b, gx, length, width):
    """Measured carry into the corner followed by an exit and the opposite keeper collecting."""
    t, u = a['ts_end'], b['ts_start']
    if (
        gx is None
        or t - a['ts_start'] < CONTROL_WINDOW_S
        or not any(t - 1 <= s <= t + 1 and s < u <= e + 1 for s, e in obs.stops)
    ):
        return
    j, k = a['track_id'], b['track_id']
    hits = obs.touches(j, max(t - 2 * CONTROL_WINDOW_S, a['ts_start']), t)
    right = _spell(obs, b, ending=False)
    ts = obs.times
    if not right or not _sustained(ts, hits) or t - ts[hits[-1]] > CONTROL_WINDOW_S:
        return
    if obs.blocked(ts[hits[0]], ts[right[-1]], replay_only=True) or not _available(rows, ts[hits[-1]], u):
        return
    side = 0 if obs.points[hits[-1], 1] < width / 2 else width

    def outside(i):
        return obs.points[i, 1] - width if side else -obs.points[i, 1]

    out = [
        i
        for i in obs.range(t - 0.48, min(t + 0.60, u))
        if obs.direct[i] and outside(i) > 0.20 and abs(obs.points[i, 0] - gx) < KEEP_RADIUS_M
    ]
    if not out:
        return
    path = [i for i in range(hits[-1], out[0] + 1) if obs.direct[i]]
    if (
        not _sustained(ts, path)
        or outside(path[0]) >= 0
        or dist(obs.points[path[0]], obs.points[path[-1]]) < CARRY_MIN_M
    ):
        return
    if any(
        abs(obs.points[q, 0] - gx) > abs(obs.points[p, 0] - gx) + R or outside(q) < outside(p) - R
        for p, q in pairwise(path)
    ):
        return
    if any(obs.owner.get(obs.frames[i], (None,))[0] not in (None, j) for i in path):
        return
    inside = next((i for i in reversed(path) if outside(i) <= 0), None)
    if inside is None or not 0 <= obs.points[inside, 0] <= length:
        return
    start = round(ts[hits[-1]] * 1000)
    end = round(ts[inside] * 1000)
    gain = round(u * 1000)
    if not start < end < gain:
        return
    loss = action('turnover', a['team'], start, j, 'corner_exit')
    recovery = action('recovery', b['team'], gain, k, 'corner_exit')
    loss.update(
        end_ms=end, end_xy=obs.points[inside].round(3).tolist(), opponent_ms=gain, opponent_track_id=k, excluded=False
    )
    recovery.update(opponent_ms=start, opponent_track_id=j, excluded=False)
    rows.extend([loss, recovery])


def recover_transfers(rows, obs, action, track_ids, attack, length, width, camera=None):
    ts = obs.times
    for a, b in pairwise(obs.runs):
        j, k = a['track_id'], b['track_id']
        t, u = a['ts_end'], b['ts_start']
        if (
            j == k
            or j not in track_ids
            or k not in track_ids
            or a['role'] != 'player'
            or not 0 < u - t <= MAX_PASS_FLIGHT_S
        ):
            continue
        if a['team'] != b['team']:
            if b['role'] == 'goalkeeper':
                _corner_loss(rows, obs, action, a, b, (attack or {}).get(a['team']), length, width)
            continue
        if b['role'] != 'player' or any(
            r['kind'] == 'pass' and r['track_id'] == j and abs(r['start_ms'] - t * 1000) < 50 for r in rows
        ):
            continue
        x, y = _spell(obs, a, ending=True), _spell(obs, b, ending=False)
        if not x or not y or obs.blocked(ts[x[0]], ts[y[-1]], replay_only=True):
            continue
        first = obs.touches(j, ts[x[0]], t)[-1]
        last = obs.touches(k, u, ts[y[-1]])[0]
        if max(t - ts[first], ts[last] - u) <= 0.8 and _complete(
            rows, obs, action, a, b, first, last, length, width, attack, 'team_flight'
        ):
            continue
        if camera is not None and u - t >= MIN_PASS_FLIGHT_S:
            boundary = _sideline(obs, *camera, a, b, obs.touches(k, u, ts[y[-1]]), width)
            if boundary:
                release, receipts = boundary
                for touch in receipts:
                    if _complete(rows, obs, action, a, b, release, touch, length, width, attack, 'touchline'):
                        break


def _sideline(obs, tracks, raw, registration, venue, a, b, right, width):
    """The pitch mask can omit a taker who steps out to place the ball.

    Use the original uninterrupted boxes at the line. Measure the stationary ball
    from the camera ray at its physical radius, not the bottom of its box.
    """
    t, u = a['ts_end'], b['ts_start']
    if registration is None or venue is None or venue.H is None or not any(s <= t < u and u <= e for s, e in obs.stops):
        return None
    ids = [
        i
        for i in obs.range(t, u)
        if obs.direct[i] and min(abs(obs.points[i, 1]), abs(obs.points[i, 1] - width)) <= 0.60
    ]
    if len(ids) < MIN_OBS or not any(obs.frames[i] not in obs.owner for i in ids):
        return None
    j = a['track_id']
    back = next(
        (
            i
            for i in obs.range(t + MAX_GAP, u + CONTROL_WINDOW_S)
            if j in obs.people[obs.frames[i]] and obs.people[obs.frames[i]][j][0] == a['team']
        ),
        None,
    )
    if back is None or obs.blocked(t, obs.times[back], replay_only=True):
        return None
    boxes = tracks.filter((pl.col('track_id') == j) & pl.col('ts').is_between(t, obs.times[back])).sort('ts')
    if (
        not len(boxes)
        or boxes['team'].to_list() != [a['team']] * len(boxes)
        or boxes['role'].to_list() != ['player'] * len(boxes)
    ):
        return None
    frames = boxes['frame_id'].to_list()
    if (
        not _sustained(boxes['ts'].to_numpy(), list(range(len(boxes))))
        or any(v <= p for p, v in pairwise(frames))
        or frames[0] != a['frame_end']
        or frames[-1] != obs.frames[back]
    ):
        return None
    for prev, cur in pairwise(boxes.select('x1', 'y1', 'x2', 'y2').iter_rows()):
        if min(prev[2], cur[2]) <= max(prev[0], cur[0]) or min(prev[3], cur[3]) <= max(prev[1], cur[1]):
            return None
    rects = {
        f: bb for f, *bb in boxes.filter(~pl.col('in_pitch')).select('frame_id', 'x1', 'y1', 'x2', 'y2').iter_rows()
    }

    def near(i):
        f = obs.frames[i]
        return (
            f in rects
            and _foot_distance(obs.pixels[i], rects[f]) <= 0.42
            and not any(_foot_distance(obs.pixels[i], box) <= 0.42 for _, _, _, box in obs.people[f].values())
        )

    ids = [i for i in ids if near(i)]
    if len(ids) < MIN_OBS + 1:
        return None
    fields = [f'h{i}' for i in range(9)]
    seq = pl.DataFrame(
        {
            'frame_id': [obs.frames[i] for i in ids],
            'x': [float(obs.pixels[i, 0]) for i in ids],
            'y': [float(obs.pixels[i, 1]) for i in ids],
        }
    ).cast({'frame_id': pl.Int32})
    det = raw.filter(pl.col('cls') == 'ball').select(
        'frame_id',
        x=((pl.col('x1') + pl.col('x2')) / 2).cast(pl.Float64),
        y=pl.col('y2').cast(pl.Float64),
        cy=(pl.col('y1') + pl.col('y2')) / 2,
    )
    data = (
        seq.join(det, on=['frame_id', 'x', 'y'])
        .join(registration.filter(pl.col('status') == 'ok').select('frame_id', *fields), on='frame_id')
        .sort('frame_id')
    )
    if data['frame_id'].to_list() != seq['frame_id'].to_list():
        return None
    H = venue.H @ data.select(fields).to_numpy().reshape(-1, 3, 3)
    if not np.isfinite(H).all() or np.any(np.linalg.matrix_rank(H) != 3):
        return None
    with np.errstate(divide='ignore', invalid='ignore'):
        try:
            xy, ok, _, ht, _ = geometry(H, data.select('x', 'cy').to_numpy())
        except np.linalg.LinAlgError:
            return None
    if not (ok & (ht > R)).all():
        return None
    for m in range(MIN_OBS, len(ids)):
        if obs.times[ids[m]] - obs.times[ids[m - 1]] > MIN_PASS_FLIGHT_S:
            continue
        if (
            _set_ball(obs.times[ids], xy, list(range(m)), width)
            and 0 <= xy[m, 1] <= width
            and dist(xy[m - 1], xy[m]) > 2 * R
        ):
            if not t < obs.times[ids[m]] < obs.times[back]:
                return None
            return ids[m], [i for i in right if obs.times[i] - obs.times[right[0]] <= MAX_GAP]
    return None
