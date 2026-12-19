"""Promote just the disputed loss on an existing long pass to the opposing keeper."""

from aifootball.analytics.events import SHOT_MAX_DIST_M
from aifootball.analytics.interceptions import CONTROL_WINDOW_S, _foot_distance, _near_body
from aifootball.analytics.team_transfer import _spell
from aifootball.perception.ball import KEEP_RADIUS_M, MAX_PASS_FLIGHT_S


def _onward(rows, obs, keeper):
    moves = [
        p
        for p in rows
        if p['kind'] == 'pass'
        and p['track_id'] == keeper['track_id']
        and p['team'] == keeper['team']
        and p['start_ms'] == round(keeper['ts_end'] * 1000)
    ]
    if len(moves) != 1 or moves[0]['excluded'] or not moves[0]['success']:
        return None
    p = moves[0]
    mate = obs.starts.get((p['recipient_track_id'], p['end_ms']))
    if mate and mate['team'] == keeper['team'] and mate['role'] == 'player':
        return _spell(obs, mate, ending=False)


def _pair(rows, loss, team):
    start, end = loss['start_ms'], loss['opponent_ms']
    j, k = loss['track_id'], loss['opponent_track_id']
    passes = []
    gains = []
    for r in rows:
        if r is loss or r['excluded'] or not start <= r['start_ms'] <= end:
            continue
        if (
            r['kind'] == 'pass'
            and r['track_id'] == j
            and r['team'] == loss['team']
            and r['start_ms'] == start
            and r['end_ms'] == end
            and r['opponent_track_id'] == k
            and r['success'] is False
        ):
            passes.append(r)
        elif (
            r['kind'] == 'recovery'
            and r['track_id'] == k
            and r['team'] == team
            and r['start_ms'] == end
            and r['opponent_ms'] == start
            and r['opponent_track_id'] == j
        ):
            gains.append(r)
        elif r['kind'] in ('turnover', 'recovery', 'shot', 'pass', 'save', 'tackle', 'interception', 'pickup'):
            return None
    if len(passes) == len(gains) == 1:
        return gains[0]['start_xy']


def keeper_losses(rows, obs, attack, measure):
    if not attack or measure is None:
        return
    for loss in rows:
        if loss.get('evidence') != 'no_control' or loss['excluded'] or not loss['start_xy']:
            continue
        j, k = loss['track_id'], loss['opponent_track_id']
        a, b = loss['start_ms'], loss['opponent_ms']
        left = obs.ends.get((j, a))
        right = obs.starts.get((k, b))
        goal = attack.get(loss['team'])
        if (
            not left
            or not right
            or goal is None
            or left['role'] != 'player'
            or right['role'] != 'goalkeeper'
            or right['team'] == left['team']
            or left['team'] != loss['team']
            or not CONTROL_WINDOW_S * 1000 < b - a <= MAX_PASS_FLIGHT_S * 1000
            or abs(left['xy_end'][0] - goal) <= SHOT_MAX_DIST_M
            or abs(right['xy_start'][0] - goal) > 2 * KEEP_RADIUS_M
        ):
            continue
        gain = _pair(rows, loss, right['team'])
        if not gain:
            continue
        launch = _spell(obs, left, ending=True)
        control = _spell(obs, right, ending=False)
        onward = _onward(rows, obs, right)
        if not launch or not control or not onward or obs.blocked(obs.times[launch[0]], obs.times[onward[-1]]):
            continue
        start = launch[-2]
        ids = obs.range(obs.times[start], right['ts_start'])
        if (
            obs.contacts.get(obs.frames[launch[-1]]) != j
            or not ids
            or any(
                obs.contacts.get(obs.frames[i]) not in (None, j, k)
                or (obs.direct[i] and obs.owner.get(obs.frames[i], (None,))[0] not in (None, j, k))
                for i in ids
            )
        ):
            continue
        people = [obs.people[obs.frames[i]] for i in ids]
        boxes = {i: p[k][3] for i, p in enumerate(people) if k in p and p[k][:2] == (right['team'], 'goalkeeper')}
        flight = measure(obs.times[ids], obs.frames[ids.start : ids.stop], left['ts_end'], left['xy_end'], boxes)
        if flight is None:
            continue
        points, kick = flight
        if j not in people[kick] or _foot_distance(points[kick], people[kick][j][3]) > 0.42:
            continue
        if any(
            _near_body(pixel, person[3])
            for i, pixel in points.items()
            for track, person in people[i].items()
            if track not in (j, k)
        ):
            continue
        loss.update(evidence='keeper_flight', end_ms=b, end_xy=gain)
