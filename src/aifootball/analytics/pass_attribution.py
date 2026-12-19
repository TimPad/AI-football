"""Flag failed pass attempts explained by a ball travelling past a field player."""

from math import dist

from aifootball.analytics.interceptions import CONTROL_WINDOW_S, TOUCH_AFTER_S, _changes_motion, _sender_played
from aifootball.analytics.pass_review import _path, _sustained
from aifootball.analytics.team_transfer import _spell
from aifootball.perception.ball import KEEP_RADIUS_M, MAX_PASS_FLIGHT_S, MIN_RUN_S, TAKE_RADIUS_M
from aifootball.perception.pressure import MAX_GAP, MIN_SPAN


def _opponent_first(obs, run, last):
    """A distinct opponent is already on the ball while the putative sender closes down."""
    t, end = obs.times, run['ts_end']
    rival = None
    samples = []
    for i in obs.range(t[last], end):
        f = obs.frames[i]
        other = obs.contacts.get(f)
        if i == last or other is None or not obs.direct[i]:
            continue
        sender = obs.people[f].get(run['track_id'])
        player = obs.people[f].get(other)
        if (
            not player
            or not sender
            or player[0] == run['team']
            or sender[0] != run['team']
            or (rival is not None and rival != other)
            or dist(obs.points[i], sender[2]) <= TAKE_RADIUS_M
            or dist(obs.points[i], player[2]) > TAKE_RADIUS_M
            or (samples and t[i] - t[samples[-1][0]] > MAX_GAP)
        ):
            return False
        samples.append((i, sender[2]))
        rival = other
    if len(samples) < 2:
        return False
    (first, origin), (last_seen, destination) = samples[0], samples[-1]
    return (
        end - t[first] >= MIN_SPAN
        and end - t[last_seen] <= TOUCH_AFTER_S
        and dist(destination, obs.points[first]) < dist(origin, obs.points[first])
        and dist(destination, obs.points[last_seen]) < dist(origin, obs.points[first])
    )


def _reason(obs, previous, run, following, unconfirmed):
    t, xy = obs.times, obs.points
    j, start, end = run['track_id'], run['ts_start'], run['ts_end']
    hits = obs.touches(j, start, end)
    if (
        not hits
        or t[hits[0]] - start > MAX_GAP
        or t[hits[-1]] - t[hits[0]] >= MIN_SPAN
        or _spell(obs, run, ending=False)
        or _spell(obs, run, ending=True)
    ):
        return None

    # Check for a release even on a single touch, using both the local motion
    # and the longer baseline on either side of the player's feet.
    a = t[hits[0]] - TOUCH_AFTER_S
    b = min(following['ts_start'], t[hits[-1]] + 2 * MIN_RUN_S)
    direct = [i for i in obs.range(a, b) if obs.direct[i]]
    before = [i for i in direct if i <= hits[0]]
    after = [i for i in direct if i >= hits[-1]]
    if (
        not _sustained(t, before)
        or not _path(xy[before], t[before[-1]] - t[before[0]])
        or len(after) < 3
        or not _path(xy[after], t[after[-1]] - t[after[0]])
        or any(obs.contacts.get(obs.frames[i]) not in (None, previous['track_id'], j) for i in before)
        or _sender_played(t[direct], xy[direct], [direct.index(i) for i in hits])
    ):
        return None
    left, right = direct[0], direct[-1]
    if any(_changes_motion(t, xy, i, left, right) or _changes_motion(t, xy, i, right, left) for i in hits):
        return None

    person = obs.people[obs.frames[right]].get(j)
    if (
        t[right] >= end
        and person
        and person[0] == run['team']
        and dist(xy[right], person[2]) > KEEP_RADIUS_M
        and _sustained(t, after)
        and _sustained(t, direct)
        and _path(xy[direct], t[right] - t[left])
        and all(obs.contacts.get(obs.frames[i]) is None for i in after[1:])
    ):
        return 'pass_through'

    # A gap cannot prove continuous flight or possession. Require positive
    # opposing contacts before the nominal release and no confirmed turnover in.
    incoming = (previous['track_id'], round(previous['ts_end'] * 1000), j, round(start * 1000))
    if (
        previous['team'] == following['team']
        and incoming in unconfirmed
        and t[right] < end
        and _opponent_first(obs, run, hits[-1])
    ):
        return 'pressing'
    return None


def review_pass_attribution(rows, obs):
    """Keep the original row and ownership stream. A missing loss alone never vetoes a pass."""
    unconfirmed = {
        (r['track_id'], r['start_ms'], r['opponent_track_id'], r['opponent_ms'])
        for r in rows
        if r['kind'] == 'turnover' and not r['excluded'] and r.get('evidence') == 'no_control'
    }
    ends = {(r['track_id'], round(r['ts_end'] * 1000)): i for i, r in enumerate(obs.runs)}
    for r in rows:
        if r['kind'] != 'pass' or r['success'] is not False or r['excluded'] or r.get('evidence'):
            continue
        key = r['track_id'], r['start_ms']
        idx = ends.get(key)
        if not idx or idx + 1 == len(obs.runs) or (*key, r['opponent_track_id'], r['end_ms']) not in unconfirmed:
            continue
        previous, run, following = obs.runs[idx - 1 : idx + 2]
        if (
            run['role'] != 'player'
            or run['team'] != r['team']
            or following['team'] == r['team']
            or following['track_id'] != r['opponent_track_id']
            or round(following['ts_start'] * 1000) != r['end_ms']
            or r['end_ms'] != r['opponent_ms']
            or run['ts_end'] - run['ts_start'] > CONTROL_WINDOW_S
            or not 0 < run['ts_start'] - previous['ts_end'] <= MAX_PASS_FLIGHT_S
            or not 0 < following['ts_start'] - run['ts_end'] <= MAX_PASS_FLIGHT_S
            or obs.blocked(min(previous['ts_end'], run['ts_start'] - TOUCH_AFTER_S), following['ts_start'])
        ):
            continue
        if reason := _reason(obs, previous, run, following, unconfirmed):
            r['evidence'] = reason
