"""Link an independently detected win to the last opponent in control, once per contest."""

from math import dist

from aifootball.analytics.action_ledger import _ms, _point
from aifootball.analytics.interceptions import CONTROL_WINDOW_S, TOUCH_AFTER_S, TOUCH_BEFORE_S, _foot_distance
from aifootball.analytics.pass_review import _sustained
from aifootball.analytics.team_transfer import _spell
from aifootball.perception.ball import TAKE_RADIUS_M
from aifootball.perception.pressure import MAX_GAP, MIN_OBS, MIN_SPAN


def _series(times, indices):
    """Look for a complete measured interval without bridging any dropout."""
    begin = 0
    for end, i in enumerate(indices):
        if end and times[i] - times[indices[end - 1]] > MAX_GAP:
            begin = end
        for start in range(begin, end - MIN_OBS + 2):
            if times[i] - times[indices[start]] < MIN_SPAN:
                break
            if _sustained(times, indices[start : end + 1]):
                return indices[start : end + 1]
    return []


def _release(obs, team, at, winner, changes):
    # Do not search past a more recent owner with weak evidence.
    run = next((r for r in reversed(obs.runs) if r['ts_start'] < at and r['team'] == team), None)
    if not run or run['role'] != 'player':
        return None
    j = run['track_id']
    a, b = max(run['ts_start'], at - CONTROL_WINDOW_S), min(run['ts_end'], at)
    hits = obs.touches(j, a, b)
    if b - a < MIN_SPAN or not hits:
        return None
    if not _spell(obs, dict(run, ts_start=a, ts_end=b), ending=True):
        # Under pressure there may be just one isolated, unambiguous touch.
        # Also require the same measured owner at the feet and the independent correction.
        if not any(
            c['old'] == j and c['new'] == winner and c['team'] != team and abs(c['start_s'] - at) <= TOUCH_AFTER_S
            for c in changes
        ):
            return None
        near = []
        for i in obs.range(a, b):
            f = obs.frames[i]
            person = obs.people[f].get(j)
            if not obs.direct[i] or obs.owner.get(f) != (j, team) or not person or person[0] != team:
                continue
            if dist(person[2], obs.points[i]) <= TAKE_RADIUS_M and _foot_distance(obs.pixels[i], person[3]) <= 0.42:
                near.append(i)
        if not _series(obs.times, near):
            return None
    return j, hits[-1]


def _gain(obs, defense, at):
    """Find one winning track. Multiple spells of the same player are not multiple candidates."""
    target = defense['track_id']
    team = defense['team']
    gains = {}
    for run in obs.runs:
        j = run['track_id']
        if run['team'] != team or (target is not None and j != target):
            continue
        a, b = max(run['ts_start'], at), min(run['ts_end'], at + CONTROL_WINDOW_S)
        if b - a < MIN_SPAN or not obs.touches(j, at - TOUCH_BEFORE_S, at + TOUCH_AFTER_S):
            continue
        spell = _spell(obs, dict(run, ts_start=a, ts_end=b), ending=False)
        if spell:
            gains.setdefault(j, (j, spell[-1], _ms(run['ts_end'])))
    if len(gains) == 1:
        return next(iter(gains.values()))
    if target is not None and not gains:
        # The old owner may persist after the tackle. Require actual foot contacts
        # on the named defender, independently of the stale ownership stream.
        hits = [
            i for i in obs.touches(target, at, at + CONTROL_WINDOW_S) if obs.people[obs.frames[i]][target][0] == team
        ]
        series = _series(obs.times, hits)
        if series and obs.times[series[0]] - at <= TOUCH_AFTER_S:
            return target, series[-1], None
    return None


def _live(obs, rows, defense, release, until, winner, onward):
    if obs.blocked(release, until, replay_only=True):
        return False
    pauses = [(a, b) for a, b in obs.stops if a <= until and b >= release]
    if not pauses:
        return True
    # The kick-in can fall inside the estimated pause, the interception cannot.
    return (
        defense['kind'] == 'interception'
        and len(pauses) == 1
        and pauses[0][0] <= release <= pauses[0][1] < defense['start_ms'] / 1000
        and any(
            r['kind'] == 'pass'
            and r['team'] == defense['team']
            and r['track_id'] == winner
            and r['success']
            and r['start_ms'] == onward
            and not obs.blocked(until, r['end_ms'] / 1000)
            for r in rows
        )
    )


def _candidate(obs, rows, defense, control, changes, action, track_ids, length, width):
    at = defense['start_ms'] / 1000
    gain = _gain(obs, defense, control / 1000)
    if not gain:
        return None
    winner, last, onward = gain
    team = 'B' if defense['team'] == 'A' else 'A'
    source = _release(obs, team, at, winner, changes)
    if not source:
        return None
    j, i = source
    release = obs.times[i]
    start = _ms(release)
    if (
        j == winner
        or j not in track_ids
        or winner not in track_ids
        or start >= defense['start_ms']
        or control - start > _ms(CONTROL_WINDOW_S)
        or not _live(obs, rows, defense, release, obs.times[last], winner, onward)
    ):
        return None
    if any(obs.contacts.get(obs.frames[n]) not in (None, j, winner) for n in obs.range(release, control / 1000)):
        return None
    if any(
        r['team'] != team
        and r['ts_end'] > release
        and r['ts_start'] < at - TOUCH_BEFORE_S
        and _spell(obs, r, ending=True)
        for r in obs.runs
    ):
        return None
    if any(
        r['team'] == team and r['kind'] in ('shot', 'save') and start - 270 <= r['start_ms'] <= control + 270
        for r in rows
    ):
        return None
    loss = action('turnover', team, start, j, 'defense_loss')
    point = min(
        (n for n in obs.range(control / 1000 - 0.05, control / 1000 + 0.05) if obs.direct[n]),
        key=lambda n: abs(obs.times[n] * 1000 - control),
        default=None,
    )
    if point is None:
        return None
    loss.update(
        start_xy=_point(obs.points[i].tolist(), length, width),
        end_ms=control,
        end_xy=_point(obs.points[point].tolist(), length, width),
        opponent_ms=control,
        opponent_track_id=winner,
        excluded=False,
    )
    return loss if loss['start_xy'] and loss['end_xy'] else None


def link_defense_losses(rows, obs, action, track_ids, defenses, changes, length, width):
    """Use only the specialist's live tackles and interceptions. Never generate another recovery."""
    live = [r for r in rows if not r['excluded']]
    existing = [r for r in live if r['kind'] == 'turnover' and r.get('evidence') not in ('no_control', 'shot_release')]
    keys = {(r['track_id'], r['start_ms']) for r in rows if r['kind'] == 'turnover'}
    proposals = []
    for defense, control in defenses:
        if (
            defense['excluded']
            or defense['kind'] not in ('tackle', 'interception')
            or defense.get('evidence') != 'defense'
            or defense['opponent_ms'] is not None
        ):
            continue
        loss = _candidate(obs, live, defense, control, changes, action, track_ids, length, width)
        if loss and (loss['track_id'], loss['start_ms']) not in keys:
            proposals.append((defense, loss))
    candidates = existing + [loss for _, loss in proposals]
    for defense, loss in proposals:
        if any(
            other is not loss
            and other['team'] == loss['team']
            and abs(other['end_ms'] - loss['end_ms']) <= _ms(CONTROL_WINDOW_S)
            for other in candidates
        ):
            continue
        defense.update(opponent_track_id=loss['track_id'], opponent_ms=loss['start_ms'])
        rows.append(loss)
