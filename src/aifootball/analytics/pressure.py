"""Possession in live play and candidates for review, separately for each half."""

import numpy as np
import polars as pl

from aifootball.perception.ball import MIN_RUN_S, TEAMS
from aifootball.perception.pressure import MAX_GAP, MIN_SPAN


def possession_audit(span, ball, owners, changes, events, excluded):
    ts = ball['ts'].to_numpy()
    step = float(np.median(np.diff(ts))) if len(ts) > 1 else 0
    times = owners['ts'].to_numpy()
    live = np.ones(len(times), dtype=bool)
    for a, b in excluded:
        live &= (times < a) | (times > b)
    known = owners.filter(pl.Series(live))
    seconds = {s: round(known.filter(pl.col('team') == s).height * step, 6) for s in TEAMS}
    total = sum(seconds.values())
    pct = {s: round(100 * seconds[s] / total, 2) if total else None for s in TEAMS}
    duels = [
        {k: e[k] for k in ('start_s', 'team', 'track_id', 'opponent_track_id')}
        for e in events
        if e['kind'] == 'duel' and e['success']
    ]
    return dict(
        span=list(span),
        step_s=step,
        positions=len(ts),
        possession_s=seconds,
        possession_pct=pct,
        changes=changes,
        duels=duels,
    )


def _flights(events):
    # For an unsuccessful pass the receiver is recorded only on the recovery.
    recv = {
        (e['opponent_track_id'], e['opponent_s'], e['start_s']): e['track_id']
        for e in events
        if e['kind'] == 'recovery'
    }
    return [
        (e, e['recipient_track_id'] or recv.get((e['track_id'], e['start_s'], e['end_s'])))
        for e in events
        if e['kind'] == 'pass'
    ]


def _replacement(old, receiver, new, target, c):
    """Match one and only one changed endpoint. The flight must already exist."""
    if receiver is None or target is None or max(abs(old[k] - new[k]) for k in ('start_s', 'end_s')) > MAX_GAP:
        return False
    if old['track_id'] == new['track_id'] and old['start_s'] == new['start_s']:
        supported = receiver == c['old'] and target == c['new'] and c['start_s'] == new['end_s']
        key = 'end_s'
    elif receiver == target and old['end_s'] == new['end_s']:
        # A kick after a block may also be a clearance or a shot. Require a teammate receiving it.
        supported = (
            old['track_id'] == c['old']
            and new['track_id'] == c['new']
            and c['end_s'] == new['start_s']
            and new['success']
        )
        key = 'start_s'
    else:
        return False
    hits = [t for t in c['old_contacts'] if min(old[key], new[key]) - MAX_GAP <= t <= max(old[key], new[key]) + MAX_GAP]
    return supported and (not hits or max(hits) - min(hits) < MIN_SPAN)


def _unsupported_release(event, c):
    return (
        event['success']
        and event['track_id'] == c['old']
        and c['start_s'] + MIN_SPAN <= event['start_s'] <= c['until_s']
        and not any(abs(t - event['start_s']) <= MAX_GAP for t in c['old_contacts'])
    )


def _won(events):
    return [e for e in events if e['kind'] == 'duel' and e['success']]


def _same_contest(old, current, changes):
    """Match the same pair across fragments, without filling a control gap."""
    pair = (old['track_id'], old['opponent_track_id'])
    if pair != (current['track_id'], current['opponent_track_id']):
        return False
    start, end = current['start_s'], old['start_s']
    if end < start:
        return False
    last = None
    for c in changes:
        if c['start_s'] < start or c['start_s'] > end:
            continue
        if pair != (c['new'], c['old']):
            return False
        if last is None:
            if c['start_s'] != start:
                return False
        elif c['start_s'] - last >= MIN_SPAN or any(last < t < c['start_s'] for t in c['old_contacts']):
            return False
        last = c['until_s']
    return last is not None and end <= last + MIN_RUN_S


def reconcile(base, trial, changes):
    """Select processor outputs only. A change of owner alone cannot create a pass, duel or shot."""
    result = [e for e in base if e['kind'] == 'shot']
    updated = _flights(trial)
    for old, receiver in _flights(base):
        if (old, receiver) in updated:
            result.append(old)
            continue
        choices = [new for new, target in updated if any(_replacement(old, receiver, new, target, c) for c in changes)]
        if len(choices) == 1:
            result.append(choices[0])
        elif not any(_unsupported_release(old, c) for c in changes):
            result.append(old)
    # A won duel has to survive the second extraction. A change in the timing of the
    # same contest is not a second tackle. Keep the original marker for such pairs.
    won = _won(trial)
    for old in _won(base):
        if old in won or any(_same_contest(old, e, changes) for e in won):
            result.append(old)
    # Only feed changed recoveries into the interception detector when the
    # associated pass survives. Existing unrelated recoveries stay eligible.
    failed = {(e['track_id'], e['start_s'], e['end_s']) for e in result if e['kind'] == 'pass' and not e['success']}
    for e in trial:
        if e['kind'] == 'recovery' and (e in base or (e['opponent_track_id'], e['opponent_s'], e['start_s']) in failed):
            result.append(e)
    return sorted(result, key=lambda e: e['start_s'])
