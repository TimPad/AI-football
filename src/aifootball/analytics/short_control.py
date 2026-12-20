"""Find short controls not represented by the main tactical sequences.

All boundaries are source-video seconds from direct observations. An action can
corroborate a change of side but cannot by itself turn a touch into control.
"""

from collections import defaultdict
from math import hypot
from statistics import median

import polars as pl

from aifootball.analytics.continuity import confirmed, distance, overlaps, stable_control
from aifootball.analytics.possession import BallPath


def _tracks(state, runs):
    frames = {row['frame_id'] for run in runs for row in run}
    tracks = defaultdict(dict)
    direct = state.filter(~pl.col('interpolated'), pl.col('frame_id').is_in(frames))
    for row in direct.select('frame_id', 'track_id', 'team', 'role', 'x_m', 'y_m', 'speed').iter_rows(named=True):
        tracks[row['frame_id']][row['track_id']] = row
    return tracks


def _held(run, tracks, path, side, direction):
    """Check the actual keeper, which may have a second, overlapping field track."""
    if direction not in ('left', 'right'):
        return False
    close = defaultdict(list)
    for ball in run:
        for player in tracks[ball['frame_id']].values():
            if player['role'] != 'goalkeeper' or path.side(player) != side:
                continue
            depth = player['x_m'] if direction == 'right' else path.meta['length'] - player['x_m']
            if 0 <= depth <= 6 and abs(player['y_m'] - path.meta['width'] / 2) <= 4 and distance(player, ball) <= 1.15:
                close[player['track_id']].append(ball)
    # A crossing or a parry can also pass within one metre. Require a sustained
    # cluster on one keeper and a slower ball, not merely a save in the ledger.
    for balls in close.values():
        for i, first in enumerate(balls):
            travel = 0.0
            for j in range(i + 1, len(balls)):
                last = balls[j]
                dt = last['ts'] - first['ts']
                if dt > 0.5 or last['ts'] - balls[j - 1]['ts'] > 0.17:
                    break
                travel += distance(balls[j - 1], last)
                if j - i >= 4 and dt >= 0.2 - 1e-6 and travel <= 4 * dt:
                    return True
    return False


def _carried(run, tracks, path, side, sprint):
    """Sustained, coupled displacement by one observed carrier and the ball."""
    if min(map(path.edge, run)) < 1:
        return False
    pairs = defaultdict(list)
    speeds = []
    for ball in run:
        frame = tracks[ball['frame_id']]
        speeds.extend(t['speed'] for t in frame.values() if t['role'] == 'player' and t['speed'] is not None)
        player = frame.get(ball['track_id'])
        if player and player['role'] == 'player' and path.side(player) == side:
            pairs[player['track_id']].append((ball, player))
    if not pairs or not speeds or median(speeds) < 0.9:
        return False
    obs = max(pairs.values(), key=len)
    if len(obs) < max(5, 0.5 * len(run)):
        return False
    (first, start), (last, end) = obs[0], obs[-1]
    dt = last['ts'] - first['ts']
    if any(y[0]['ts'] - x[0]['ts'] > 0.17 for x, y in zip(obs, obs[1:])):
        return False
    if dt < 0.3 - 1e-6 or distance(start, end) < 0.9 or distance(first, last) < 0.9:
        return False
    # Loose balls can move fast past a nearby player. Check their relative
    # displacement as well as proximity throughout the run.
    offset_change = hypot(
        (last['x_m'] - end['x_m']) - (first['x_m'] - start['x_m']),
        (last['y_m'] - end['y_m']) - (first['y_m'] - start['y_m']),
    )
    if offset_change > 1.5 or distance(first, last) > 8 * dt:
        return False
    gaps = [distance(ball, player) for ball, player in obs]
    if median(gaps) <= 1.05 and sum(g <= 1.2 for g in gaps) >= len(gaps) * 0.7:
        return True
    # A dribbler sprinting with the ball pushed ahead can start further away.
    return sprint and dt >= 0.6 and distance(start, end) >= 3 and median(gaps) <= 1.4 and gaps[-1] <= 0.9


def recover_short(episodes, samples, meta, number, period, side_map, actions, state):
    """Return additional save/regain candidates without modifying v3 rows."""
    path = BallPath((s for s in samples if s.get('period', number) == number), meta, side_map)
    episodes = [e for e in episodes if e.get('period', number) == number]
    actions = [e for e in actions if e.get('period', number) == number and not e.get('excluded') and not e.get('skip')]
    blocked = [(e['start'], e['end']) for e in episodes if e.get('contact_reason') != 'short_contact']
    contacts = [e for e in episodes if e.get('contact_reason') == 'short_contact']
    eligible = []
    for run in stable_control(path.rows):
        a, b = run[0]['ts'], run[-1]['ts']
        if (
            not confirmed(run, meta['fps'])
            or not path.side(run[0])
            or not period['span'][0] <= a < b <= period['span'][1]
            or b - a > 3
            or overlaps(a, b, meta['replays'])
            or any(a < y and b > x for x, y in blocked)
            or min(map(path.edge, run)) < 0
        ):
            continue
        eligible.append(run)
    if not eligible:
        return []
    tracks = _tracks(state, eligible)
    directions = {e['side']: e['direction'] for e in actions if e.get('direction')}
    result = []
    for run in eligible:
        a, b = run[0]['ts'], run[-1]['ts']
        side = path.side(run[0])
        source = next((e for e in contacts if e['side'] == side and e['start'] < b and e['end'] > a), None)
        recent = [
            e
            for e in actions
            if max(period['span'][0], a - 2.8) <= e['start_ms'] / 1000 <= b
            and not overlaps(e['start_ms'] / 1000, b, meta['replays'])
        ]
        shot = any(
            (e['kind'] == 'shot' and e['side'] != side)
            or (e['kind'] == 'save' and e['side'] == side and e['start_ms'] / 1000 >= a - 0.7)
            for e in recent
        )
        if shot and _held(run, tracks, path, side, directions.get(side)):
            method, reason = 'save', 'keeper_hold'
        else:
            own = {e['kind'] for e in recent if e['side'] == side and e['start_ms'] / 1000 >= a - 0.65}
            recovery = bool(own & {'tackle', 'interception', 'recovery', 'pickup'})
            previous = [s for s in path.window(a - 1.5, a - 1e-6) if path.side(s)]
            switched = (
                len(previous) >= 4
                and all(path.side(r) != side for r in previous[-4:])
                and not overlaps(previous[-4]['ts'], a, meta['replays'])
            )
            if not recovery and b - a < 0.5:
                continue
            if not (recovery or switched):
                continue
            if not _carried(run, tracks, path, side, recovery and 'carry' in own):
                continue
            method, reason = 'regain', 'recovery_carry' if recovery else 'opponent_to_carry'
        row = dict(start=a, end=b, side=side, method=method, reason=reason)
        if source:
            row['source'] = source['id']
        result.append(row)
    return result
