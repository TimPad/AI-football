"""Offline comparison on one reviewed event ledger. The published v1 scorer stays unchanged."""

import json
from collections import Counter, defaultdict
from math import hypot

from .match_points import POLICY_PATH, _round, match_points

LENGTH, WIDTH = 40, 20  # Input coordinates must already be in pitch metres.


def load_policy_v2():
    return json.loads(POLICY_PATH.with_name('match-points-v2.json').read_text())


def _progress(event):
    x, direction = event.get('x_m'), event.get('direction')
    if x is None or direction is None:
        return None
    if not 0 <= x <= LENGTH or direction not in ('right', 'left'):
        raise ValueError('Expected pitch x in [0,40] and attack direction right/left')
    return x if direction == 'right' else LENGTH - x


def third(event):
    x = _progress(event)
    if x is None:
        return None
    if x < LENGTH / 3:
        return 'own'
    return 'attack' if x > LENGTH * 2 / 3 else 'middle'


def chance_quality(shot, policy):
    x, y = _progress(shot), shot.get('y_m')
    if x is None or y is None:
        return None
    if not 0 <= y <= WIDTH:
        raise ValueError('Expected pitch y in [0,20]')
    offset = abs(y - WIDTH / 2)
    distance = hypot(LENGTH - x, offset)
    for quality in ('close', 'medium'):
        band = policy['chance'][quality]
        if distance <= band['distance_m'] and offset <= band['offset_m']:
            return quality
    return 'other'


def _index(rows):
    by_id = {}
    for row in rows:
        key = row.get('id')
        if not key or key in by_id:
            raise ValueError('Expected distinct nonempty event ids')
        by_id[key] = row
    return by_id


def compare_match_points(*, match, attempts, losses, policy=None):
    """Return v1 and v2 on identical data. Never infer turnover from an incomplete pass.

    match is the input of match_points. Each attempt has id, player_id, t (ms), success
    and optionally shot_id (a directly created non-goal shot). A confirmed loss has id,
    player_id, t, optional pass_id and optional shot_id for a direct counter. All times
    must share a clock. Use x_m, direction on losses and defensive actions, also y_m on
    shots. The caller establishes the same possession chain, timestamps only bound it.
    """
    cfg = policy or load_policy_v2()
    base = match['policy']
    if base['model_version'] != cfg['base_model']:
        raise ValueError('Unexpected base model')
    sides = {r['player_id']: r['side'] for r in match['lineup']}
    passes = _index(attempts)
    lost = _index(losses)
    actions = _index(a for a in match['actions'] if a.get('id') is not None)
    shots = {k: a for k, a in actions.items() if a['kind'] == 'shot'}
    goals = {g['id'] for g in match['goals']}
    goal_times = {(g['side'], g['t']) for g in match['goals'] if g['t'] is not None}
    if goals.intersection(shots) or any(
        s.get('outcome') == 'goal' or (s['side'], s['t']) in goal_times for s in match['actions'] if s['kind'] == 'shot'
    ):
        raise ValueError('Goals and assists belong in the protocol, not in shot bonuses')
    if Counter(r['player_id'] for r in passes.values()) != Counter(match['passes']):
        raise ValueError('Pass counts must match the v1 input by player')
    counts = defaultdict(Counter)
    changes = defaultdict(Counter)
    missing = Counter()
    seen_links = set()

    def linked_shot(event, counter):
        sid = event['shot_id']
        shot = shots.get(sid)
        if not shot or (counter, sid) in seen_links:
            raise ValueError('Unknown shot or duplicate link')
        seen_links.add((counter, sid))
        pid, shooter = event['player_id'], shot.get('player_id')
        if (
            (sides[pid] != shot['side']) != counter
            or shooter == pid
            or (shooter is None and not counter)
            or (shooter is not None and sides.get(shooter) != shot['side'])
        ):
            raise ValueError('Wrong side or shooter')
        if shot.get('t') is None or event.get('t') is None or not 0 < shot['t'] - event['t'] <= cfg['shot_window_ms']:
            raise ValueError('Shot outside the time window')
        return shot

    for a in passes.values():
        pid = a['player_id']
        if pid not in sides or not isinstance(a['success'], bool):
            raise ValueError('Expected an identified passer and known pass outcome')
        counts[pid]['completed'] += int(a['success'])
        if a.get('shot_id') is not None:
            if not a['success']:
                raise ValueError('A chance requires a completed pass')
            quality = chance_quality(linked_shot(a, False), cfg)
            if quality is None:
                missing['chance_location'] += 1
            else:
                counts[pid]['chance_' + quality] += 1
                changes[pid]['chance'] += cfg['chance'][quality]['points']

    lost_passes = set()
    for loss in lost.values():
        pid = loss['player_id']
        if pid not in sides:
            raise ValueError('Unknown player for loss')
        key = loss.get('pass_id')
        if key is not None:
            a = passes.get(key)
            if not a or a['player_id'] != pid or a['success'] or a['t'] > loss['t'] or key in lost_passes:
                raise ValueError('A lost pass must reference one unique failed attempt')
            lost_passes.add(key)
        risk = third(loss)
        if loss.get('shot_id') is not None:
            linked_shot(loss, True)
            risk = 'shot'
        if risk is None:
            missing['loss_location'] += 1
        else:
            counts[pid]['loss_' + risk] += 1
            changes[pid]['loss'] += cfg['loss'][risk]

    for action in match['actions']:
        pid = action.get('player_id')
        if pid is None:
            continue
        if action['kind'] not in ('recovery', 'shot_block') and not (
            action['kind'] == 'duel' and action.get('success')
        ):
            continue
        if pid not in sides or sides[pid] != action['side']:
            raise ValueError('Unknown defender or wrong side')
        zone = third(action)
        if zone is None:
            missing['defence_location'] += 1
        else:
            counts[pid]['defence_' + zone] += 1
            changes[pid]['defence'] += cfg['defence_adjustment'][zone]

    baseline = match_points(**match)
    rated = {r['player_id'] for r in baseline['items']}
    missing['unrated_losses'] = sum(loss['player_id'] not in rated for loss in lost.values())
    items = []
    for row in baseline['items']:
        pid = row['player_id']
        n = match['passes'].get(pid, 0)
        accuracy = counts[pid]['completed'] / n if n else None
        parts = {p['key']: p['points'] for p in row['parts']}
        if n:
            old = parts['pass']
            changes[pid]['accuracy'] = _round(old * accuracy ** cfg['accuracy_power'], '0.01') - old
        delta = {k: _round(changes[pid][k], '0.01') for k in ('accuracy', 'loss', 'chance', 'defence')}
        before = _round(base['base'] + sum(parts.values()), '0.01')
        after = _round(before + sum(delta.values()), '0.01')
        items.append(
            {
                **{k: v for k, v in row.items() if k != 'parts'},
                'attempts': n,
                'accuracy': accuracy,
                'counts': dict(counts[pid]),
                'v1_parts': row['parts'],
                'v1_score': before,
                'v1_rating': row['rating'],
                'delta': delta,
                'score': after,
                'rating': _round(min(base['max'], max(base['min'], after)), '0.1'),
            }
        )
    return {
        'model_version': cfg['model_version'],
        'baseline': baseline,
        'missing_context': dict(+missing),
        'items': items,
    }
