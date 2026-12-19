"""Translate authorised match records to v2 inputs without writing back to the protocol."""

from collections import Counter, defaultdict
from itertools import groupby

from aifootball.ratings.match_points_v2 import load_policy_v2, match_points_v2
from aifootball.service.ratings.team_stats import _cv_attack, _cv_periods, _reviewed_passes, _reviewed_version

PASS_INTERCEPTION_MS = 2000


def selected_passes(db, match_id, stats, run, version):
    """The map omits unlocated passes. Use the same source as the player totals."""
    source = next((r['source'] for r in stats.get('rows', []) if r['category'] == 'passes'), None)
    if source == 'manual':
        return [r for r in version.canonical_actions if r['kind'] == 'pass'], version.document['clock_basis']
    if source == 'cv_reviewed':
        return _reviewed_passes(_reviewed_version(db, match_id, run), run, 'all'), 'video'
    return stats.get('passes') or [], 'video'


def _video_directions(run):
    if run is None:
        return []
    attack = _cv_attack(run)
    periods = _cv_periods(run)
    spans = []
    for period in periods[1:] or periods:
        key = 'h' + period['key'] if period['key'] != 'all' else run.manifest['primary_period_key']
        sides = {run.side_map.get(team): d for team, d in attack.get(key, {}).items()}
        spans.extend((a * 1000, b * 1000, sides) for a, b in period['spans'])
    return spans


def _position(record, pitch, directions, *, end=False):
    point = record.get('end_xy' if end else 'start_xy')
    if not point or not pitch:
        return {}
    x, y = point
    length, width = pitch['length_m'], pitch['width_m']
    if not 0 <= x <= length or not 0 <= y <= width:
        return {}
    direction = record.get('attacking_direction')
    if direction not in ('left', 'right'):
        t = record.get('start_ms')
        if t is None or record.get('clock_basis') != 'video':
            return {}
        choices = {sides.get(record['side']) for a, b, sides in directions if a <= t <= b}
        if len(choices) != 1 or None in choices:
            return {}
        direction = choices.pop()
    return dict(x_m=x, y_m=y, length_m=length, width_m=width, direction=direction)


def _link_shots(timeline, attempts, losses, window):
    """A clock match alone cannot establish a key pass. Respect explicit links or possession."""
    missing = 0
    timed = [a for a in timeline if a.get('start_ms') is not None and a.get('clock_basis')]
    timed.sort(key=lambda r: (r['clock_basis'], r['start_ms']))
    previous = None
    for (clock, t), group in groupby(timed, key=lambda r: (r['clock_basis'], r['start_ms'])):
        records = list(group)
        source = previous
        # Simultaneous events or an intervening action break a potential sequence.
        previous = records[0] if len(records) == 1 else None
        if not source or source['clock_basis'] != clock:
            continue
        shots = [r for r in records if r['kind'] == 'shot']
        if not shots or shots[0].get('from_penalty'):
            continue
        shot = shots[0]
        if source.get('period') and shot.get('period') and str(source['period']) != str(shot['period']):
            continue
        explicit = source.get('shot_id')
        if source['side'] != shot['side']:
            loss = losses.get(source['id'])
            if loss and len(shots) == 1 and explicit == shot['id'] and 0 < t - loss['t'] <= window:
                loss['shot_id'] = shot['id']
            continue
        chance = attempts.get(source['id'])
        if not chance or not chance['success'] or t - source['start_ms'] > window:
            continue
        shooter = shot.get('player_id')
        if not shooter or shooter == chance['player_id'] or source.get('recipient_id') not in (None, shooter):
            continue
        possession = source.get('possession_id')
        linked = explicit == shot['id'] if explicit else possession and possession == shot.get('possession_id')
        if len(shots) == 1 and linked and (source.get('end_ms') or 0) <= t:
            chance['shot_id'] = shot['id']
        else:
            missing += 1
    return missing


def _located_actions(match, sides, canonical, records, pitch, directions, pass_clock):
    by_id = {r['id']: r for r in canonical}
    passes_by_id = {r['id']: r for r in records}
    goals = {(g['side'], g['t']) for g in match['goals'] if g['t'] is not None}
    inputs = []
    for action in match['actions']:
        pid = action.get('player_id')
        if pid is not None and sides.get(pid) != action['side']:
            action = {**action, 'player_id': None}
        if action['kind'] == 'shot' and (action['side'], action['t']) in goals:
            continue
        r = by_id.get(action.get('id'))
        loc = _position(r, pitch, directions) if r else {}
        intercepted = passes_by_id.get(action.get('intercepted_pass'))
        if intercepted and not loc:
            loc = _position({'clock_basis': pass_clock, **intercepted}, pitch, directions, end=True)
            if loc:
                loc['direction'] = 'left' if loc['direction'] == 'right' else 'right'
        inputs.append({**action, **loc})
    return inputs


def contextual_rating(match, *, records, canonical, pitch, run, pass_clock, action_clock):
    cfg = load_policy_v2()
    sides = {r['player_id']: r['side'] for r in match['lineup']}
    directions = _video_directions(run)
    inputs = _located_actions(match, sides, canonical, records, pitch, directions, pass_clock)
    included_shots = {a.get('id') for a in inputs if a['kind'] == 'shot'}
    match = {**match, 'actions': inputs}
    missing = Counter()
    timeline = []
    attempts = {}
    losses = {}
    marked = defaultdict(list)
    for record in canonical:
        if record['kind'] == 'pass':
            continue
        r = {'clock_basis': action_clock, **record}
        pid = r.get('player_id')
        if pid not in sides or sides[pid] != r.get('side'):
            r = {**r, 'player_id': None}
        if r['kind'] == 'shot' and r['id'] not in included_shots:
            r = {**r, 'kind': 'excluded'}
        timeline.append(r)
        if r['kind'] != 'turnover':
            continue
        if not r.get('player_id'):
            missing['loss_author'] += 1
            continue
        loss = {'id': r['id'], 'player_id': pid, 't': r.get('start_ms'), **_position(r, pitch, directions)}
        losses[r['id']] = loss
        marked[pid, r['clock_basis']].append(loss)
    for record in records:
        r = {'kind': 'pass', 'clock_basis': pass_clock, **record}
        timeline.append(r)
        pid = r.get('player_id')
        if pid not in sides or sides[pid] != r['side']:
            missing['pass_author'] += 1
            continue
        if r.get('success') is None:
            missing['pass_outcome'] += 1
            continue
        key = r['id']
        attempts[key] = {'id': key, 't': r.get('start_ms'), 'player_id': pid, 'success': r['success']}
        opponent = r.get('opponent_id')
        if r['success'] or not opponent or sides.get(opponent) not in ('home', 'away') or sides[opponent] == r['side']:
            continue
        t = r.get('end_ms') if r.get('end_ms') is not None else r.get('start_ms')
        if t is None:
            missing['loss_time'] += 1
            continue
        loc = _position(r, pitch, directions, end=True)
        existing = next(
            (
                x
                for x in marked[pid, r['clock_basis']]
                if x['t'] is not None and abs(x['t'] - t) <= PASS_INTERCEPTION_MS
            ),
            None,
        )
        if existing:
            # One explicit turnover can absorb at most one intercepted pass.
            marked[pid, r['clock_basis']].remove(existing)
            if 'x_m' not in existing:
                existing.update(loc)
            continue
        losses[key] = {'id': 'lost:' + str(key), 'player_id': pid, 't': t, 'pass_id': key, **loc}
    match['passes'] = dict(Counter(a['player_id'] for a in attempts.values()))
    missing['chance_link'] = _link_shots(timeline, attempts, losses, cfg['shot_window_ms'])
    result = match_points_v2(match=match, attempts=attempts.values(), losses=losses.values(), policy=cfg)
    result['missing']['context'].update(+missing)
    if result['missing']['context']:
        result['complete'] = False
    return result
