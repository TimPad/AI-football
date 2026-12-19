"""Generate opt-in public video statistics alongside a static viewer export.

This is an offline projection. Only a published match, its public participants,
and the same approved match and video may be used. No private ledger is copied.
"""

import json
from collections import Counter
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from scripts.eval_action_ledger import replay

from aifootball.analytics.exchange import validate_result
from aifootball.service.analysis.schemas import PublicMetrics
from aifootball.service.ratings.schemas import MatchPointsView, TeamActionStats
from aifootball.service.ratings.team_stats import _pass_players, _pass_points, _ratio
from aifootball.static_site import static_file

COLUMNS = [
    ('shots_total', 'Распознанные удары', 'shots', 'shot'),
    ('shots_on_target', 'В створ', 'shots', 'on_target'),
    ('passes_total', 'Передачи', 'passes', 'pass'),
    ('passes_accurate', 'Точные передачи', 'passes', 'completed'),
    ('created', 'Передачи под удар', 'passes', 'chances'),
    ('carries', 'Ведения', 'passes', 'carry'),
    ('turnovers', 'Потери', 'defense', 'turnover'),
    ('dangerous_losses', 'Потери с ответным ударом', 'defense', 'counter_shots'),
    ('interceptions', 'Перехваты', 'defense', 'interception'),
    ('tackles', 'Отборы', 'defense', 'tackle'),
    ('pickups', 'Подборы', 'defense', 'pickup'),
    ('recoveries', 'Возвраты мяча', 'defense', 'recovery'),
    ('shot_blocks', 'Блокировки ударов', 'defense', 'shot_block'),
    ('saves', 'Сейвы', 'goalkeeping', 'save'),
]
SIDES = ('home', 'away')


def totals(events):
    result = Counter(e['kind'] for e in events)
    for e in events:
        if e['kind'] == 'shot' and e['on_target'] is True:
            result['on_target'] += 1
        if e['kind'] == 'pass':
            result['completed'] += int(e['success'])
            if e['shot_id']:
                result['chances'] += 1
        if e['kind'] == 'turnover' and e['shot_id']:
            result['counter_shots'] += 1
    return result


def view(summary, events, match_id):
    """Reuse the public map contract. Missing locations stay out of the maps."""
    counts = {side: totals([e for e in events if e['side'] == side]) for side in SIDES}
    passes = []
    shots = []
    for e in events:
        public_id = str(uuid5(NAMESPACE_URL, f'watch:{match_id}:{e["kind"]}:{e["id"]}'))
        if e['kind'] == 'pass':
            # Do not infer the interceptor from the next holder.
            passes.append(
                dict(
                    id=public_id,
                    side=e['side'],
                    player_id=e['player_id'],
                    recipient_id=e['recipient_id'],
                    success=e['success'],
                    period=str(e['period']),
                    start_ms=e['start_ms'],
                    start_xy=e['start_xy'],
                    end_xy=e['end_xy'],
                    attacking_direction=e['direction'],
                    review='auto',
                )
            )
        elif e['kind'] == 'shot' and e['start_xy']:
            x, y = e['start_xy']
            shots.append(
                dict(
                    id=public_id,
                    side=e['side'],
                    player_id=e['player_id'],
                    x=x,
                    y=y,
                    goal=False,
                    on_target=e['on_target'] is True,
                    blocked=False,
                    outcome='off_target' if e['on_target'] is False else 'unknown',
                    period=str(e['period']),
                    start_ms=e['start_ms'],
                )
            )
    rows = []
    for key, label, group, kind in COLUMNS:
        ratio = kind == 'completed'
        category = group if group in ('shots', 'passes') and kind not in ('carry', 'chances') else key
        values = {}
        for side in SIDES:
            values[side] = _ratio([p for p in passes if p['side'] == side]) if ratio else {'value': counts[side][kind]}
        rows.append(
            dict(
                key=key,
                label=label,
                group=group,
                category=category,
                source='cv_auto',
                coverage='partial',
                unit='percent' if ratio else 'count',
                **values,
            )
        )
    source = dict(summary['source'], kind='cv_auto', action_version_id=None, status='review', clock_basis='video')
    result = TeamActionStats.model_validate(
        dict(
            summary,
            source=source,
            rows=rows,
            coverage={r['category']: 'partial' for r in rows},
            shots=shots,
            passes=_pass_points(passes, lambda p: p['period'], 'cv_auto'),
            pass_players=_pass_players(passes),
            untimed=0,
        )
    )
    return result.model_dump(mode='json')


def project(root: Path, source: Path, package: Path, frozen: Path, players_on_pitch: int):
    def read(path):
        return json.loads((root / static_file(path).lstrip('/')).read_bytes())

    snapshot = json.loads(frozen.read_bytes())
    mid = snapshot['match_id']
    prefix = f'/public/matches/{mid}'
    published = read(prefix)
    analysis = read(prefix + '/analysis')
    original = read(prefix + '/match-rating')
    allowed = {p['player_id']: p for p in analysis['players']}
    if (
        published['id'] != mid
        or analysis['match_id'] != mid
        or snapshot['run_id'] != analysis['run_id']
        or snapshot['side_map'] != analysis['side_map']
        or not published.get('public_protocol_id')
        or not allowed
    ):
        raise ValueError('Missing public match, sides or protocol')
    protocol = read('/public/protocols/' + published['public_protocol_id'])

    def facts(events):
        keys = ('id', 'kind', 'own_goal', 'player_id', 'assist_id', 'side', 'card')
        return Counter(tuple(e.get(k) for k in keys) for e in events if e['kind'] in ('goal', 'card'))

    if facts(snapshot['protocol']) != facts(protocol['protocol']['events']):
        raise ValueError('Frozen goals or cards differ from published protocol')
    auto = replay(validate_result(source), validate_result(package), snapshot, players_on_pitch).model_dump(mode='json')
    scoring = MatchPointsView.model_validate(auto['rating']).model_dump(mode='json')
    names = {p['player_id']: p for p in original['items']}
    if set(names) != {p['player_id'] for p in scoring['items']} or scoring['model_version'] != 'match-points-v2':
        raise ValueError('Public and replay rating cohorts disagree')
    for p in scoring['items']:
        existing = names[p['player_id']]
        if existing['side'] != p['side']:
            raise ValueError('Different player side')
        p['display_name'] = existing['display_name']
    events = [e for e in auto['rows'] if not e['skip']]
    for e in events:
        if e['period'] not in (1, 2):
            raise ValueError('Unknown period')
        for field in ('player_id', 'recipient_id'):
            if e[field] and allowed.get(e[field], {}).get('side') != e['side']:
                raise ValueError('Unpublished or conflicting participant')
    for side in SIDES:
        counts = totals([e for e in events if e['side'] == side])
        if any(counts[key] != auto['teams'][side].get(key, 0) for *_, key in COLUMNS):
            raise ValueError('Divergent action totals')
    files = {prefix + '/match-rating?source=video': scoring}
    for period in ('all', '1', '2'):
        base = f'{prefix}/action-stats?period={period}'
        stats = read(base)
        if stats['source']['run_id'] != analysis['run_id'] or not stats['source']['run_published']:
            raise ValueError('Published video mismatch')
        subset = events if period == 'all' else [e for e in events if str(e['period']) == period]
        output = view(stats, subset, mid)
        people = []
        for pid, p in allowed.items():
            individual = totals([e for e in subset if e['player_id'] == pid])
            if not individual:
                continue
            people.append(
                dict(
                    player_id=pid,
                    side=p['side'],
                    **{
                        k: individual[k]
                        for k in (
                            'pass',
                            'completed',
                            'turnover',
                            'interception',
                            'tackle',
                            'pickup',
                            'shot',
                            'on_target',
                            'shot_block',
                            'save',
                        )
                    },
                )
            )
        output['video_players'] = people
        files[base + '&source=video'] = output
    for route, payload in files.items():
        dest = root / static_file(route).lstrip('/')
        dest.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    return mid


def retain_public_movement(current, previous):
    """Use a prior public release only for absent movement data from the same publication."""
    if {k: v for k, v in current.items() if k != 'players'} != {k: v for k, v in previous.items() if k != 'players'}:
        raise ValueError('Different published analysis')
    before = {p['player_id']: p for p in previous['players']}
    if set(before) != {p['player_id'] for p in current['players']}:
        raise ValueError('Different published participants')
    for player in current['players']:
        prior = before[player['player_id']]
        if {k: v for k, v in player.items() if k != 'metrics'} != {k: v for k, v in prior.items() if k != 'metrics'}:
            raise ValueError('Player identity changed')
        metrics = player['metrics']
        if metrics['distance_m'] is not None or prior['metrics']['distance_m'] is None:
            continue
        saved = PublicMetrics.model_validate(prior['metrics'])
        observed = metrics['observed_s']
        if observed is not None and (saved.observed_s is None or abs(observed - saved.observed_s) > 0.05):
            raise ValueError('Different observation time')
        player['metrics'] = saved.model_dump(mode='json')


def add_video_results(out: Path, manifest: Path):
    """Update a fresh local static export only after each listed fixture has passed checks."""
    pointer = out / 'static-api/current.json'
    data = json.loads(pointer.read_bytes())
    root = out / data['root'].lstrip('/')
    if root.parent != out / 'static-api' or not root.is_dir() or data.get('video_matches'):
        raise ValueError('Expected a new local static export')
    ids = []
    matches = {m['id'] for m in json.loads((root / 'matches.json').read_bytes())}
    for record in json.loads(manifest.read_bytes()):
        paths = [manifest.parent / record[k] for k in ('source', 'package', 'frozen')]
        mid = json.loads(paths[-1].read_bytes())['match_id']
        if mid not in matches or mid in ids:
            raise ValueError('Unknown or duplicate published match')
        ids.append(project(root, *paths, players_on_pitch=record['players_on_pitch']))
        if previous := record.get('previous_public_analysis'):
            target = root / static_file(f'/public/matches/{mid}/analysis').lstrip('/')
            current = json.loads(target.read_bytes())
            retain_public_movement(current, json.loads((manifest.parent / previous).read_bytes()))
            target.write_text(json.dumps(current, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    if not ids:
        raise ValueError('Empty video manifest')
    pointer.write_text(json.dumps(dict(data, video_matches=ids)), encoding='utf-8')
    return ids
