"""Generate opt-in public video statistics alongside a static viewer export.

This is an offline projection. Only a published match, its public participants,
and explicitly requested anonymous IDs for the same video may be used. No private ledger is copied.
"""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

from scripts.eval_action_ledger import replay, verified_tracks
from scripts.watch_opponents import add_opponent_positions, extend_rating, replay_opponents
from scripts.watch_portraits import export_portraits, portrait_paths

from aifootball.analytics.exchange import validate_result
from aifootball.analytics.ledger_pass_review import read_review
from aifootball.service.analysis.aggregation import player_halves
from aifootball.service.analysis.schemas import PeriodMetrics, PublicMetrics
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
                    review='checked' if e.get('identity') == 'reviewed_pass' else 'auto',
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
                    goal=e.get('goal', False),
                    on_target=e['on_target'] is True,
                    blocked=False,
                    outcome='goal' if e.get('goal') else 'off_target' if e['on_target'] is False else 'unknown',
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
            # The replay has its own video_players. Never inherit manually tagged author counts.
            player_actions=[],
            untimed=0,
        )
    )
    return result.model_dump(mode='json')


def _rating(auto, original, allowed, protocol, preview_sides):
    """Only an explicit export decision may add a previously unrated side."""
    if preview_sides:
        if not isinstance(preview_sides, list) or not set(preview_sides) <= set(SIDES):
            raise ValueError('Unknown video preview side')
        preview = auto.get('video_rating_preview')
        if (
            not preview
            or not preview['ready']
            or set(preview['ready_sides']) != set(preview_sides)
            or original['items']
        ):
            raise ValueError('Video preview unavailable, incomplete or conflicts with existing ratings')
        roster = {p['player_id']: p for p in protocol['lineup']}
        names = {
            pid: p
            for pid, p in allowed.items()
            if p['side'] in preview_sides
            and roster.get(pid, {}).get('side') == p['side']
            and p.get('display_name') == roster[pid].get('display_name')
        }
        scoring = MatchPointsView.model_validate(preview).model_dump(mode='json')
        ids = {p['player_id'] for p in scoring['items']}
        if (
            len(ids) != len(scoring['items'])
            or not ids <= names.keys()
            or {p['side'] for p in scoring['items']} != set(preview_sides)
            or scoring.get('best_player_id') not in ids | {None}
        ):
            raise ValueError('Unpublished or conflicting preview participant')
        scoring.update(video_preview=True, complete=False)
    else:
        scoring = MatchPointsView.model_validate(auto['rating']).model_dump(mode='json')
        names = {p['player_id']: p for p in original['items']}
        if set(names) != {p['player_id'] for p in scoring['items']}:
            raise ValueError('Public and replay rating cohorts disagree')
    if scoring['model_version'] != 'match-points-v2':
        raise ValueError('Unexpected rating version')
    for p in scoring['items']:
        existing = names[p['player_id']]
        if existing['side'] != p['side']:
            raise ValueError('Different player side')
        p['display_name'] = existing['display_name']
    return scoring


def _reviewed_finishes(events, hints, scoring, score, *, allow_unattributed=False):
    """Use only the selected public players. Never export private hints or invent map coordinates."""
    players = {p['player_id']: p['side'] for p in scoring['items']}
    rows = list(events)
    for side in scoring['ready_sides']:
        goals = [h for h in hints if h['side'] == side]
        if len(goals) != score[side]:
            raise ValueError('Incomplete preview goal coverage')
        for h in goals:
            pid, aid = h['player_id'], h['assist_player_id']
            if (
                h['period'] not in (1, 2)
                or (players.get(pid) != side and not (allow_unattributed and pid is None))
                or (aid is not None and (players.get(aid) != side or aid == pid))
            ):
                raise ValueError('Unpublished or conflicting finish participant')
            # A cross first marked as a shot does not earn an extra attempt.
            rows = [
                r
                for r in rows
                if not (
                    r['kind'] == 'shot'
                    and r['side'] == side
                    and r['start_ms'] == h['assist_ms']
                    and r['track_id'] == h['assist_track_id']
                )
            ]
            hits = [
                i
                for i, r in enumerate(rows)
                if r['kind'] == 'shot'
                and r['side'] == side
                and r['period'] == h['period']
                and r['start_ms'] == h['at_ms']
            ]
            shot = dict(player_id=pid, on_target=True, goal=True, assist_id=aid)
            if hits:
                r = rows[hits[0]]
                if len(hits) != 1 or r.get('goal') or r['player_id'] not in (None, pid):
                    raise ValueError('Ambiguous shot for video goal')
                rows[hits[0]] = r | shot
            else:
                rows.append(
                    dict(
                        kind='shot',
                        side=side,
                        start_ms=h['at_ms'],
                        period=h['period'],
                        start_xy=None,
                        id=f'goal-{h["at_ms"]}',
                        **shot,
                    )
                )
    return sorted(rows, key=lambda r: r['start_ms'])


def _opponent_events(current, active, side, score):
    # Keep goal locations only when present in the original shot ledger.
    rows = [e.copy() for e in current['rows'] if e['side'] == side and (not e['skip'] or e['skip'] == 'video_goal')]
    hints = [h for h in current['finishes'] if h['side'] == side]
    if hints:
        rows = _reviewed_finishes(
            rows, hints, dict(items=list(active.values()), ready_sides=[side]), score, allow_unattributed=True
        )
    for e in rows:
        if e['period'] not in (1, 2) or (e['player_id'] is not None and e['player_id'] not in active):
            raise ValueError('Unexpected opponent action or period')
        if e.get('recipient_id') not in active:
            e['recipient_id'] = None
    counts = totals(rows)
    if any(counts[key] != current['teams'][side].get(key, 0) for *_, key in COLUMNS):
        raise ValueError('Divergent opponent action totals')
    return rows, bool(hints)


def _roster_decisions(decisions, named):
    """Apply the same team changes and cancellations on both replays.

    A match-local player is absent from the original roster. Keep their contact
    anonymous here, then validate the full decision against the joint roster.
    """
    base = []
    for d in decisions:
        if d['action'] == 'correct':
            d = d.copy()
            for field in ('previous_player_id', 'player_id', 'recipient_id', 'opponent_id'):
                if field in d and d[field] not in named:
                    d[field] = None
        elif d['action'] == 'assign' and d['player_id'] not in named:
            continue
        base.append(d)
    return base


def _check_pass_projection(events, decisions):
    exported = {e['id']: e for e in events}
    if len(exported) != len(events):
        raise ValueError('Duplicate action in combined replay')
    for d in decisions:
        e = exported.get(d['id'])
        if d['action'] == 'reject':
            if e is not None:
                raise ValueError('Rejected pass in public replay')
            continue
        fields = ['player_id']
        if d['action'] == 'correct':
            fields += ['side', 'recipient_id', 'success']
        if any(ref in exported for ref in d.get('remove', ())):
            raise ValueError('Cancelled action in public replay')
        if not e or e['kind'] != 'pass' or any(e[k] != d.get(k) for k in fields):
            raise ValueError('Divergent pass review projection')


def project(
    root: Path,
    source: Path,
    package: Path,
    frozen: Path,
    players_on_pitch: int,
    *,
    video_preview_sides=None,
    opponents=None,
    opponent_artifacts=None,
    portraits=None,
    pass_review=None,
    pass_artifacts=None,
    pass_job=None,
):
    def read(path):
        return json.loads((root / static_file(path).lstrip('/')).read_bytes())

    frozen_bytes = frozen.read_bytes()
    snapshot = json.loads(frozen_bytes)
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
    result = validate_result(package)
    opponent_bytes = opponents[1].read_bytes() if opponents else None
    decisions = (
        read_review(
            pass_review, result, frozen_bytes, opponent_bytes, players_on_pitch, artifacts=pass_artifacts, job=pass_job
        )
        if pass_review
        else []
    )
    # Match-local IDs are validated and scored in the joint replay below.
    named = {p['player_id'] for p in snapshot['lineup']}
    base = _roster_decisions(decisions, named) if opponents else decisions
    auto = replay(validate_result(source), result, snapshot, players_on_pitch, pass_decisions=base).model_dump(
        mode='json'
    )
    scoring = _rating(auto, original, allowed, protocol, video_preview_sides)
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
    if video_preview_sides:
        events = _reviewed_finishes(events, auto['finish_review'], scoring, published['score'])
    finish_sides = set(video_preview_sides or ())
    bindings = []
    if opponents is not None:
        side, _ = opponents
        private = json.loads(opponent_bytes)
        current, active = replay_opponents(
            result,
            snapshot,
            frozen_bytes,
            players_on_pitch,
            side,
            private,
            artifacts=opponent_artifacts,
            analysis=analysis,
            pass_decisions=decisions,
        )
        if active.keys() & (allowed.keys() | {p['player_id'] for p in protocol['lineup']}):
            raise ValueError('Video alias collides with published player')
        scoring = extend_rating(scoring, current, active, side)
        extra, has_goals = _opponent_events(current, active, side, published['score'])
        events = sorted([e for e in events if e['side'] != side] + extra, key=lambda e: e['start_ms'])
        if has_goals:
            finish_sides.add(side)
        allowed.update(active)
        bindings = private['evidence']['bindings']
    if decisions:
        _check_pass_projection(events, decisions)
    images = {}
    if portraits is not None:
        spans = next(p['spans'] for p in analysis['periods'] if p['key'] == analysis['primary_period_key'])
        images = export_portraits(portraits, result, snapshot, scoring, bindings, spans)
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
            finishes = {}
            if p['side'] in finish_sides:
                # A missing assist can be either an unassisted finish or missing evidence.
                finishes = dict(
                    goals=sum(1 for e in subset if e.get('goal') and e['player_id'] == pid),
                    assists=sum(1 for e in subset if e.get('assist_id') == pid) or None,
                )
            if not individual and not finishes.get('assists'):
                continue
            people.append(
                dict(
                    player_id=pid,
                    side=p['side'],
                    **finishes,
                    **(dict(carry=individual['carry'], recovery=individual['recovery']) if opponents else {}),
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
        if opponents is not None and opponent_artifacts is not None:
            add_opponent_positions(output, analysis, scoring['video_aliases'])
        output['video_players'] = people
        files[base + '&source=video'] = output
    if images:
        folder = root / 'portraits'
        folder.mkdir(exist_ok=True)
        for digest, jpeg in images.items():
            with (folder / f'{digest}.jpg').open('xb') as f:
                f.write(jpeg)
    for route, payload in files.items():
        dest = root / static_file(route).lstrip('/')
        dest.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    return mid


def _periods(analysis):
    return {p['key'][1:] for p in analysis.get('periods', []) if p['key'].startswith('h') and p['key'][1:].isdigit()}


def restore_public_halves(analysis, source, snapshot, *, attachment_root=None, cv_files=None):
    """Enrich an in-memory copy of a public analysis from an older static release.

    Only original tracking observations may be reused. Checking the published
    full-match grid also rejects swapped identities within the same side.
    """
    public = {p['player_id']: p for p in analysis['players']}
    spans = lambda report: {p['key']: p['spans'] for p in report['periods']}
    if (
        not public
        or len(public) != len(analysis['players'])
        or any(analysis[k] != snapshot[k] for k in ('match_id', 'run_id', 'side_map'))
        or analysis['pitch'] != source.report['pitch']
        or analysis['primary_period_key'] != source.manifest['primary_period_key']
        or spans(analysis) != spans(source.report)
        or source.manifest['source_video'] != snapshot['video']
    ):
        raise ValueError('Different published analysis or periods')
    verified_tracks(source, snapshot)
    lineup = {p['player_id']: p['side'] for p in snapshot['lineup']}
    tracks = {str(t['track_id']): t for t in snapshot['tracks']}
    grouped = {pid: [] for pid in public}
    for tid, pid in snapshot['assigned'].items():
        side = analysis['side_map'].get(tracks.get(tid, {}).get('team'))
        if pid not in public or side != public[pid]['side'] or side != lineup.get(pid):
            raise ValueError('Unpublished or conflicting participant')
        grouped[pid].append(int(tid))
    run = SimpleNamespace(
        report=source.report,
        tracks={'tracks': snapshot['tracks']},
        storage_key=f'{source.manifest["run_id"]}-{source.content_hash[:16]}.zip',
    )
    rows = [SimpleNamespace(player_id=pid, track_ids=ids) for pid, ids in grouped.items()]
    measured = player_halves(run, SimpleNamespace(cv_files=cv_files or {}), attachment_root, rows)
    pending = {}
    for pid, periods in measured.items():
        player = public[pid]
        if player.get('period_metrics'):
            continue
        grid = player['metrics'].get('heatmap_s')
        if not grid:
            continue
        maps = [p['heatmap_s'] for p in periods.values() if p['heatmap_s']]
        if not maps:
            continue
        # Compare every cell before adding anything. Maps store seconds rounded to 0.01.
        if any(list(map(len, m)) != list(map(len, grid)) for m in maps):
            raise ValueError('Different published heatmap dimensions')
        for i, col in enumerate(grid):
            for j, seconds in enumerate(col):
                if abs(sum(m[i][j] for m in maps) - seconds) > 0.011:
                    raise ValueError('Half maps disagree with published player')
        pending[pid] = {k: PeriodMetrics.model_validate(v).model_dump(mode='json') for k, v in periods.items()}
    for pid, periods in pending.items():
        public[pid]['period_metrics'] = periods


def retain_public_movement(current, previous):
    """Use a prior public release only for absent movement data from the same publication."""
    if {k: v for k, v in current.items() if k != 'players'} != {k: v for k, v in previous.items() if k != 'players'}:
        raise ValueError('Different published analysis')
    before = {p['player_id']: p for p in previous['players']}
    if (
        len(before) != len(previous['players'])
        or len(before) != len(current['players'])
        or set(before) != {p['player_id'] for p in current['players']}
    ):
        raise ValueError('Different published participants')
    identity = lambda p: {k: v for k, v in p.items() if k not in ('metrics', 'period_metrics')}
    periods = _periods(current)
    for player in current['players']:
        prior = before[player['player_id']]
        if identity(player) != identity(prior):
            raise ValueError('Player identity changed')
        for key, values in prior.get('period_metrics', {}).items():
            if key in periods and key not in player.get('period_metrics', {}):
                player.setdefault('period_metrics', {})[key] = PeriodMetrics.model_validate(values).model_dump(
                    mode='json'
                )
        metrics = player['metrics']
        if metrics['distance_m'] is not None or prior['metrics']['distance_m'] is None:
            continue
        saved = PublicMetrics.model_validate(prior['metrics'])
        observed = metrics['observed_s']
        if observed is not None and (saved.observed_s is None or abs(observed - saved.observed_s) > 0.05):
            raise ValueError('Different observation time')
        player['metrics'] = saved.model_dump(mode='json')


def _restore_from_manifest(analysis, snapshot, source_path, base, options):
    """Reconstruct periods from the original observations, never from the action replay window."""
    if not isinstance(options, dict) or set(options) - {'archive', 'attachment_root', 'venue_yaml'}:
        raise ValueError('Invalid restore_halves options')
    source = validate_result(source_path)
    if archive := options.get('archive'):
        # A reviewed copy may have the original state.parquet, or per-fragment
        # measurements absent in an older package. Its tracking must be identical.
        saved = validate_result(base / archive)
        signature = lambda package: {
            t['track_id']: (t['team'], t['role'], t['intervals']) for t in package.tracks['tracks']
        }
        if (
            saved.manifest['match_id'] != source.manifest['match_id']
            or saved.manifest['source_video'] != source.manifest['source_video']
            or signature(saved) != signature(source)
            or (saved.manifest['run_id'] != snapshot['run_id'] and saved.report != source.report)
        ):
            raise ValueError('Incompatible movement archive')
        source = saved
    root = options.get('attachment_root')
    venue = options.get('venue_yaml')
    restore_public_halves(
        analysis,
        source,
        snapshot,
        attachment_root=base / root if root else None,
        cv_files={'venue.yaml': (base / venue).read_text(encoding='utf-8')} if venue else None,
    )


def add_video_results(out: Path, manifest: Path):
    """Update a fresh local static export only after each listed fixture has passed checks."""
    pointer = out / 'static-api/current.json'
    data = json.loads(pointer.read_bytes())
    root = out / data['root'].lstrip('/')
    if root.parent != out / 'static-api' or not root.is_dir() or data.get('video_matches'):
        raise ValueError('Expected a new local static export')
    if (root / 'portraits').exists() or (root / 'portraits').is_symlink():
        raise ValueError('Expected a fresh export without previous portraits')
    ids = []
    analyses = {}
    matches = {m['id'] for m in json.loads((root / 'matches.json').read_bytes())}
    for record in json.loads(manifest.read_bytes()):
        paths = [manifest.parent / record[k] for k in ('source', 'package', 'frozen')]
        snapshot = json.loads(paths[-1].read_bytes())
        mid = snapshot['match_id']
        if mid not in matches or mid in ids:
            raise ValueError('Unknown or duplicate published match')
        previous = record.get('previous_public_analysis')
        if previous or 'restore_halves' in record:
            target = root / static_file(f'/public/matches/{mid}/analysis').lstrip('/')
            current = json.loads(target.read_bytes())
            if previous:
                retain_public_movement(current, json.loads((manifest.parent / previous).read_bytes()))
            if 'restore_halves' in record:
                _restore_from_manifest(current, snapshot, paths[0], manifest.parent, record['restore_halves'])
            analyses[target] = json.dumps(current, ensure_ascii=False, allow_nan=False)
        opponents = opponent_artifacts = None
        if 'video_opponents' in record:
            option = record['video_opponents']
            if (
                not isinstance(option, dict)
                or set(option) - {'artifacts'} != {'file', 'side'}
                or option['side'] not in SIDES
            ):
                raise ValueError('Invalid video_opponents option')
            report = (manifest.parent / option['file']).resolve()
            if report.is_relative_to(out.resolve()):
                raise ValueError('Keep the private opponent report outside the public export')
            opponents = option['side'], report
            if 'artifacts' in option:
                opponent_artifacts = (manifest.parent / option['artifacts']).resolve()
                if opponent_artifacts.is_relative_to(out.resolve()):
                    raise ValueError('Keep opponent observations outside the public export')
        pass_review = pass_artifacts = pass_job = None
        if 'video_pass_review' in record:
            option = record['video_pass_review']
            if (
                not isinstance(option, dict)
                or set(option) - {'artifacts', 'job'} != {'file'}
                or not all(isinstance(v, str) and v for v in option.values())
            ):
                raise ValueError('Invalid video_pass_review option')
            pass_review = (manifest.parent / option['file']).resolve()
            if 'artifacts' in option:
                pass_artifacts = (manifest.parent / option['artifacts']).resolve()
            if 'job' in option:
                pass_job = (manifest.parent / option['job']).resolve()
            if any(path and path.is_relative_to(out.resolve()) for path in (pass_review, pass_artifacts, pass_job)):
                raise ValueError('Keep the private pass review outside the public export')
        portraits = None
        if 'video_portraits' in record:
            portraits = portrait_paths(record['video_portraits'], manifest.parent, out)
        ids.append(
            project(
                root,
                *paths,
                players_on_pitch=record['players_on_pitch'],
                video_preview_sides=record.get('video_preview_sides'),
                opponents=opponents,
                opponent_artifacts=opponent_artifacts,
                portraits=portraits,
                pass_review=pass_review,
                pass_artifacts=pass_artifacts,
                pass_job=pass_job,
            )
        )
    if not ids:
        raise ValueError('Empty video manifest')
    for target, body in analyses.items():
        target.write_text(body, encoding='utf-8')
    pointer.write_text(json.dumps(dict(data, video_matches=ids)), encoding='utf-8')
    return ids
