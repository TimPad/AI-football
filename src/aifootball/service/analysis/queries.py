from collections import Counter

from fastapi.encoders import jsonable_encoder
from sqlalchemy import select

from aifootball.service.analysis.aggregation import player_halves, public_metrics, restored_movement
from aifootball.service.analysis.group_edits import BREAKS_KEY, JOINS_KEY
from aifootball.service.analysis.models import AnalysisAssignment, AnalysisJob, AnalysisRun, PlayerMatchMetric
from aifootball.service.analysis.video_roster import video_roster
from aifootball.service.common import get_entity
from aifootball.service.matches.models import Match


def job_view(job):
    return {
        'id': job.id,
        'match_id': job.match_id,
        'created_at': job.created_at,
        'context_hash': job.context_hash,
        'context': job.context,
    }


def run_summary(run):
    files = run.manifest.get('files', {})
    return {
        'identity_workflow': run.identity_workflow,
        'has_understanding': 'understanding.json' in files,
        'has_events': 'events.json' in files,
        'id': run.id,
        'job_id': run.job_id,
        'created_at': run.created_at,
        'status': run.status,
        'revision': run.revision,
        'source_run_id': run.source_run_id,
        'partial': run.checks['partial'],
        'passed': run.checks['passed'],
    }


def track_event_counts(events):
    return Counter(
        item['track_id']
        for item in [*events.get('events', []), *events.get('candidates', [])]
        if item['kind'] in ('pass', 'shot') and item.get('track_id') is not None
    )


def run_view(db, run, attachment_root=None):
    from aifootball.service.ratings.auto import auto_sources_view

    job = get_entity(db, AnalysisJob, run.job_id)
    match = get_entity(db, Match, run.match_id)
    assigned = db.scalars(
        select(AnalysisAssignment).where(AnalysisAssignment.run_id == run.id).order_by(AnalysisAssignment.track_id)
    ).all()
    metrics = db.scalars(
        select(PlayerMatchMetric)
        .where(PlayerMatchMetric.run_id == run.id)
        .order_by(PlayerMatchMetric.side, PlayerMatchMetric.player_id)
    ).all()
    movement = restored_movement(run, job, attachment_root, metrics)
    halves = player_halves(run, job, attachment_root, metrics)
    return jsonable_encoder(
        {
            **run_summary(run),
            'match_id': run.match_id,
            'manifest': run.manifest,
            'analysis_revision': match.analysis_revision,
            'active_run_id': match.active_analysis_run_id,
            'published_run_id': match.published_analysis_run_id,
            'report': run.report,
            'tracks': run.tracks['tracks'],
            'checks': run.checks,
            'groups': [g['track_ids'] for g in run.tracks.get('groups', [])],
            'group_breaks': run.tracks.get(BREAKS_KEY, []),
            'group_joins': run.tracks.get(JOINS_KEY, []),
            'track_event_counts': track_event_counts(run.events or {}),
            'context': {**job.context, 'rosters': video_roster(run, job)},
            'side_map': run.side_map,
            'side_map_verified': run.side_map_verified,
            'absent_players': run.absent_players or [],
            'assignments': [
                {'track_id': a.track_id, 'player_id': a.player_id, 'excluded_reason': a.excluded_reason}
                for a in assigned
            ],
            'players': [
                {**metric_view(row, movement.get(row.player_id)), 'period_metrics': halves.get(row.player_id, {})}
                for row in metrics
            ],
            'auto_sources': auto_sources_view(db, run) if run.status == 'confirmed' else None,
        }
    )


def metric_view(metric, movement=None):
    return {
        'player_id': metric.player_id,
        'display_name': metric.display_name,
        'shirt_number': metric.shirt_number,
        'side': metric.side,
        'track_ids': metric.track_ids,
        'metrics': metric.metrics if movement is None else movement,
    }


def match_analysis(db, match_id):
    match = get_entity(db, Match, match_id)
    return {
        'match_id': match_id,
        'analysis_revision': match.analysis_revision,
        'active_run_id': match.active_analysis_run_id,
        'published_run_id': match.published_analysis_run_id,
        'jobs': [
            job_view(job)
            for job in db.scalars(
                select(AnalysisJob)
                .where(AnalysisJob.match_id == match_id)
                .order_by(AnalysisJob.created_at.desc(), AnalysisJob.id)
            )
        ],
        'runs': [
            run_summary(run)
            for run in db.scalars(
                select(AnalysisRun)
                .where(AnalysisRun.match_id == match_id)
                .order_by(AnalysisRun.created_at.desc(), AnalysisRun.id)
            )
        ],
    }


def get_player_history(db, player_id):
    from aifootball.service.analysis.aggregation import aggregate_player
    from aifootball.service.catalog.models import Player

    get_entity(db, Player, player_id)
    rows = db.execute(
        select(PlayerMatchMetric, Match, AnalysisRun)
        .join(Match, Match.id == PlayerMatchMetric.match_id)
        .join(AnalysisRun, AnalysisRun.id == PlayerMatchMetric.run_id)
        .where(PlayerMatchMetric.player_id == player_id, Match.active_analysis_run_id == PlayerMatchMetric.run_id)
        .order_by(Match.scheduled_at.desc(), Match.id)
    ).all()
    matches = []
    for metric, match, run in rows:
        job = get_entity(db, AnalysisJob, run.job_id)
        matches.append(
            {
                'match_id': match.id,
                'run_id': run.id,
                'scheduled_at': match.scheduled_at,
                'teams': job.context['teams'],
                'pitch': run.report['pitch'],
                'partial': run.checks['partial'],
                **metric_view(metric),
            }
        )
    # Do not sum heatmaps from different venues across matches.
    total = aggregate_player([{**metric.metrics, 'heatmap_s': None} for metric, _, _ in rows])
    return {'player_id': player_id, 'match_count': len(matches), 'totals': total, 'matches': matches}


def get_public_analysis(db, match_id, attachment_root=None):
    from aifootball.service.errors import DomainError
    from aifootball.service.public_visibility import require_public_match

    match = require_public_match(db, match_id)
    if not match.published_analysis_run_id:
        raise DomainError('not_found', 'Аналитика ещё не опубликована', status=404)
    run = get_entity(db, AnalysisRun, match.published_analysis_run_id)
    job = get_entity(db, AnalysisJob, run.job_id)
    rows = db.scalars(
        select(PlayerMatchMetric)
        .where(PlayerMatchMetric.run_id == run.id)
        .order_by(PlayerMatchMetric.side, PlayerMatchMetric.player_id)
    ).all()
    movement = restored_movement(run, job, attachment_root, rows)
    halves = player_halves(run, job, attachment_root, rows)
    players = []
    for row in rows:
        source = movement.get(row.player_id, row.metrics)
        players.append(
            {
                'player_id': row.player_id,
                'display_name': row.display_name,
                'shirt_number': row.shirt_number,
                'side': row.side,
                'metrics': public_metrics(source),
                'period_metrics': halves.get(row.player_id, {}),
            }
        )
    periods = []
    for p in run.report['periods']:
        teams = {
            side: {
                key: values.get(key)
                for key in [
                    'distance_m',
                    'observed_s',
                    'm_per_min',
                    'hsr_m',
                    'sprints',
                    'heatmap_s',
                    'width_m',
                    'depth_m',
                    'compactness_m2',
                ]
            }
            for side, values in p.get('teams', {}).items()
            if side in ('A', 'B')
        }
        for side, values in teams.items():
            source = p['teams'][side]
            values['low_data'] = bool(source.get('low_data', False))
            values['metric_notes'] = {
                key: ('Нет наблюдений команды' if not source.get('observed_s') else 'Недостаточно данных')
                for key, value in values.items()
                if value is None
            }
        # Трети — только три целых процента (своя/средняя/чужая) или None, без служебных полей отчёта.
        thirds = {
            side: (
                list(v)
                if isinstance(v, list) and len(v) == 3 and all(isinstance(x, int) and 0 <= x <= 100 for x in v)
                else None
            )
            for side, v in (p.get('thirds') or {}).items()
            if side in ('A', 'B')
        }
        periods.append(
            {
                'key': p['key'],
                'name': p['name'],
                'duration_s': p['duration_s'],
                'spans': p['spans'],
                'teams': teams,
                'thirds': thirds,
                # Ход матча по минутам (давление команд); у старых прогонов и без направления атаки — нет.
                'flow': p.get('flow'),
            }
        )
    pitch = {key: run.report['pitch'][key] for key in ('length_m', 'width_m', 'cell_m')}
    pitch['orientation'] = run.report['pitch'].get('orientation', 'camera')
    # Голы с табло трансляции: время на записи не нужно, сторону плашки с командой сопоставляет сайт.
    board = run.report.get('scoreboard')
    scoreboard = (
        {
            'overlay': board['overlay'],
            'final': board['final'],
            'goals': [{k: g[k] for k in ('side', 'period', 'elapsed_s')} for g in board['goals']],
        }
        if board
        else None
    )
    return {
        'match_id': match_id,
        'run_id': run.id,
        'pitch': pitch,
        'teams': job.context['teams'],
        'side_map': run.side_map,
        'primary_period_key': run.manifest['primary_period_key'],
        'video_s': run.manifest['source_video']['duration_s'],
        'processed_s': run.report['match']['processed_s'],
        'partial': run.checks['partial'],
        'periods': periods,
        'players': players,
        'scoreboard': scoreboard,
    }


# Отрезки одного игрока с паузой меньше этой (с) — одно появление в кадре.
ON_SCREEN_GAP_S = 0.5


# Запас на кадр у границы отрезка трека: момент удара берётся по рамке, отрезок кончается на ней же.
SHOT_TRACK_SLACK_S = 0.05


def _assigned_players(db, run):
    """Трек → UUID размеченного игрока (строкой)."""
    return {
        a.track_id: str(a.player_id)
        for a in db.scalars(
            select(AnalysisAssignment).where(
                AnalysisAssignment.run_id == run.id, AnalysisAssignment.player_id.is_not(None)
            )
        )
    }


def shot_player(track_id, at_s, tracks, assigned, sides, side):
    """Размеченный игрок трека бьющего в момент удара или None.

    Удар-кандидат обработчика хранит трек того, у кого мяч в момент удара (track_id пакета). При разметке трек могли
    разрезать: части помнят исходный трек в split_from, и берётся часть, в отрезках которой момент удара. Игрок
    другой команды (перескок трека на соперника) — не бьющий: None.
    """
    if track_id is None:
        return None
    for track in tracks:
        if track['track_id'] != track_id and track.get('split_from') != track_id:
            continue
        if any(a - SHOT_TRACK_SLACK_S <= at_s <= b + SHOT_TRACK_SLACK_S for a, b in track['intervals']):
            player = assigned.get(track['track_id'])
            return player if player is not None and sides.get(player) == side else None
    return None


def _on_screen(run, assigned):
    """Когда размеченный игрок в кадре: объединённые отрезки его фрагментов (секунды записи). Подсказка разметке
    ударов и защиты — кто мог сделать отметку; на трансляции в кадре обычно 2–4 игрока команды из 12."""
    spans = {}
    for track in (run.tracks or {}).get('tracks', []):
        player = assigned.get(track['track_id'])
        if player is not None:
            spans.setdefault(player, []).extend(track['intervals'])
    out = []
    for player, intervals in spans.items():
        merged = []
        for a, b in sorted(intervals):
            if merged and a - merged[-1][1] < ON_SCREEN_GAP_S:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out.append({'player_id': player, 'intervals': [[round(a, 2), round(b, 2)] for a, b in merged]})
    return sorted(out, key=lambda p: p['player_id'])


def run_moments(db, run):
    """Закладки разметки по видео: таймы основного периода, голы с табло трансляции (плашка слева/справа),
    повторы трансляции и удары-кандидаты обработчика (подсказки: находится треть ударов, верны две трети) с
    размеченным игроком трека бьющего и точкой удара, и кто из размеченных игроков когда в кадре."""
    periods = {p['key']: p for p in run.report['periods']}
    primary = periods.get(run.manifest['primary_period_key']) or run.report['periods'][0]
    board = run.report.get('scoreboard') or {}
    events = run.events or {}
    assigned = _assigned_players(db, run)
    job = get_entity(db, AnalysisJob, run.job_id)
    sides = {p['player_id']: p['side'] for p in video_roster(run, job)}
    tracks = (run.tracks or {}).get('tracks', [])
    pitch = run.report.get('pitch') or {}

    def point(xy):
        if not xy or not pitch.get('length_m') or not pitch.get('width_m'):
            return None
        return [round(min(max(v, 0.0), hi), 1) for v, hi in zip(xy, (pitch['length_m'], pitch['width_m']), strict=True)]

    return {
        'run_id': run.id,
        'video_s': run.manifest['source_video']['duration_s'],
        'halves': primary['spans'],
        'side_map': run.side_map,
        'board_final': board.get('final'),
        'board_goals': [{'t_s': g['t_s'], 'plate': g['side']} for g in board.get('goals', [])],
        'replays': (run.checks.get('camera_registration') or {}).get('replays', []),
        'shots': [
            {
                't_s': c['start_s'],
                'side': run.side_map[c['team']],
                'on_target': c['on_target'],
                'player_id': shot_player(
                    c.get('track_id'), c['start_s'], tracks, assigned, sides, run.side_map[c['team']]
                ),
                'xy': point(c.get('start_xy')),
            }
            for c in events.get('candidates', [])
            if c['team'] in run.side_map
        ],
        'interceptions': [
            {'t_s': e['start_s'], 'side': run.side_map[e['team']]}
            for e in events.get('interceptions', [])
            if e['team'] in run.side_map
        ],
        'on_screen': _on_screen(run, assigned),
    }
