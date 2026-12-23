from collections import defaultdict

from sqlalchemy import delete, select

from aifootball.analytics.track_groups import IDENTITY_HANDOFF_S
from aifootball.service.analysis.aggregation import assigned_metrics, movement_inputs
from aifootball.service.analysis.models import AnalysisAssignment, AnalysisRun, PlayerMatchMetric
from aifootball.service.analysis.video_roster import video_roster
from aifootball.service.errors import DomainError


def set_assignments(db, run, job, data):
    if run.status != 'review':
        raise DomainError(
            'immutable_analysis', 'Создайте новую версию проверки для изменения подтверждённых назначений', status=409
        )
    newest = db.scalar(
        select(AnalysisRun.id)
        .where(AnalysisRun.match_id == run.match_id)
        .order_by(AnalysisRun.created_at.desc(), AnalysisRun.id.desc())
        .limit(1)
    )
    if newest != run.id:
        raise DomainError(
            'stale_analysis_run',
            'Есть более новая версия разметки. Откройте её.',
            fields={'newest_run_id': str(newest)},
            status=409,
        )
    if set(data.side_map) != {'A', 'B'} or set(data.side_map.values()) != {'home', 'away'}:
        raise DomainError('sides', 'Стороны A и B должны соответствовать разным командам')
    tracks = {t['track_id']: t for t in run.tracks['tracks']}
    roster = {p['player_id']: p for p in video_roster(run, job)}
    absent = {str(p) for p in run.absent_players or []}
    if getattr(data, 'absent_players', None) is not None:
        absent = {str(p) for p in data.absent_players}
        if absent - set(roster):
            raise DomainError('foreign_player', 'Игрок отсутствует в снимке состава задания')
    seen = set()
    rows = []
    for item in data.assignments:
        if item.track_id not in tracks or item.track_id in seen:
            raise DomainError('track', 'Неизвестный или повторяющийся фрагмент')
        seen.add(item.track_id)
        if item.player_id and item.excluded_reason:
            raise DomainError('assignment', 'Фрагмент должен быть назначен игроку либо исключён')
        if item.player_id:
            player = roster.get(str(item.player_id))
            track = tracks[item.track_id]
            if not player:
                raise DomainError('foreign_player', 'Игрок отсутствует в снимке состава задания')
            if str(item.player_id) in absent:
                raise DomainError('absent_player', 'Игрок отмечен как не участвовавший в матче')
            if track['role'] not in ('player', 'goalkeeper'):
                raise DomainError('role', 'Игроку нельзя назначить трек судьи или неизвестной роли')
            if track['team'] and player['side'] != data.side_map[track['team']]:
                raise DomainError('foreign_side', 'Игрок относится к другой стороне матча')
        if item.player_id or item.excluded_reason:
            rows.append(
                AnalysisAssignment(
                    run_id=run.id,
                    track_id=item.track_id,
                    player_id=item.player_id,
                    excluded_reason=item.excluded_reason,
                )
            )
    db.execute(delete(AnalysisAssignment).where(AnalysisAssignment.run_id == run.id))
    from aifootball.service.analysis.hybrid import reconcile_hybrid

    reconcile_hybrid(run, rows)
    db.add_all(rows)
    run.side_map = data.side_map
    run.absent_players = sorted(absent)


def has_identity_overlap(intervals):
    """Check the shared time, including when an interval sits inside a longer one."""
    previous_end = -1
    for start, end in sorted(intervals):
        if min(previous_end, end) > start + IDENTITY_HANDOFF_S:
            return True
        previous_end = max(previous_end, end)
    return False


def check_split_assignments(run, parts, assignments):
    tracks = {track['track_id']: track['intervals'] for track in run.tracks['tracks']}
    for part in parts:
        for item in assignments:
            if item.player_id != part.player_id or item.track_id == part.track_id:
                continue
            if has_identity_overlap([*tracks[part.track_id], *tracks[item.track_id]]):
                raise DomainError(
                    'overlapping_identity',
                    f'Выбранный игрок уже назначен треку {item.track_id} в это время. Уточните игрока или время разреза.',
                )


def create_metrics(db, run, job, attachment_root=None):
    if not run.checks['passed'] or run.checks['critical_errors']:
        raise DomainError(
            'analysis_quality', 'Критические проверки качества не пройдены. Исправьте источник и пересчитайте.'
        )
    assigned = db.scalars(
        select(AnalysisAssignment).where(AnalysisAssignment.run_id == run.id, AnalysisAssignment.player_id.is_not(None))
    ).all()
    if not assigned:
        raise DomainError('identity_required', 'Подтвердите хотя бы одного игрока состава')
    tracks = {t['track_id']: t for t in run.tracks['tracks']}
    roster = {p['player_id']: p for p in video_roster(run, job)}
    metrics, split_time, _ = movement_inputs(run, job, attachment_root, {a.track_id for a in assigned})
    by_player = defaultdict(list)
    for assignment in assigned:
        by_player[assignment.player_id].append(assignment.track_id)
    rows = []
    for player_id, ids in by_player.items():
        if has_identity_overlap(span for tid in ids for span in tracks[tid]['intervals']):
            raise DomainError(
                'overlapping_identity',
                'Треки одного игрока пересекаются больше чем на 3 с. Если это дубль, оставьте более полный трек.',
            )
        values = assigned_metrics(ids, metrics, split_time)
        person = roster[str(player_id)]
        rows.append(
            PlayerMatchMetric(
                run_id=run.id,
                player_id=player_id,
                match_id=run.match_id,
                display_name=person['display_name'],
                shirt_number=person['shirt_number'],
                side=person['side'],
                track_ids=sorted(ids),
                metrics=values,
            )
        )
    db.add_all(rows)
