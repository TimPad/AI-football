from copy import deepcopy
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from aifootball.service.analysis.assignments import check_split_assignments, create_metrics, set_assignments
from aifootball.service.analysis.context import build_context, same_context
from aifootball.service.analysis.group_edits import break_track_group, join_tracks
from aifootball.service.analysis.jobs import prior_command, remember
from aifootball.service.analysis.models import AnalysisAssignment, AnalysisJob, AnalysisRun
from aifootball.service.analysis.paint import paint_tracks
from aifootball.service.analysis.part_teams import apply_kit_teams
from aifootball.service.analysis.queries import run_view
from aifootball.service.analysis.review_frames import review_folder
from aifootball.service.analysis.schemas import AssignmentInput
from aifootball.service.analysis.splits import split_track_at
from aifootball.service.analysis.video_roster import video_roster
from aifootball.service.common import get_entity
from aifootball.service.errors import DomainError
from aifootball.service.matches.models import Match
from aifootball.service.ratings.actions import carry_tagging
from aifootball.service.ratings.auto import confirm_auto_sources, publish_auto_sources


def mutate(db, match_id, run_id, actor_id, data, kind, *, attachment_root=None):
    payload = {'run_id': str(run_id), **data.model_dump(mode='json', exclude={'request_id'})}
    if kind == 'track-split':
        # Keep retries from clients that saved before these fields were added.
        if data.part_player_ids is None:
            payload.pop('part_player_ids')
        if not data.use_player_teams:
            payload.pop('use_player_teams')
        if data.cuts is None:
            payload.pop('cuts')
        if data.at_s is None:
            payload.pop('at_s')
    prior, hashed = prior_command(db, match_id, actor_id, data.request_id, kind, payload)
    if prior:
        return prior.response
    match = get_entity(db, Match, match_id, lock=True)
    run = get_entity(db, AnalysisRun, run_id, lock=True)
    if run.match_id != match_id:
        raise DomainError('not_found', 'Отчёт не найден', status=404)
    if run.revision != data.expected_revision:
        raise DomainError(
            'revision_conflict',
            'Проверка аналитики изменена. Обновите версию и сверьте назначения.',
            status=409,
            current_revision=run.revision,
        )
    if kind in ('confirm', 'activate', 'publish') and match.analysis_revision != data.expected_analysis_revision:
        raise DomainError(
            'analysis_version_conflict',
            'Активная или опубликованная версия изменена. Обновите список версий.',
            status=409,
            current_revision=match.analysis_revision,
        )
    job = get_entity(db, AnalysisJob, run.job_id)
    note = None
    if kind == 'hybrid':
        from aifootball.service.analysis.hybrid import apply

        apply(db, run, job, data, attachment_root)
    elif kind == 'assignments':
        set_assignments(db, run, job, data)
        run.side_map_verified = True
        run.revision += 1
    elif kind in ('track-split', 'track-group', 'track-join', 'track-paint'):
        if run.status != 'review':
            raise DomainError('immutable_analysis', 'Создайте новую версию для исправления треков', status=409)
        part_assignments = []
        if kind == 'track-paint':
            coordinates = (
                review_folder(attachment_root, run.storage_key) / 'tracks.parquet'
                if attachment_root is not None
                else None
            )
            final = paint_tracks(run, job, data, coordinates)
            # Команды частей и целых треков поменяны на месте (см. track-split ниже).
            flag_modified(run, 'tracks')
            data = data.model_copy(update={'assignments': final})
        elif kind == 'track-split':
            parts = split_track_at(run, data.track_id, data.cut_times)
            players = data.part_player_ids or [None] * len(parts)
            if attachment_root is not None:
                # Часть без игрока получает команду по своей форме; с игроком — команду игрока ниже.
                coordinates = review_folder(attachment_root, run.storage_key) / 'tracks.parquet'
                apply_kit_teams(coordinates, [part for part, player in zip(parts, players, strict=True) if not player])
            part_assignments = [
                AssignmentInput(track_id=part['track_id'], player_id=player)
                for part, player in zip(parts, players, strict=True)
                if player is not None
            ]
            if data.use_player_teams and data.part_player_ids is not None:
                roster_sides = {p['player_id']: p['side'] for p in video_roster(run, job)}
                team_for_side = {side: team for team, side in data.side_map.items()}
                for part, player in zip(parts, data.part_player_ids, strict=True):
                    side = roster_sides.get(str(player))
                    if side in team_for_side:
                        part['team'] = team_for_side[side]
            # Разрез уже записал треки при автосбросе (чтение отложенного understanding): команды частей поменяны
            # на месте, без пометки JSON ушёл бы в базу со старыми командами, а ответ показал бы новые.
            flag_modified(run, 'tracks')
            remaining = [a for a in data.assignments if a.track_id != data.track_id]
            data = data.model_copy(update={'assignments': [*remaining, *part_assignments]})
        elif kind == 'track-group':
            break_track_group(run, data.break_after_track_ids)
        else:
            ids = set(join_tracks(run, data.before_track_id, data.after_track_id))
            current = [item for item in data.assignments if item.track_id in ids]
            players = {item.player_id for item in current if item.player_id is not None}
            if any(item.excluded_reason for item in current) or len(players) > 1:
                raise DomainError('track_join', 'Сначала уточните назначения в склеиваемых фрагментах')
            pair = {data.before_track_id, data.after_track_id}
            player = next((item.player_id for item in current if item.track_id in pair and item.player_id), None)
            if player:
                missing = pair - {item.track_id for item in current if item.player_id == player}
                part_assignments = [AssignmentInput(track_id=tid, player_id=player) for tid in sorted(missing)]
                existing = [item for item in data.assignments if item.track_id not in missing]
                data = data.model_copy(update={'assignments': [*existing, *part_assignments]})
        set_assignments(db, run, job, data)
        if part_assignments:
            check_split_assignments(run, part_assignments, data.assignments)
        run.side_map_verified = True
        run.revision += 1
    elif kind == 'confirm':
        if run.status != 'review':
            raise DomainError('already_confirmed', 'Эта версия уже подтверждена', status=409)
        if not same_context(job.context, build_context(db, match_id)):
            raise DomainError('analysis_context', 'Состав или камера изменились после импорта. Создайте новое задание.')
        from aifootball.service.analysis.team_review.confirmations import require_confirmed_sides

        require_confirmed_sides(db, run, job)
        create_metrics(db, run, job, attachment_root)
        run.status = 'confirmed'
        run.confirmed_by = actor_id
        run.revision += 1
        match.active_analysis_run_id = run.id
        match.analysis_revision += 1
        # Участие и передачи для оценок — из этого же сопоставления, без ручной разметки.
        note = confirm_auto_sources(db, match, run, job, actor_id)
        # Разметка ударов и защиты прежней версии того же видео — после автоматических версий, чтобы быть последней.
        carry_tagging(db, run, actor_id)
    elif kind in ('activate', 'publish'):
        if run.status != 'confirmed':
            raise DomainError('analysis_unconfirmed', 'Сначала подтвердите аналитику')
        if kind == 'activate':
            match.active_analysis_run_id = run.id
        else:
            match.published_analysis_run_id = run.id
            note = publish_auto_sources(db, match, run, job, actor_id)
        # Версия, подтверждённая до переноса разметки, получает её при выборе.
        carry_tagging(db, run, actor_id)
        match.analysis_revision += 1
        run.revision += 1
    elif kind == 'reviews':
        if run.status != 'confirmed':
            raise DomainError('analysis_unconfirmed', 'Новая проверка создаётся из подтверждённой версии')
        source = run
        run = AnalysisRun(
            id=uuid5(NAMESPACE_URL, f'aifootball:review:{match_id}:{data.request_id}'),
            job_id=source.job_id,
            match_id=match_id,
            created_by=actor_id,
            source_run_id=source.id,
            content_hash=source.content_hash,
            storage_key=source.storage_key,
            manifest=source.manifest,
            report=source.report,
            tracks=source.tracks,
            checks=source.checks,
            side_map=source.side_map,
            side_map_verified=source.side_map_verified,
            absent_players=list(source.absent_players or []),
            understanding=deepcopy(source.understanding),
            identity_workflow=source.identity_workflow,
            events=deepcopy(source.events),
            understanding_reviews=deepcopy(source.understanding_reviews),
        )
        db.add(run)
        db.flush()
        from aifootball.service.analysis.team_review.queries import obsolete_prior_tasks

        obsolete_prior_tasks(db, run)
        for assignment in db.scalars(select(AnalysisAssignment).where(AnalysisAssignment.run_id == source.id)):
            db.add(
                AnalysisAssignment(
                    run_id=run.id,
                    track_id=assignment.track_id,
                    player_id=assignment.player_id,
                    excluded_reason=assignment.excluded_reason,
                )
            )
    db.flush()
    view = run_view(db, run, attachment_root)
    if note and view.get('auto_sources') is not None:
        view['auto_sources']['note'] = note
    elif note:
        view['auto_sources'] = {'note': note}
    return remember(db, match_id, actor_id, data.request_id, hashed, view)
