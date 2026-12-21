"""Дополнительные участники видеоразметки. Протокол и исходный снимок задания остаются прежними."""

from sqlalchemy import select

from aifootball.service.analysis.jobs import prior_command, remember
from aifootball.service.analysis.models import AnalysisJob, AnalysisRun
from aifootball.service.catalog.models import EntryPlayer, Player
from aifootball.service.common import get_entity
from aifootball.service.errors import DomainError
from aifootball.service.matches.models import Match

ROSTER_KEY = 'manual_roster'


def video_roster(run, job):
    return [*(job.context.get('rosters') or []), *run.tracks.get(ROSTER_KEY, [])]


def _members(db, match, player_ids):
    sides = {match.home_entry_id: 'home', match.away_entry_id: 'away'}
    rows = db.execute(
        select(EntryPlayer, Player)
        .join(Player, EntryPlayer.player_id == Player.id)
        .where(
            EntryPlayer.entry_id.in_(sides),
            EntryPlayer.player_id.in_(player_ids),
            EntryPlayer.active,
            Player.archived.is_(False),
        )
        .order_by(EntryPlayer.id)
    )
    return [
        dict(side=sides[ep.entry_id], player_id=str(person.id), display_name=person.name, shirt_number=ep.shirt_number)
        for ep, person in rows
    ]


def carry_video_roster(db, run, previous, job):
    """Переносим дополнения только для того же видео и той же заявки, пока игроки в ней активны."""
    from uuid import UUID

    extra = previous.tracks.get(ROSTER_KEY, [])
    if not extra or previous.manifest['source_video']['sha256'] != run.manifest['source_video']['sha256']:
        return
    match = get_entity(db, Match, run.match_id)
    active = {(p['player_id'], p['side']) for p in _members(db, match, [UUID(p['player_id']) for p in extra])}
    included = {p['player_id'] for p in job.context['rosters']}
    kept = [p for p in extra if p['player_id'] not in included and (p['player_id'], p['side']) in active]
    if kept:
        run.tracks = {**run.tracks, ROSTER_KEY: kept}


def extend_video_roster(db, match_id, run_id, actor, request_id, expected_revision, entry_player_ids):
    """Явно дополнить список выбора в последнем черновике без назначения фрагментов за оператора."""
    if not actor.active or not actor.can_manage_analytics:
        raise DomainError('forbidden', 'Нет права на разметку', status=403)
    payload = dict(run_id=str(run_id), expected_revision=expected_revision, entries=sorted(map(str, entry_player_ids)))
    prior, hashed = prior_command(db, match_id, actor.id, request_id, 'extend_video_roster', payload)
    if prior:
        return prior.response
    match = get_entity(db, Match, match_id, lock=True)
    run = get_entity(db, AnalysisRun, run_id, lock=True)
    latest = db.scalar(
        select(AnalysisRun.id)
        .where(AnalysisRun.match_id == match_id)
        .order_by(AnalysisRun.created_at.desc(), AnalysisRun.id.desc())
        .limit(1)
    )
    if run.id != latest or run.status != 'review' or run.identity_workflow != 'admin':
        raise DomainError('immutable_analysis', 'Дополнить можно только актуальный черновик организатора', status=409)
    if run.revision != expected_revision:
        raise DomainError('revision_conflict', 'Изменилась разметка', status=409, current_revision=run.revision)
    job = get_entity(db, AnalysisJob, run.job_id)
    sides = {match.home_entry_id: 'home', match.away_entry_id: 'away'}
    existing = {p['player_id']: p['side'] for p in video_roster(run, job)}
    additions = []
    for eid in sorted(set(entry_player_ids)):
        ep = get_entity(db, EntryPlayer, eid, lock=True)
        person = get_entity(db, Player, ep.player_id, lock=True)
        side = sides.get(ep.entry_id)
        pid = str(person.id)
        if not side or not ep.active or person.archived or existing.get(pid, side) != side:
            raise DomainError('foreign_player', 'Игрок не входит в действующую заявку этой стороны')
        if pid not in existing:
            additions.append(dict(player_id=pid, side=side, display_name=person.name, shirt_number=ep.shirt_number))
            existing[pid] = side
    if additions:
        run.tracks = {**run.tracks, ROSTER_KEY: [*run.tracks.get(ROSTER_KEY, []), *additions]}
        run.revision += 1
    return remember(
        db, match_id, actor.id, request_id, hashed, dict(run_id=str(run.id), revision=run.revision, added=additions)
    )
