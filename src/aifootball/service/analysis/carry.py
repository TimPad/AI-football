"""Одна разметка на матч: новая версия забирает решения, если фрагменты те же.

Решения хранятся по номерам фрагментов, поэтому переносятся только при совпадении номеров, команд, ролей и отрезков.
Решения об игроках, которых нет в составе нового задания, остаются в прежней версии — о них пишет предупреждение.
"""

from types import SimpleNamespace

from sqlalchemy import select

from aifootball.service.analysis.group_edits import BREAKS_KEY, JOINS_KEY, apply_group_breaks, join_tracks
from aifootball.service.analysis.models import AnalysisAssignment, AnalysisRun
from aifootball.service.analysis.paint import TEAMS_KEY
from aifootball.service.analysis.splits import split_track
from aifootball.service.analysis.video_roster import carry_video_roster, video_roster
from aifootball.service.errors import DomainError


def newest_run(db, match_id):
    return db.scalar(
        select(AnalysisRun)
        .where(AnalysisRun.match_id == match_id)
        .order_by(AnalysisRun.created_at.desc(), AnalysisRun.id.desc())
        .limit(1)
    )


def _key(track):
    return (
        track['track_id'],
        track.get('team'),
        track['role'],
        tuple((round(a, 3), round(b, 3)) for a, b in track['intervals']),
    )


def _replay_track_edits(run, previous, keys):
    cuts = previous.tracks.get('manual_splits', [])
    breaks = previous.tracks.get(BREAKS_KEY, [])
    joins = previous.tracks.get(JOINS_KEY, [])
    teams = {item['track_id']: item['team'] for item in previous.tracks.get(TEAMS_KEY, [])}
    if (not cuts and not breaks and not joins and not teams) or run.manifest['source_video'][
        'sha256'
    ] != previous.manifest['source_video']['sha256']:
        return False
    fields = ('tracks', 'report', 'events', 'understanding', 'understanding_reviews', 'checks')
    draft = SimpleNamespace(**{key: getattr(run, key) for key in fields})
    # Split parts have never belonged to an automatic group. Breaks on original tracks can be replayed first.
    if breaks:
        apply_group_breaks(draft, breaks)
    try:
        for cut in cuts:
            split_track(draft, **cut)
    except DomainError:
        return False
    # Команда и роль части могли смениться после разреза (по форме или по назначенному игроку): берутся из прежней.
    previous_parts = {t['track_id']: t for t in previous.tracks['tracks'] if t.get('split_from') is not None}
    for track in draft.tracks['tracks']:
        old = previous_parts.get(track['track_id'])
        if track.get('split_from') is not None and old is not None and old['intervals'] == track['intervals']:
            track['team'], track['role'] = old.get('team'), old['role']
    if teams:
        # Команда целого трека, сменённая раскраской; копии треков — прежняя версия run не меняется при отказе.
        draft.tracks = {
            **draft.tracks,
            'tracks': [
                {**track, 'team': teams[track['track_id']]} if track['track_id'] in teams else track
                for track in draft.tracks['tracks']
            ],
            TEAMS_KEY: list(previous.tracks[TEAMS_KEY]),
        }
    if sorted(map(_key, draft.tracks['tracks'])) != keys:
        return False
    failed = 0
    for before, after in joins:
        try:
            join_tracks(draft, before, after)
        except DomainError:
            failed += 1
    if failed:
        draft.checks = {
            **draft.checks,
            'warnings': [*(draft.checks.get('warnings') or []), f'Склейки требуют повторной проверки: {failed}'],
        }
    for key in fields:
        setattr(run, key, getattr(draft, key))
    return True


def carry_labelling(db, run, previous, job):
    if previous is None:
        return
    rows = db.scalars(select(AnalysisAssignment).where(AnalysisAssignment.run_id == previous.id)).all()
    keys = sorted(map(_key, previous.tracks['tracks']))
    if not _replay_track_edits(run, previous, keys) and keys != sorted(map(_key, run.tracks['tracks'])):
        if rows or previous.tracks.get('manual_splits'):
            note = 'Фрагменты отличаются от прежней версии — разметка не перенесена'
            run.checks = {**run.checks, 'warnings': [*(run.checks.get('warnings') or []), note]}
        return
    carry_video_roster(db, run, previous, job)
    roster = {p['player_id'] for p in video_roster(run, job)}
    kept = [a for a in rows if a.player_id is None or str(a.player_id) in roster]
    for a in kept:
        db.add(
            AnalysisAssignment(
                run_id=run.id, track_id=a.track_id, player_id=a.player_id, excluded_reason=a.excluded_reason
            )
        )
    run.side_map = dict(previous.side_map)
    run.side_map_verified = previous.side_map_verified
    run.absent_players = [p for p in previous.absent_players or [] if p in roster]
    if rows:
        note = f'Перенесено решений из прежней версии: {len(kept)}'
        if len(kept) < len(rows):
            note += f'; не перенесено (игрок не в составе): {len(rows) - len(kept)}'
        run.checks = {**run.checks, 'warnings': [*(run.checks.get('warnings') or []), note]}
