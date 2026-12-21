"""Раскраска кадров: разрезы и метки частей нескольких треков одной командой.

Человек красит кадры трека (или цепочки склейки, или пары конфликта) кистями игроков, «соперника без имени» и «не
игрок». Кабинет присылает для каждого трека моменты смены цвета и метку каждой части. Трек с разрезами режется,
без разрезов остаётся целым; команда части — по игроку или стороне метки, у частей разреза без них — по форме.
Смена команды целого трека записывается в tracks.manual_teams, чтобы перенос разметки повторил её в новой версии.
"""

from aifootball.service.analysis.assignments import has_identity_overlap
from aifootball.service.analysis.group_edits import apply_group_breaks
from aifootball.service.analysis.part_teams import apply_kit_teams
from aifootball.service.analysis.schemas import AssignmentInput
from aifootball.service.analysis.splits import split_track_at
from aifootball.service.analysis.video_roster import video_roster
from aifootball.service.errors import DomainError

TEAMS_KEY = 'manual_teams'
ROLES = ('player', 'goalkeeper')


def _clock(seconds: float) -> str:
    return f'{int(seconds // 60)}:{int(seconds % 60):02d}'


def _decision(item: AssignmentInput | None) -> str:
    if item is None:
        return ''
    return str(item.player_id) if item.player_id else 'x' if item.excluded_reason else ''


def _set_team(run, track_id: int, team: str):
    kept = [item for item in run.tracks.get(TEAMS_KEY, []) if item['track_id'] != track_id]
    run.tracks = {**run.tracks, TEAMS_KEY: [*kept, {'track_id': track_id, 'team': team}]}


def paint_tracks(run, job, data, coordinates=None) -> list[AssignmentInput]:
    """Применить раскраску к run.tracks; вернуть итоговые назначения версии (черновик без раскрашенных треков плюс
    метки частей). coordinates — tracks.parquet обработчика для команды частей по форме (None — без неё)."""
    by_id = {track['track_id']: track for track in run.tracks['tracks']}
    painted = [item.track_id for item in data.tracks]
    if len(set(painted)) != len(painted):
        raise DomainError('track_paint', 'Трек указан в раскраске дважды')
    for track_id in painted:
        if by_id.get(track_id, {}).get('role') not in ROLES:
            raise DomainError('track_paint', 'Раскрашивать можно треки игроков и вратарей')
    sides = {p['player_id']: p['side'] for p in video_roster(run, job)}
    team_for_side = {side: team for team, side in data.side_map.items()}
    labelled: list[AssignmentInput] = []
    result_ids: set[int] = set()
    # Игрок раскрашенного трека до раскраски: часть с тем же игроком не создаёт нового пересечения.
    before = {a.track_id: a.player_id for a in data.assignments if a.player_id is not None}
    kept: dict[int, object] = {}
    for item in data.tracks:
        parts = split_track_at(run, item.track_id, item.cuts) if item.cuts else [by_id[item.track_id]]
        by_kit = []
        for part, label in zip(parts, item.parts, strict=True):
            result_ids.add(part['track_id'])
            if before.get(item.track_id) is not None:
                kept[part['track_id']] = before[item.track_id]
            team = None
            if label.player_id is not None:
                side = sides.get(str(label.player_id))
                if side is None:
                    raise DomainError('foreign_player', 'Игрок отсутствует в снимке состава задания')
                team = team_for_side[side]
                labelled.append(AssignmentInput(track_id=part['track_id'], player_id=label.player_id))
            elif label.side is not None:
                team = team_for_side[label.side]
            else:
                if label.excluded_reason:
                    labelled.append(AssignmentInput(track_id=part['track_id'], excluded_reason=label.excluded_reason))
                if item.cuts:
                    by_kit.append(part)
            if team is not None and part['team'] != team:
                part['team'] = team
                if not item.cuts:
                    _set_team(run, part['track_id'], team)
        if coordinates is not None and by_kit:
            apply_kit_teams(coordinates, by_kit)
    final = [a for a in data.assignments if a.track_id not in painted] + labelled
    _check_clashes(run, labelled, final, result_ids, kept)
    _break_links(run, final, result_ids)
    return final


def _check_clashes(run, labelled, final, result_ids, kept):
    """Новое назначение игрока, видимого дольше 3 с одновременно с его треком вне раскраски, — отказ: человек этого
    трека не видел. Пересечения внутри раскраски (пара конфликта) и бывшие до неё (у трека тот же игрок, kept)
    сохранению не мешают — их разбирают, открыв тот трек рядом."""
    intervals = {track['track_id']: track['intervals'] for track in run.tracks['tracks']}
    for part in labelled:
        if part.player_id is None or kept.get(part.track_id) == part.player_id:
            continue
        for other in final:
            if other.player_id != part.player_id or other.track_id in result_ids:
                continue
            if has_identity_overlap([*intervals[part.track_id], *intervals[other.track_id]]):
                start = min(
                    max(a, x)
                    for a, b in intervals[part.track_id]
                    for x, y in intervals[other.track_id]
                    if min(b, y) > max(a, x)
                )
                raise DomainError(
                    'overlapping_identity',
                    f'Игрок уже назначен треку {other.track_id} в это время (около {_clock(start)}). '
                    'Уточните раскраску или сначала разберите тот трек.',
                )


def _break_links(run, final, result_ids):
    """Разрыв склейки между соседними треками группы, если раскрашен хотя бы один и решения у них разные."""
    decisions = {item.track_id: _decision(item) for item in final}
    pairs = [
        [a, b]
        for group in run.tracks.get('groups', [])
        for a, b in zip(group['track_ids'], group['track_ids'][1:])
        if (a in result_ids or b in result_ids) and decisions.get(a, '') != decisions.get(b, '')
    ]
    if pairs:
        apply_group_breaks(run, pairs)
