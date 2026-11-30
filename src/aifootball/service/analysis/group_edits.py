"""Record decisions about links between intact tracks."""

from aifootball.analytics.exchange import ExchangeError, validate_groups
from aifootball.service.errors import DomainError

BREAKS_KEY = 'manual_group_breaks'
JOINS_KEY = 'manual_group_joins'


def _group_parts(group, breaks):
    ids = group['track_ids']
    boundaries = [i for i in range(1, len(ids)) if (ids[i - 1], ids[i]) in breaks]
    if not boundaries:
        return [group]
    parts = []
    for start, end in zip([0, *boundaries], [*boundaries, len(ids)], strict=True):
        if end - start < 2:
            continue
        part = ids[start:end]
        links = [link for link in group.get('links', []) if link['from'] in part and link['to'] in part]
        parts.append({'track_ids': part, 'links': links})
    return parts


def apply_group_breaks(run, pairs):
    breaks = {tuple(pair) for pair in pairs}
    run.tracks = {
        **run.tracks,
        'groups': [part for group in run.tracks.get('groups', []) for part in _group_parts(group, breaks)],
        BREAKS_KEY: [*run.tracks.get(BREAKS_KEY, []), *[p for p in pairs if p not in run.tracks.get(BREAKS_KEY, [])]],
        JOINS_KEY: [pair for pair in run.tracks.get(JOINS_KEY, []) if tuple(pair) not in breaks],
    }


def break_track_group(run, break_after_track_ids):
    after = set(break_after_track_ids)
    group = next((g['track_ids'] for g in run.tracks.get('groups', []) if after <= set(g['track_ids'][:-1])), None)
    if group is None:
        raise DomainError('track_group', 'Выберите связи из одной текущей группы треков')
    apply_group_breaks(run, [[a, b] for a, b in zip(group, group[1:]) if a in after])


def join_tracks(run, before, after):
    if before == after:
        raise DomainError('track_join', 'Выберите два разных трека')
    tracks = {item['track_id']: item for item in run.tracks['tracks']}
    if before not in tracks or after not in tracks:
        raise DomainError('track_join', 'Один из треков уже недоступен')
    groups = run.tracks.get('groups', [])
    left = next((group for group in groups if before in group['track_ids']), {'track_ids': [before], 'links': []})
    right = next((group for group in groups if after in group['track_ids']), {'track_ids': [after], 'links': []})
    if left is right:
        ids = left['track_ids']
        if ids[ids.index(before) + 1 : ids.index(before) + 2] != [after]:
            raise DomainError('track_join', 'Выберите соседние фрагменты склейки')
    else:
        if left['track_ids'][-1] != before or right['track_ids'][0] != after:
            raise DomainError('track_join', 'Выберите конец первого трека и начало следующего')
        ids = [*left['track_ids'], *right['track_ids']]
        combined = {
            'track_ids': ids,
            'links': [*left.get('links', []), {'from': before, 'to': after, 'cost': 0}, *right.get('links', [])],
        }
        try:
            validate_groups([combined], tracks)
        except ExchangeError as exc:
            raise DomainError('track_join', str(exc)) from exc
        groups = [group for group in groups if group is not left and group is not right] + [combined]
    pair = [before, after]
    joins = run.tracks.get(JOINS_KEY, [])
    run.tracks = {
        **run.tracks,
        'groups': groups,
        JOINS_KEY: joins if pair in joins else [*joins, pair],
        BREAKS_KEY: [item for item in run.tracks.get(BREAKS_KEY, []) if item != pair],
    }
    return ids
