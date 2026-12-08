"""Split a mixed tracker ID in a review while preserving the original imported package."""

from copy import deepcopy
from decimal import Decimal

from aifootball.service.analysis.group_edits import JOINS_KEY
from aifootball.service.errors import DomainError

SPLIT_WARNING = 'Для разрезанных треков доступны время наблюдения и события. Метрики движения требуют пересчёта видео.'


def _split_events(events, old, before, after, at_s):
    if events is None:
        return None
    result = deepcopy(events)
    for event in result.get('events', []):
        if event['track_id'] == old:
            event['track_id'] = before if event['start_s'] < at_s else after
        if event.get('recipient_track_id') == old:
            event['recipient_track_id'] = before if event['end_s'] < at_s else after
    for candidate in result.get('candidates', []):
        if candidate.get('track_id') == old:
            candidate['track_id'] = before if candidate['start_s'] < at_s else after
    for candidate in result.get('interceptions', []):
        if candidate['track_id'] == old:
            candidate['track_id'] = before if candidate['start_s'] < at_s else after
        if candidate['opponent_track_id'] == old:
            candidate['opponent_track_id'] = before if candidate['opponent_s'] < at_s else after
    return result


def _split_understanding(run, old, parts, at_s):
    if run.understanding is None:
        return
    cut = Decimal(str(at_s)) * 1000
    before, after = parts

    def remap(ids, start, end):
        if start >= cut:
            replacement = after
        elif end <= cut:
            replacement = before
        else:
            replacement = None
        # Keep an actor only when the chosen part satisfies the same time window as episode review.
        if replacement and any(max(a, start / 1000 - 2) < min(b, end / 1000 + 2) for a, b in replacement['intervals']):
            return [replacement['track_id'] if tid == old else tid for tid in ids]
        return [tid for tid in ids if tid != old]

    doc = deepcopy(run.understanding)
    for item in doc['observations']:
        if item['track_id'] == old:
            item['track_id'] = (before if item['video_ms'] < cut else after)['track_id']
    doc['identity_suggestions'] = [item for item in doc['identity_suggestions'] if item['track_id'] != old]
    for item in doc['summary']:
        item['metric_refs'] = [ref for ref in item['metric_refs'] if ref.get('track_id') != old]
    doc['summary'] = [item for item in doc['summary'] if item['event_ids'] or item['metric_refs']]
    reviews = deepcopy(run.understanding_reviews or {})
    for item in doc['events']:
        correction = (reviews.get(item['id']) or {}).get('correction')
        if correction:
            effective = {**item, **correction}
            correction['track_ids'] = remap(effective['track_ids'], effective['start_ms'], effective['end_ms'])
        item['track_ids'] = remap(item['track_ids'], item['start_ms'], item['end_ms'])
    run.understanding = doc
    run.understanding_reviews = reviews


def split_track(run, track_id, at_s):
    tracks = run.tracks['tracks']
    track = next((item for item in tracks if item['track_id'] == track_id), None)
    if track is None or track['role'] not in ('player', 'goalkeeper'):
        raise DomainError('track_split', 'Выберите трек игрока или вратаря')
    before = [[start, min(end, at_s)] for start, end in track['intervals'] if start < at_s and start < end]
    after = [[max(start, at_s), end] for start, end in track['intervals'] if end > at_s and start < end]
    if not before or not after:
        raise DomainError('track_split', 'Момент разреза должен оставлять часть трека до и после')
    first_id = max(item['track_id'] for item in tracks) + 1
    second_id = first_id + 1
    if second_id > 2**31 - 1:
        raise DomainError('track_split', 'В этой версии нельзя выделить новый номер трека')
    common = {
        **track,
        'split_from': track.get('split_from', track_id),
        'thumb': None,
        'review_frames': None,
        'review_join_s': None,
        'appearance': None,
        'embedding': None,
        'cluster': None,
        'cluster_fit': None,
        'has_metrics': False,
    }
    parts = [
        {**common, 'track_id': first_id, 'intervals': before},
        {**common, 'track_id': second_id, 'intervals': after},
    ]
    retained_groups = [group for group in run.tracks.get('groups', []) if track_id not in group['track_ids']]
    retained_links = {(a, b) for group in retained_groups for a, b in zip(group['track_ids'], group['track_ids'][1:])}
    run.tracks = {
        **run.tracks,
        'tracks': [item for item in tracks if item['track_id'] != track_id] + parts,
        'groups': retained_groups,
        JOINS_KEY: [pair for pair in run.tracks.get(JOINS_KEY, []) if tuple(pair) in retained_links],
        'manual_splits': [*run.tracks.get('manual_splits', []), {'track_id': track_id, 'at_s': at_s}],
    }
    # Old packages contain movement totals for the whole track. They cannot be assigned to either part.
    run.report = {
        **run.report,
        **(
            {'thumbs': {key: value for key, value in run.report['thumbs'].items() if key != str(track_id)}}
            if isinstance(run.report.get('thumbs'), dict)
            else {}
        ),
        'periods': [
            {
                **period,
                **{
                    key: [
                        item for item in period[key] if not isinstance(item, dict) or item.get('track_id') != track_id
                    ]
                    for key in ('players', 'fragments', 'moments')
                    if isinstance(period.get(key), list)
                },
            }
            for period in run.report['periods']
        ],
    }
    run.events = _split_events(run.events, track_id, first_id, second_id, at_s)
    _split_understanding(run, track_id, parts, at_s)
    warnings = run.checks.get('warnings', [])
    if SPLIT_WARNING not in warnings:
        run.checks = {**run.checks, 'warnings': [*warnings, SPLIT_WARNING]}
    return parts


def split_track_at(run, track_id, cuts):
    """Разрез трека сразу в нескольких моментах (по возрастанию): части по порядку времени.

    Каждый следующий разрез режет последнюю часть, так что история manual_splits повторяется при переносе разметки
    в новую версию так же, как одиночные разрезы. Ошибка любого разреза отменяет всю команду.
    """
    parts, current = [], track_id
    for at_s in cuts:
        before, after = split_track(run, current, at_s)
        parts.append(before)
        current = after['track_id']
    return [*parts, after]
