"""Публичный рейтинг матча по действиям: голы, ассисты и карточки — из опубликованного протокола, удары
и защита — из подтверждённой разметки (или опубликованной ручной версии действий), передачи — из публичной
сводки (неточная передача с указанным соперником — его перехват), вратари и время на площадке — из участия,
иначе вратарь — по амплуа в каталоге, если он один.

Оценки команды показываются, когда авторы известны у доли goal_authors_min её голов и её игроки размечены
(есть время на площадке): без авторов рейтинг описывает разметку, а не игроков. Неразмеченный соперник
не скрывает оценки размеченной команды."""

from sqlalchemy import select

from aifootball.ratings.match_points import load_policy, match_points
from aifootball.service.errors import DomainError
from aifootball.service.matches.models import Match
from aifootball.service.matches.operations import get_match_view
from aifootball.service.public_visibility import require_public_match
from aifootball.service.ratings.models import ActionVersion, ParticipationVersion, RatingMatchPublication, is_auto
from aifootball.service.ratings.points_context import PASS_INTERCEPTION_MS, contextual_rating, selected_passes
from aifootball.service.ratings.team_stats import (
    TAGGED_CATEGORIES,
    _analysis_run,
    _coverage,
    _cv_shots,
    _people,
    _tagged_records,
    _tagged_version,
    public_action_stats,
    published_action_version,
    run_action_stats,
)

ACTION_KINDS = ('shot', 'duel', 'recovery', 'shot_block', 'save')
CATEGORIES = (*TAGGED_CATEGORIES, 'passes')


def _pass_interceptions(actions, passes, clock):
    """Неточная передача, у которой при проверке указан забравший мяч соперник, — его перехват. Отметка «Перехват»
    его команды в разметке за ±2 с — тот же перехват: без игрока она получает этого игрока, с игроком остаётся.
    Возврат в момент отбора — часть отбора, с передачей не сверяется. Время передач и разметки — время записи."""
    tackles = {(a['side'], a['at']) for a in actions if a['kind'] == 'duel' and a.get('success')}
    recoveries = [
        a for a in actions if a['kind'] == 'recovery' and a['at'] is not None and (a['side'], a['at']) not in tackles
    ]
    for p in passes:
        if p.get('success') is not False or not p.get('opponent_id') or p.get('start_ms') is None:
            continue
        side = 'away' if p['side'] == 'home' else 'home'
        same = next(
            (a for a in recoveries if a['side'] == side and abs(a['at'] - p['start_ms']) <= PASS_INTERCEPTION_MS),
            None,
        )
        if same is not None:
            same['player_id'] = same['player_id'] or str(p['opponent_id'])
            if same['player_id'] == str(p['opponent_id']):
                same['intercepted_pass'] = p.get('id')
            continue
        actions.append(
            {
                'kind': 'recovery',
                'intercepted_pass': p.get('id'),
                'side': side,
                'player_id': str(p['opponent_id']),
                'on_target': None,
                'outcome': None,
                'success': None,
                'at': p['start_ms'],
                't': p['start_ms'] if clock == 'video' else None,
            }
        )


def _participation(db, match, pub, run_id):
    """Опубликованная версия участия; иначе последняя ручная; иначе автоматическая опубликованного прогона."""
    if pub and pub.participation_version_id:
        selected = db.get(ParticipationVersion, pub.participation_version_id)
        if selected is not None and (not is_auto(selected) or selected.source_analysis_run_id == run_id):
            return selected
    versions = list(
        db.scalars(
            select(ParticipationVersion)
            .where(ParticipationVersion.match_id == match.id, ParticipationVersion.status == 'confirmed')
            .order_by(ParticipationVersion.revision)
        )
    )
    manual = [v for v in versions if not is_auto(v) and v.source_analysis_run_id in (None, run_id)]
    auto = [v for v in versions if is_auto(v) and v.source_analysis_run_id == run_id]
    return (manual or auto or [None])[-1]


def _actions_version(db, match, pub, run):
    version = db.get(ActionVersion, pub.action_version_id) if pub and pub.action_version_id else None
    if version is not None and not is_auto(version):
        return version
    return _tagged_version(db, match.id, run) if run is not None else None


def _period_offsets(rules):
    periods = rules['periods_s'] + (rules['extra']['periods_s'] if rules['extra']['enabled'] else [])
    offsets, cursor = {}, 0
    for index, seconds in enumerate(periods, 1):
        offsets[index] = cursor
        cursor += seconds * 1000
    return offsets


def _goalkeepers(db, lineup, part):
    from aifootball.service.catalog.models import Player

    side_of = {p['player_id']: p['side'] for p in lineup}
    result = {'home': [], 'away': []}
    for person in (part.document.get('players') or []) if part else []:
        pid = str(person['player_id'])
        spans = [s for r in person.get('roles') or [] if r['role'] == 'goalkeeper' for s in r['intervals']]
        if pid in side_of and spans:
            result[side_of[pid]].append({'player_id': pid, 'intervals': spans})
    for side in result:
        if result[side]:
            continue
        ids = [pid for pid, s in side_of.items() if s == side]
        keepers = list(db.scalars(select(Player.id).where(Player.id.in_(ids), Player.position == 'goalkeeper')))
        if len(keepers) == 1:
            result[side] = [{'player_id': str(keepers[0]), 'intervals': None}]
    return result


def public_match_points(db, match_id, model_version='match-points-v2'):
    require_public_match(db, match_id)
    match = db.get(Match, match_id)
    from aifootball.service.protocol.models import ProtocolVersion

    protocol = db.get(ProtocolVersion, match.published_version_id) if match.published_version_id else None
    if protocol is None:
        raise DomainError('not_found', 'Протокол матча не опубликован', status=404)
    run = _analysis_run(db, match.published_analysis_run_id)
    try:
        stats = public_action_stats(db, match_id)
    except DomainError as exc:
        if exc.status != 404:
            raise
        stats = {}
    return _points_for_match(db, match, protocol.snapshot, run, stats, model_version)


def preview_match_points(db, match, run, model_version='match-points-v2'):
    stats = run_action_stats(db, match.id, run, published_action_version(db, match.id))
    snapshot = get_match_view(db, match.id)
    return _points_for_match(db, match, snapshot, run, stats, model_version)


def _points_for_match(db, match, snapshot, run, stats, model_version):
    lineup = [
        {'player_id': str(p['player_id']), 'side': p['side'], 'display_name': p.get('display_name')}
        for p in snapshot['lineup']
    ]
    pub = db.scalar(select(RatingMatchPublication).where(RatingMatchPublication.match_id == match.id))
    version = _actions_version(db, match, pub, run)
    part = _participation(db, match, pub, run.id if run else None)
    clock = part.document['clock_basis'] if part else None
    action_clock = version.document['clock_basis'] if version else None
    canonical = (version.canonical_actions or []) if version else []
    # Время на часах участия: те же часы — как есть; игровые часы участия и разметка по видео — через таймы записи.
    converted = {}
    if clock == 'game' and action_clock == 'video' and run is not None:
        converted = {r['id']: r['match_ms'] for r in _tagged_records(version, run, 'all')}

    def moment(record):
        if record.get('start_ms') is None:
            return None
        if clock is None or record.get('clock_basis', action_clock) == clock:
            return record['start_ms']
        return converted.get(record['id'])

    offsets = _period_offsets(snapshot['regulation']['rules'])
    canonical_goals = {r.get('canonical_event_id') or r['id']: r for r in canonical if r['kind'] == 'goal'}
    goals, cards = [], []
    for e in snapshot['protocol']['events']:
        if e['kind'] == 'card':
            cards.append({'player_id': e.get('player_id'), 'card': e['card']})
        if e['kind'] != 'goal' or e.get('side') not in ('home', 'away'):
            continue
        t = None
        linked = canonical_goals.get(e['id'])
        if linked is not None and clock is not None:
            t = moment(linked)
        if t is None and clock == 'game' and e.get('period') in offsets and e.get('elapsed_ms') is not None:
            t = offsets[e['period']] + e['elapsed_ms']
        goals.append(
            {
                'id': e['id'],
                'side': e['side'],
                'player_id': e.get('player_id'),
                'assist_id': e.get('assist_id'),
                'own_goal': bool(e.get('own_goal')),
                't': t,
            }
        )
    actions = [
        {
            'id': r['id'],
            'kind': r['kind'],
            'side': r.get('side'),
            'player_id': r.get('player_id'),
            'on_target': r.get('on_target'),
            'outcome': r.get('outcome'),
            'success': r.get('success'),
            'at': r.get('start_ms'),
            't': moment(r) if clock is not None else None,
        }
        for r in canonical
        if r['kind'] in ACTION_KINDS and r.get('side') in ('home', 'away')
    ]
    if run is not None and any(r['category'] == 'shots' and r['source'] == 'cv_auto' for r in stats['rows']):
        actions.extend(
            {
                **shot,
                'kind': 'shot',
                'source': 'cv',
                'at': shot['start_ms'],
                't': shot['start_ms'] if clock == 'video' else None,
            }
            for shot in _cv_shots(run, 'all', _people(db, run))
        )
    records = stats.get('passes') or []
    if model_version == 'match-points-v2':
        records, pass_clock = selected_passes(db, match.id, stats, run, version)
    _pass_interceptions(actions, records, clock)
    presence = {}
    for person in (part.document.get('players') or []) if part else []:
        if person.get('presence') is not None:
            presence[str(person['player_id'])] = person['presence']
    passes = {str(r['player_id']): r['total'] for r in stats.get('pass_players') or [] if r.get('player_id')}
    coverage = stats.get('coverage') or {}
    partial = [c for c in CATEGORIES if coverage.get(c, 'unknown') != 'complete']
    policy = load_policy()
    inputs = dict(
        lineup=lineup,
        goals=goals,
        cards=cards,
        actions=actions,
        passes=passes,
        goalkeepers=_goalkeepers(db, lineup, part),
        presence=presence,
        partial=partial,
        policy=policy,
    )
    if model_version == 'match-points-v2':
        pitch = (version.provenance or {}).get('pitch') if version else None
        if not version or _coverage(version.document, 'turnovers') != 'complete':
            partial.append('turnovers')
        result = contextual_rating(
            inputs,
            records=records,
            canonical=canonical,
            pitch=pitch or stats.get('pitch'),
            run=run if version is None or run and version.source_analysis_run_id == run.id else None,
            pass_clock=pass_clock,
            action_clock=action_clock,
        )
    else:
        result = match_points(**inputs)
        result['policy'] = {k: policy[k] for k in ('base', 'min', 'max', 'pass_cap', 'goal_authors_min', 'points')}
    if not result['ready']:
        result['items'], result['best_player_id'] = [], None  # ни одна команда не готова
    # Время на площадке из автоматической версии — это фрагменты видео: на трансляции — время в кадре.
    result['on_court_source'] = None if not presence else 'video' if is_auto(part) else 'manual'
    return result
