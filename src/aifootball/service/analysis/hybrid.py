"""High-confidence suggestions for an organizer review. Never reuse an automatic decision as evidence."""

import hashlib
import json
from collections import defaultdict
from uuid import UUID

import numpy as np
from sqlalchemy import select

from aifootball.service.analysis.identity_geometry import OVERLAP, team_geometry
from aifootball.service.analysis.models import AnalysisAssignment, AnalysisRun
from aifootball.service.analysis.review_frames import review_folder
from aifootball.service.analysis.video_roster import video_roster
from aifootball.service.errors import DomainError

MODEL = 'identity-v10-boost-3'
THRESHOLD = 0.68
STRONG_EXAMPLE = 0.85
SECOND_EXAMPLE = 0.45
MARGIN = 0.18
INDIRECT_MARGIN = 0.50
KEY = 'manual_hybrid'


def track_key(track):
    values = [track['track_id'], track.get('split_from'), track['role'], track['team'], track['intervals']]
    return hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()


def bank_path(root, run):
    return root / 'hybrid-identity' / run.storage_key / 'scores.npz'


def fail(message):
    raise DomainError('hybrid_identity', message)


def read_bank(root, run):
    path = bank_path(root, run)
    if not path.is_file():
        fail('Для этой версии ещё не рассчитано сходство треков. Ручная разметка доступна.')
    with np.load(path, allow_pickle=False) as pack:
        if str(pack['source']) != run.manifest['source_video']['sha256'] or str(pack['model']) != MODEL:
            fail('Видеозапись или модель изменились. Обновите расчёт сходства.')
        lookup = {str(v): i for i, v in enumerate(pack['keys'])}
        score = pack['scores']
        if (
            score.shape != (len(lookup), len(lookup))
            or not np.isfinite(score).all()
            or score.min() < 0
            or score.max() > 1
        ):
            fail('Неверные данные сходства.')
        checks = pack['seed_check'] if 'seed_check' in pack else None
        if checks is not None and (
            checks.shape != (len(lookup),) or not np.isin(checks, ['', 'sparse', 'mixed']).all()
        ):
            fail('Неверные данные проверки примеров.')
    return lookup, score, checks


def clashes(track, other):
    return any(min(b, d) - max(a, c) > OVERLAP for a, b in track['intervals'] for c, d in other['intervals'])


def reconcile_hybrid(run, rows):
    """Forget provenance immediately if an ordinary edit replaces or clears an auto assignment."""
    if KEY not in run.tracks:
        return
    owners = {r.track_id: str(r.player_id) for r in rows if r.player_id}
    history = {}
    for team, batch in run.tracks[KEY].items():
        auto = {i: p for i, p in batch['auto'].items() if owners.get(int(i)) == p}
        seeds = {p: ids for p, ids in batch['examples'].items() if all(owners.get(i) == p for i in ids)}
        held = set(batch.get('review', [])) | {int(i) for i in batch['auto'] if int(i) not in owners}
        history[team] = dict(examples=seeds, auto=auto, review=sorted(held))
    run.tracks = {**run.tracks, KEY: history}


def rank_examples(affinity, anchors):
    """Combine the best direct match with evidence through other tracks on this team.

    Rows are unlabeled similarity profiles. A seed unlike its two peers gets
    less weight on indirect paths. Only the three confirmed examples supply
    identities. No new assignment can reinforce another one in this pass.
    """
    profiles = affinity / np.linalg.norm(affinity, axis=1, keepdims=True).clip(min=1e-5)
    seeds = profiles[anchors]
    agreement = seeds @ seeds.transpose(0, 2, 1)
    # Mean cosine to the other two examples, excluding each example's own vote.
    consistency = (agreement.sum(axis=2) - agreement.diagonal(axis1=1, axis2=2)) / 2
    weights = np.exp(8 * consistency)
    weights /= weights.sum(axis=1, keepdims=True)

    direct = affinity[:, anchors]
    # Cubing suppresses the many weak edges. Project onto players before
    # multiplying, so the two-hop calculation never needs an N x N product.
    to_players = (direct * weights).sum(axis=2)
    via = affinity**3
    via /= via.sum(axis=1, keepdims=True).clip(min=1e-12)
    strongest = direct.max(axis=2)
    combined = (strongest + via @ to_players) / 2
    return combined, strongest, np.median(direct, axis=2)


def rank_team(scores, pos, owners, examples, *, rivals=None):
    if len(examples) < 2:
        return {}
    # Leave out non-players, the other team and stale or missing fragments.
    rows = {i: k for i, k in pos.items() if i not in owners or owners[i]}
    index = {i: n for n, i in enumerate(rows)}
    players = sorted(examples)
    anchors = np.array([[index[i] for i in examples[p]] for p in players])
    positions = list(rows.values())
    affinity = scores[np.ix_(positions, positions)]
    np.fill_diagonal(affinity, 0)
    combined, strongest, second = rank_examples(affinity, anchors)
    result = {}
    for i, n in index.items():
        if i in owners:
            continue
        best, runner = np.argsort(combined[n])[-2:][::-1]
        score = float(combined[n, best])
        # A match driven by intermediate tracks needs a much larger lead.
        margin = MARGIN if strongest[n, best] >= STRONG_EXAMPLE else INDIRECT_MARGIN
        if score < THRESHOLD or second[n, best] < SECOND_EXAMPLE:
            reason = 'weak'
        elif score - float(combined[n, runner]) < margin:
            reason = 'close'
            # Second pass only releases the original leader. Do not feed back
            # proposed identities or substitute a runner-up if the leader is busy.
            if rivals and i in rivals and players[best] not in rivals[i]:
                remaining = max(
                    (float(combined[n, k]) for k, p in enumerate(players) if k != best and p not in rivals[i]),
                    default=0.0,
                )
                if score - remaining >= margin:
                    reason = 'geometry'
        else:
            reason = ''
        result[i] = score, players[best], reason
    return result


def select_examples(eligible, tracks, saved):
    selected = {}
    for p, ids in sorted(eligible.items()):
        group = []
        allowed = set(ids)
        for i in [*saved.get(p, []), *ids]:
            if i in allowed and i not in group and not any(clashes(tracks[i], tracks[j]) for j in group):
                group.append(i)
            if len(group) == 3:
                selected[p] = group
                break
    return selected


def profile_conflicts(eligible, references, pos, scores):
    """Quarantine disputed examples, without changing or suggesting a new owner.

    Compare against a fixed first pass. Do not let a replacement vote against
    the next candidate, or count a seed's similarity to itself.
    """
    if len(references) < 2:
        return set()
    players = sorted(references)
    anchors = np.array([[pos[i] for i in references[p]] for p in players])
    conflicts = set()
    for col, p in enumerate(players):
        ids = eligible[p]
        rows = np.array([pos[i] for i in ids])
        direct = scores[rows[:, None, None], anchors]
        rival = np.median(direct, axis=2)
        rival[:, col] = -1
        other = rival.max(axis=1)
        own = direct[:, col, :].astype(float)
        own[rows[:, None] == anchors[col]] = np.nan
        support = np.nanmedian(own, axis=1)
        disputed = (other >= 0.85) & (support < 0.55) & (other - support >= 0.30)
        conflicts.update(ids[k] for k in np.flatnonzero(disputed))
    return conflicts


def representative_examples(eligible, tracks, pos, scores, avoid, saved):
    """Offer a separate, optional triple. Prefer support across the profile and distinct moments."""
    result = {}
    for p, ids in eligible.items():
        pool = [i for i in ids if i not in avoid][:16]
        if len(pool) < 3 or p in saved:
            continue
        indices = [pos[i] for i in pool]
        support = scores[np.ix_(indices, indices)].copy()
        np.fill_diagonal(support, 0)
        chosen = []
        covered = np.zeros(len(pool))
        for _ in range(3):

            def gain(k, pool=pool, chosen=chosen, support=support, covered=covered):
                distance = min(
                    (abs(tracks[pool[k]]['intervals'][0][0] - tracks[pool[j]]['intervals'][0][0]) for j in chosen),
                    default=0,
                )
                return float(np.maximum(support[k] - covered, 0).mean()) + 0.1 * min(distance / 120, 1), -k

            options = [
                k
                for k, i in enumerate(pool)
                if k not in chosen and all(not clashes(tracks[i], tracks[pool[j]]) for j in chosen)
            ]
            if not options:
                break
            k = max(options, key=gain)
            chosen.append(k)
            covered = np.maximum(covered, support[k])
            covered[k] = 1
        if len(chosen) == 3:
            result[p] = [pool[k] for k in chosen]
    return result


def plan(run, roster, owners, team, examples, bank, *, space=None):
    """Scores are computed without assignments. Only explicit examples can vote."""
    lookup, scores, checks = bank
    history = run.tracks.get(KEY, {}).get(team, {})
    prior = {int(i): p for i, p in history.get('auto', {}).items() if owners.get(int(i)) == p}
    tracks = {
        t['track_id']: t for t in run.tracks['tracks'] if t['team'] == team and t['role'] in ('player', 'goalkeeper')
    }
    valid = {str(p['player_id']) for p in roster if p['side'] == run.side_map[team]} - set(
        map(str, run.absent_players or [])
    )
    pos = {i: lookup[k] for i, t in tracks.items() if (k := track_key(t)) in lookup}

    def duration(i):
        return sum(b - a for a, b in tracks[i]['intervals'])

    blocked = {}
    eligible = defaultdict(list)
    occupied = defaultdict(list)
    for i, p in owners.items():
        if p in valid and i in tracks:
            occupied[p].append(i)
            if i in pos and i not in prior:
                if checks is not None and checks[pos[i]]:
                    blocked[i] = str(checks[pos[i]])
                else:
                    eligible[p].append(i)
    for ids in eligible.values():
        ids.sort(key=lambda i: (-duration(i), i))
    saved_examples = history.get('examples', {})
    initial = select_examples(eligible, tracks, saved_examples)
    for i in profile_conflicts(eligible, initial, pos, scores):
        blocked[i] = 'profile'
    eligible = {p: [i for i in ids if i not in blocked] for p, ids in eligible.items()}
    if examples is None:
        examples = select_examples(eligible, tracks, saved_examples)
    examples = {str(p): list(ids) for p, ids in examples.items()}
    for p, ids in examples.items():
        if p not in valid or len(set(ids)) != 3 or len(ids) != 3 or not set(ids) <= set(eligible.get(p, [])):
            fail('Нужны три разных вручную назначенных трека этого игрока и команды.')
        if any(clashes(tracks[a], tracks[b]) for a in ids for b in ids if a != b):
            fail('Примеры одного игрока пересекаются по времени. Замените один из них.')
    avoid = set()
    rivals = defaultdict(dict)
    if space:
        avoid.update(i for row in space.overlaps for i in row['track_ids'])
        for a, b in space.separate:
            if a not in tracks or b not in tracks:
                continue
            if owners.get(a) and owners[a] == owners.get(b):
                avoid.update((a, b))
        # A visible rival must have clean, manually assigned evidence of their own.
        if checks is not None:
            clean = {i: p for p, ids in eligible.items() for i in ids if i not in avoid}
            for a, b in sorted(space.separate):
                if (a, b) in space.contacts:
                    continue
                for i, j in ((a, b), (b, a)):
                    if (
                        j in clean
                        and clean[j] in examples
                        and i not in owners
                        and i in pos
                        and i not in avoid
                        and not checks[pos[i]]
                    ):
                        rivals[i][clean[j]] = j
    recommended = representative_examples(eligible, tracks, pos, scores, avoid, saved_examples)
    ranked = rank_team(scores, pos, owners, examples, rivals=rivals)
    candidates = []
    extra = []
    held = set(history.get('review', []))
    review = []
    for i, t in tracks.items():
        if i in owners:
            continue
        if i in held:
            review.append(dict(track_id=i, reason='manual'))
            continue
        if i not in pos:
            review.append(dict(track_id=i, reason='missing'))
            continue
        if checks is not None and checks[pos[i]] == 'mixed':
            review.append(dict(track_id=i, reason='mixed'))
            continue
        if len(examples) < 2:
            review.append(dict(track_id=i, reason='examples'))
            continue
        score, player, reason = ranked[i]
        if reason == 'geometry':
            extra.append((score, i, player))
        elif reason:
            review.append(dict(track_id=i, reason=reason))
        else:
            candidates.append((score, i, player))
    accepted = []
    # A suspected duplicate cannot yield two simultaneous proposals, even for
    # different players. Retain the higher-priority one and hold its companion.
    taken = set(owners)
    twins = defaultdict(set)
    if space:
        for pair in space.overlaps:
            a, b = pair['track_ids']
            twins[a].add(b)
            twins[b].add(a)

    def by_score(item):
        return -item[0], item[1]

    additions = {i for _, i, _ in extra}
    for score, i, p in [*sorted(candidates, key=by_score), *sorted(extra, key=by_score)]:
        if twins[i] & taken:
            review.append(dict(track_id=i, reason='overlap'))
            continue
        if any(clashes(tracks[i], tracks[j]) for j in occupied[p]):
            review.append(dict(track_id=i, reason='time'))
            continue
        occupied[p].append(i)
        row = dict(track_id=i, player_id=p, score=round(score, 5))
        taken.add(i)
        if i in additions:
            row['evidence'] = sorted(rivals[i].values())
        accepted.append(row)
    result = dict(
        team=team,
        revision=run.revision,
        examples=examples,
        available=eligible,
        recommended=recommended,
        screened=checks is not None,
        blocked_examples=[
            dict(track_id=i, player_id=owners[i], reason=blocked[i])
            for i in sorted(blocked, key=lambda i: (-duration(i), i))
        ],
        accepted=accepted,
        review=review,
        automatic=sorted(prior),
        saved=history.get('examples', {}),
    )
    result['token'] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return result


def preview(db, run, job, data, root):
    latest = db.scalar(
        select(AnalysisRun.id)
        .where(AnalysisRun.match_id == run.match_id)
        .order_by(AnalysisRun.created_at.desc(), AnalysisRun.id.desc())
        .limit(1)
    )
    if run.id != latest or run.status != 'review' or run.identity_workflow != 'admin':
        raise DomainError(
            'stale_analysis_run', 'Автораспределение доступно в последнем черновике организатора.', status=409
        )
    if run.revision != data.expected_revision:
        raise DomainError(
            'revision_conflict', 'Разметка изменилась. Обновите страницу.', status=409, current_revision=run.revision
        )
    if not run.side_map_verified or set(run.side_map.values()) != {'home', 'away'}:
        fail('Сначала подтвердите стороны команд и сохраните разметку.')
    rows = db.scalars(select(AnalysisAssignment).where(AnalysisAssignment.run_id == run.id)).all()
    owners = {r.track_id: str(r.player_id) if r.player_id else None for r in rows}
    bank = read_bank(root, run)
    path = review_folder(root, run.storage_key) / 'tracks.parquet'
    tracks = {
        t['track_id']: t
        for t in run.tracks['tracks']
        if t['team'] == data.team and t['role'] in ('player', 'goalkeeper')
    }
    space = team_geometry(path, tracks, owners) if path.is_file() else None
    return plan(run, video_roster(run, job), owners, data.team, data.examples, bank, space=space)


def apply(db, run, job, data, root):
    result = preview(db, run, job, data, root)
    if data.token != result['token']:
        fail('Предварительный расчёт изменился. Откройте его заново.')
    history = dict(run.tracks.get(KEY, {}))
    previous = history.get(data.team, {}).get('auto', {})
    if data.undo:
        if not result['automatic']:
            fail('Нет автоматических назначений для отмены.')
        for tid in result['automatic']:
            row = db.get(AnalysisAssignment, (run.id, tid))
            if row and str(row.player_id) == previous[str(tid)]:
                db.delete(row)
        history[data.team] = dict(examples={}, auto={}, review=history[data.team].get('review', []))
    else:
        if data.examples is None or len(result['examples']) < 2:
            fail('Выберите по три трека минимум для двух игроков.')
        auto = {str(i): previous[str(i)] for i in result['automatic']}
        defer = set(data.defer)
        if defer - {r['track_id'] for r in result['accepted']}:
            fail('Изменился список предложений. Повторите расчёт.')
        for row in result['accepted']:
            if row['track_id'] in defer:
                continue
            db.add(AnalysisAssignment(run_id=run.id, track_id=row['track_id'], player_id=UUID(row['player_id'])))
            auto[str(row['track_id'])] = row['player_id']
        held = set(history.get(data.team, {}).get('review', []))
        history[data.team] = dict(examples=result['examples'], auto=auto, review=sorted(held | defer))
    run.tracks = {**run.tracks, KEY: history}
    run.revision += 1
