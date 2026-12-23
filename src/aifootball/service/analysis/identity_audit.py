"""Read-only checks on the saved identity assignments of one organizer version."""

from itertools import combinations

import numpy as np
from sqlalchemy import select

from aifootball.service.analysis.hybrid import bank_path, plan, rank_team, read_bank, track_key
from aifootball.service.analysis.identity_geometry import geometry, team_geometry
from aifootball.service.analysis.models import AnalysisAssignment, AnalysisRun
from aifootball.service.analysis.review_frames import review_folder
from aifootball.service.analysis.video_roster import video_roster
from aifootball.service.errors import DomainError


def simultaneous(path, tracks, owners):
    return [
        dict(**row, kind='pair', player_id=owners[i]) for (i, _), row in geometry(path, tracks, owners).separate.items()
    ]


def similar_profiles(examples, pos, scores, manual, space, team):
    apart = {frozenset((manual[i], manual[j])) for i, j in space.separate if i in manual and j in manual}
    for p, q in combinations(sorted(examples), 2):
        if frozenset((p, q)) in apart:
            continue
        a, b = ([pos[i] for i in examples[x]] for x in (p, q))
        median = float(np.median(scores[np.ix_(a, b)]))
        if median >= 0.85:
            yield dict(team=team, player_id=p, candidate_id=q, similarity=round(median, 4))


def review_assignments(run, roster, owners, coordinates, bank):
    """Report each pair once, and at most one appearance signal per track."""
    tracks = {
        t['track_id']: t
        for t in run.tracks['tracks']
        if t['team'] in ('A', 'B') and t['role'] in ('player', 'goalkeeper')
    }
    has_boxes = coordinates.is_file()
    space = team_geometry(coordinates, tracks, owners) if has_boxes else None
    profiles = []
    suggestions = []
    issues = (
        [
            dict(**row, kind='pair', player_id=owners[i])
            for (i, j), row in space.separate.items()
            if owners.get(i) and owners[i] == owners.get(j)
        ]
        if space
        else []
    )
    teams = {}
    for team in ('A', 'B'):
        side = {i: t for i, t in tracks.items() if t['team'] == team}
        assigned = {i: p for i, p in owners.items() if p and i in side}
        coverage = teams[team] = dict(assigned=len(assigned), comparable=0, references={})
        if not bank or not assigned:
            continue
        lookup, scores, checks = bank
        pos = {i: lookup[k] for i, t in side.items() if (k := track_key(t)) in lookup}
        coverage['comparable'] = len(assigned.keys() & pos.keys())
        preview = plan(run, roster, owners, team, None, bank, space=space)
        suggestions.extend(
            dict(team=team, track_id=row['track_id'], player_id=row['player_id'], evidence=row['evidence'])
            for row in preview['accepted']
            if row.get('evidence')
        )
        examples = coverage['references'] = preview['examples']
        if space:
            auto = set(preview['automatic'])
            profiles.extend(
                similar_profiles(
                    examples, pos, scores, {i: p for i, p in assigned.items() if i not in auto}, space, team
                )
            )
        blocked = {a['track_id']: a['reason'] for a in preview['blocked_examples']}
        # Hide labels from the classifier, keep exclusions. Never let a reference
        # vote on its own identity. The direct screen already leaves itself out.
        ranked = rank_team(scores, pos, {i: None for i, p in owners.items() if not p}, examples)
        for i, p in assigned.items():
            if i not in pos or not side[i]['intervals']:
                continue
            candidate = None
            if checks is not None and checks[pos[i]] == 'mixed':
                kind = 'mixed'
            elif blocked.get(i) == 'profile':
                kind = 'profile'
                # The first-pass examples can change during screening. Only
                # show a comparison if the final references support it too.
                matches = [
                    (float(np.median(scores[pos[i], [pos[j] for j in ids]])), other)
                    for other, ids in examples.items()
                    if other != p
                ]
                if matches and max(matches)[0] >= 0.85:
                    candidate = max(matches)[1]
            elif i in ranked and p in examples and i not in examples[p] and blocked.get(i) != 'sparse':
                _, other, reason = ranked[i]
                if reason or other == p:
                    continue
                kind = 'profile'
                candidate = other
            else:
                continue
            intervals = side[i]['intervals']
            issues.append(
                dict(
                    kind=kind,
                    team=team,
                    track_ids=[i],
                    player_id=p,
                    candidate_id=candidate,
                    start=min(a for a, _ in intervals),
                    end=max(b for _, b in intervals),
                )
            )
    issues.sort(key=lambda a: (a['team'], a['kind'] != 'pair', a['start'], a['track_ids']))
    return dict(
        revision=run.revision,
        coordinates=has_boxes,
        similarity=bank is not None,
        screening=bank is not None and bank[2] is not None,
        teams=teams,
        issues=issues,
        profiles=profiles,
        suggestions=suggestions,
        overlaps=space.overlaps if space else [],
    )


def audit(db, run, job, revision, root):
    def check(current):
        if current != revision:
            raise DomainError(
                'revision_conflict', 'Разметка изменилась. Обновите страницу.', status=409, current_revision=current
            )

    check(run.revision)
    if run.identity_workflow != 'admin' or not run.side_map_verified or set(run.side_map.values()) != {'home', 'away'}:
        raise DomainError('identity_audit', 'Сначала сохраните стороны команд в разметке организатора.')
    rows = db.scalars(select(AnalysisAssignment).where(AnalysisAssignment.run_id == run.id))
    owners = {r.track_id: str(r.player_id) if r.player_id else None for r in rows}
    coordinates = review_folder(root, run.storage_key) / 'tracks.parquet'
    bank = read_bank(root, run) if bank_path(root, run).is_file() else None
    report = review_assignments(run, video_roster(run, job), owners, coordinates, bank)
    check(db.scalar(select(AnalysisRun.revision).where(AnalysisRun.id == run.id)))
    return report
