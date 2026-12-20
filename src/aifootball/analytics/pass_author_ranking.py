"""Private second pass over unresolved events. A ranking never authorizes a ledger edit."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from uuid import UUID

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .exchange import load_json
from .pass_author_flight import fit, measure, observe
from .pass_author_kit import Kit
from .pass_author_lineup import bridge, conflict, lineups

N_FEATURES = 36


@dataclass(frozen=True)
class Ranking:
    """Numeric training set held out by stable match UUID, plus exclusions from the first pass."""

    x: np.ndarray
    y: np.ndarray
    resolved: frozenset[str]
    skip_core: bool
    collect: bool = False

    @classmethod
    def load(cls, path: Path, match_id: str, *, reviewed, replay_check):
        source = load_json(path.read_bytes(), 'pass ranking')
        collect = source.get('collect', False)
        if (
            type(collect) is not bool
            or set(source) - {'schema', 'rows', 'collect'}
            or source.get('schema') != 'pass-ranking-v2'
            or not isinstance(source.get('rows'), list)
        ):
            raise ValueError('Invalid pass-ranking-v2 training set')
        holdout = UUID(match_id)
        x, y = [], []
        for row in source['rows']:
            if (
                not isinstance(row, dict)
                or set(row) != {'features', 'correct', 'match_id'}
                or not isinstance(row['match_id'], str)
                or type(row['correct']) is not int
                or row['correct'] not in (0, 1)
                or not isinstance(row['features'], list)
                or len(row['features']) != N_FEATURES
                or any(type(v) not in (float, int) or not isfinite(v) for v in row['features'])
            ):
                raise ValueError('Invalid pass-ranking-v2 training row')
            if UUID(row['match_id']) != holdout:
                x.append(row['features'])
                y.append(row['correct'])
        if set(y) != {0, 1} and not (collect and not source['rows']):
            raise ValueError('Pass ranking needs both classes from other matches')
        resolved = set()
        for item in reviewed or ():
            resolved.add(item['id'])
            resolved.update(item.get('remove', ()))
            for key in ('merge_duplicate', 'incoming_pass', 'false_continuation'):
                if key in item:
                    resolved.add(item[key])
        return cls(
            np.asarray(x, float),
            np.asarray(y, int),
            frozenset(resolved),
            reviewed is None and replay_check,
            collect,
        )

    def pending(self, event_id, stage):
        return event_id not in self.resolved and not (self.skip_core and stage == 'core')


def _candidates(row, tracks, data, roster, kit, bound):
    """Emit the versioned feature vector for each plausible (track, player) pair.

    No player keys, match names, shirt numbers or absolute times enter the learner.
    """
    for track, lineup in tracks.items():
        original = track == row['track_id']
        receiver_track = track == row.get('recipient_track_id')
        goalie = roster[lineup['best']].get('goalkeeper', False)
        flight = measure(row, track, data, goalie) or {}
        line = fit(row, track, data, goalie) or {}
        near, contact = [], []
        for dt, vals in sorted(data.items()):
            if dt >= min(row['end_ms'] - row['start_ms'] - 120, 1300):
                continue
            ball = next((v for v in vals if v.track == track), None)
            if ball is None:
                continue
            rival = min((v.distance for v in vals if v.track != track), default=9)
            distance = ball.hand if goalie else ball.distance
            near.append(distance)
            if distance <= 0.48 and distance <= rival + 0.055:
                contact.append((dt, distance, rival))
        if not original and not flight and not line and not contact:
            continue

        def count(lo, hi, contact=contact):
            return min(sum(lo <= dt < hi for dt, _, _ in contact), 8) / 8

        nearest = min(near, default=3)
        closest_contact = min((x[1] for x in contact), default=1)
        separation = max([0] + [min(1, r - ds) for dt, ds, r in contact])
        closest = min([1200] + [abs(dt) for dt, _, _ in contact])
        track_features = [
            original,
            receiver_track,
            goalie,
            lineup['snap'] / 1450,
            min(lineup['samples'] / 12, 1),
            lineup['strength'],
            lineup['margin'],
            lineup['agree'],
            bool(flight),
            min(flight.get('alone', 0) / 6, 1),
            min(flight.get('after', 0) / 5, 1),
            min(flight.get('flight', 0) / 1.5, 1),
            bool(line),
            min(line.get('near', 0) / 6, 1),
            min(line.get('frames', 0) / 6, 1),
            bool(line and flight and abs(line['t'] - flight['t']) <= 300),
            count(-1250, -600),
            count(-600, 0),
            count(0, 350),
            count(350, 1500),
            min(1, nearest),
            closest_contact,
            separation,
            closest / 1200,
            max([0] + [min(1.0, (r - ds) * 2) for dt, ds, r in contact if -650 < dt < 200]),
        ]
        for player in sorted({lineup['best'], lineup['local'], lineup['nn'], lineup['joint']} - {None}):
            votes = [lineup[x] == player for x in ['best', 'joint', 'local', 'nn']]
            if sum(votes) < 2 and not votes[0] and not votes[1]:
                continue
            anchored = any(i[1] == player for i in lineup['anchors'])
            contradiction = bool(lineup['anchors']) and not anchored
            features = (
                track_features
                + votes
                + [
                    anchored,
                    contradiction,
                    sum(votes) / 4,
                    kit.player_id == player,
                    original and kit.player_id == player,
                    player == row.get('recipient_id'),
                    roster[player]['side'] == row['side'],
                ]
            )
            yield dict(
                key=row['id'],
                tid=track,
                player_id=player,
                side=roster[player]['side'],
                features=np.array(features, float).tolist(),
                evidence=dict(
                    flight=flight,
                    line=line,
                    contact=len(contact),
                    kit=votes,
                    score=lineup['strength'],
                    anchor=anchored,
                    # Keep the trained vector stable. For the review flag,
                    # inspect mixed anchors and simultaneous tracks as well.
                    conflict=any(i[1] != player for i in lineup['anchors'])
                    or conflict(bound, track, row['start_ms'], player),
                ),
            )


def _score(query, training):
    if not query:
        return {}
    x, y = training.x, training.y
    z = np.array([v['features'] for v in query])
    linear = make_pipeline(StandardScaler(), LogisticRegression(C=0.12, class_weight='balanced', max_iter=1000))
    forest = ExtraTreesClassifier(
        n_estimators=400,
        min_samples_leaf=3,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=2,
    )
    a, b = [m.fit(x, y).predict_proba(z)[:, 1] for m in [linear, forest]]
    groups = defaultdict(list)
    for v, p1, p2 in zip(query, a, b):
        groups[v['key']].append(
            {k: t for k, t in v.items() if k != 'features'}
            | dict(linear=round(float(p1), 4), tree=round(float(p2), 4), score=round(float((p1 + p2) / 2), 4))
        )
    return groups


def _select(items, row):
    if not items:
        return dict(stage='abstain', player_id=None, side=None, tid=None, score=None, margin=None, agreement=False)
    items.sort(key=lambda t: -t['score'])
    first = items[0]
    alt = next((t['score'] for t in items if t['player_id'] != first['player_id']), 0)
    margin = round(first['score'] - alt, 4)
    pid = first['player_id']
    e = first['evidence']
    joint = all(max(items, key=lambda t: t[key])['player_id'] == pid for key in ('linear', 'tree'))
    good = (
        joint
        and first['score'] >= 0.80
        and margin >= 0.30
        and sum(e['kit']) >= 3
        and (e['flight'] or e['line'])
        and not e['conflict']
        and e['score'] >= 0.42
        and pid != row.get('recipient_id')
        and first['tid'] != row.get('recipient_track_id')
    )
    stage = 'high' if good else 'check' if first['score'] >= 0.50 and margin >= 0.10 else 'abstain'
    return dict(
        stage=stage,
        player_id=pid if stage != 'abstain' else None,
        side=first['side'] if stage != 'abstain' else None,
        tid=first['tid'] if stage != 'abstain' else None,
        score=first['score'],
        margin=margin,
        agreement=joint,
    )


def _consensus(rule, ranked, items):
    """A diagnostic flag only, even when both release estimates agree."""
    if not ranked['player_id'] or ranked['player_id'] != rule['player_id'] or ranked['tid'] != rule['tid']:
        return False
    evidence = items[0]['evidence']
    f, line = evidence['flight'], evidence['line']
    return bool(f and line and f['alone'] >= 2 and line['near'] >= 1 and abs(line['t'] - f['t']) <= 300)


def _strong(d):
    return (
        d['strength'] >= 0.42
        and d['margin'] >= 0.18
        and d['agree'] >= 0.65
        and d['nn'] == d['best']
        and d['samples'] >= 3
        and d['snap'] <= 240
    )


def _suggest(row, lineup, data, roster, kit, evidence, bound, tracks, pitch):
    """Independent rules using the narrower lineup window and two release estimates."""
    linked_player = bridge(tracks, row, bound, roster) if row['track_id'] in lineup else None
    kit_ok = kit.confident and kit.visible
    ranked = []
    for tid, votes in lineup.items():
        original = tid == row['track_id']
        player = votes['best']
        goalie = roster[player].get('goalkeeper', False)
        trace = measure(row, tid, data, goalie)
        line = fit(row, tid, data, goalie)
        same = roster[player]['side'] == row['side']
        anchor = original and linked_player == player
        linked = bool(votes['anchors']) and all(r[1] == player for r in votes['anchors'])
        full = votes['joint'] == votes['nn'] == player == votes['local']
        agree = original and player == kit.player_id
        secure = full and _strong(votes) and agree and kit_ok
        contact = trace and trace['alone'] >= 2 and trace['frames'] >= 2
        synced = contact and line and line['near'] >= 2 and abs(line['t'] - trace['t']) <= 300 and line['others'] < 2
        if original:
            goal_distance = row['end_xy'][0] if row.get('direction') == 'left' else pitch['length_m'] - row['end_xy'][0]
            shot = not row['success'] and goal_distance <= 4.5 and abs(row['end_xy'][1] - pitch['width_m'] / 2) <= 3
            if (
                same
                and player != row.get('recipient_id')
                and not conflict(bound, tid, row['start_ms'], player)
                and (not votes['anchors'] or linked)
                and not shot
                and synced
                and (secure or anchor and agree and full and _strong(votes))
            ):
                return dict(
                    player_id=player,
                    stage='strict',
                    tid=tid,
                    why='Две оценки момента паса и подтверждённая привязка'
                    if anchor
                    else 'Две оценки момента паса и согласие классификаторов',
                )
        if votes['joint'] != player or votes['snap'] > 250 or votes['samples'] < 3:
            continue
        if not original and (
            not synced or not _strong(votes) or not full or abs(line['t']) > 650 or tid == row.get('recipient_track_id')
        ):
            continue
        verified = full and (_strong(votes) or agree and kit_ok) or anchor and agree and votes['local'] == player
        if not verified and not (
            original
            and (full and agree and votes['margin'] >= 0.09 or linked and agree and votes['local'] == player)
            and contact
        ):
            continue
        if not original and player == row.get('recipient_id'):
            continue
        if not same and not (contact or line and line['near'] > 0):
            continue
        if (
            not contact
            and not line
            and not (original and (anchor or evidence.contacts >= 2 or (votes['anchors'] and linked)))
        ):
            continue
        if player == row.get('recipient_id') and not (synced and goalie):
            continue
        rank = (
            3 * bool(synced)
            + 1.5 * bool(contact)
            + bool(line)
            + 1.3 * original
            + float(votes['strength'])
            + bool(anchor)
        )
        if not original:
            why = 'Другой трек на касании'
        elif not same:
            why = 'Возможна ошибка команды'
        elif player == row.get('recipient_id'):
            why = 'Нужна проверка получателя'
        elif not trace and not line:
            why = 'Нет надёжной траектории вылета'
        elif anchor:
            why = 'Привязка рядом с касанием'
        else:
            why = 'Проверить касание и направление'
        ranked.append((rank, dict(player_id=player, stage='candidate', tid=tid, why=why)))
    if ranked:
        return max(ranked, key=lambda pair: pair[0])[1]
    return dict(player_id=None, stage='abstain', tid=None, why='Недостаточно независимых признаков')


def rank_events(
    events, *, training, roster, bound, tracks, kits, evidence, gallery, pitch, artifacts, video, models, cache
):
    joint, extended = lineups(tracks, events, bound, roster, gallery, video, models, cache)
    positions = observe(tracks, artifacts, events) if joint or extended else {}
    candidates = []
    rules = {}
    for row in events:
        k = row['id']
        data = positions.get(k, {})
        kit = kits.get(k, Kit())
        candidates.extend(_candidates(row, extended.get(k, {}), data, roster, kit, bound))
        rules[k] = _suggest(row, joint.get(k, {}), data, roster, kit, evidence[k], bound, tracks, pitch)
    groups = _score(candidates, training) if training.y.size else {}
    examples = defaultdict(list)
    if training.collect:
        for item in candidates:
            examples[item['key']].append({name: item[name] for name in ('player_id', 'tid', 'features')})
    result = {}
    for row in events:
        k = row['id']
        items = groups.get(k, [])
        ranked = _select(items, row)
        rule = rules[k]
        rule['side'] = roster[rule['player_id']]['side'] if rule['player_id'] else None
        result[k] = dict(
            model=ranked,
            rule=rule,
            consensus=_consensus(rule, ranked, items),
            evidence=items[0]['evidence'] if ranked['player_id'] else None,
        )
        if training.collect:
            result[k]['candidates'] = examples[k]
    return result
