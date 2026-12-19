"""Private replay of processor evidence. No action versions, manual marks or writes."""

from collections import Counter, defaultdict
from uuid import NAMESPACE_URL, uuid5

from aifootball.analytics.ledger_pass_review import apply_pass_review
from aifootball.ratings.match_points import load_policy
from aifootball.ratings.match_points_v2 import load_policy_v2, match_points_v2
from aifootball.service.ratings.auto import _overlap, presence, video_roles


def _actor_index(tracks, assigned, sides):
    """IDs in the ledger are original package IDs, even after multiple splits in a review."""
    parts = defaultdict(list)
    for t in tracks:
        parts[t.get('split_from', t['track_id'])].append(t)

    def actor(tid, ms, side, *, touchline=False, returned_by=None, team=None):
        if tid is None or ms is None:
            return None, 'no_track'
        # Half-open at a cut. Allow a rounded final frame if it has no successor.
        candidates = [t for t in parts[tid] if any(round(a * 1000) <= ms < round(b * 1000) for a, b in t['intervals'])]
        if not candidates:
            candidates = [t for t in parts[tid] if any(ms == round(b * 1000) for _, b in t['intervals'])]
        if not candidates and returned_by is not None and len(parts[tid]) == 1:
            # For an observed kick-in taker outside the pitch, require the same uncut
            # track back in play during this pass and present at the reception.
            from aifootball.analytics.interceptions import CONTROL_WINDOW_S

            track = parts[tid][0]
            if 0 < returned_by - ms <= CONTROL_WINDOW_S * 1000 and any(
                ms < round(start * 1000) <= returned_by < round(end * 1000) for start, end in track['intervals']
            ):
                candidates = [track]
        if not candidates and touchline and len(parts[tid]) == 1:
            # One uncut part must bracket the pitch-mask gap. The processor
            # verifies continuous boxes while the taker is outside the pitch.
            from itertools import pairwise

            from aifootball.analytics.interceptions import CONTROL_WINDOW_S

            track = parts[tid][0]
            if any(
                0 < ms / 1000 - end <= CONTROL_WINDOW_S and 0 < start - ms / 1000 <= CONTROL_WINDOW_S
                for (_, end), (start, _) in pairwise(track['intervals'])
            ):
                candidates = [track]
        if len(candidates) != 1:
            return None, 'ambiguous' if candidates else 'outside_track'
        if team is not None and candidates[0].get('team', team) != team:
            return None, 'wrong_side'
        pid = assigned.get(candidates[0]['track_id'])
        if pid is None:
            return None, 'unassigned'
        if sides.get(pid) != side:
            return None, 'wrong_side'
        return pid, 'assigned'

    return actor


def _finish_review(goals, side_map, resolve):
    """The processor can return a finish for each team at one scoreboard change."""
    if {side_map.get('A'), side_map.get('B')} != {'home', 'away'}:
        return []
    plates = {'left': 'home', 'right': 'away'}
    hints = []
    for g in goals:
        side = side_map[g['team']]
        if plates.get(g['plate']) != side:
            continue
        pid, _ = resolve(g['track_id'], g['at_ms'], side, team=g['team'])
        giver, ms = g['assist_track_id'], g['assist_ms']
        if giver is not None and giver != g['track_id'] and ms is not None and ms < g['at_ms']:
            assistant, reason = resolve(giver, ms, side, team=g['team'])
            if reason == 'unassigned' or (assistant is not None and assistant != pid):
                hints.append(dict(**g, side=side, player_id=pid, assist_player_id=assistant))
                continue
        hints.append(g | dict(side=side, player_id=pid, assist_track_id=None, assist_ms=None, assist_player_id=None))
    return hints


def _keeper_zones(zones, index, owned, side_map, sides, spans, existing):
    """A track's total frame counts cannot be divided between manually split identities."""
    frames, near = Counter(), Counter()
    split = {track['split_from'] for track in index.values() if track.get('split_from') is not None}
    local = set()
    for z in zones:
        tid, team = z['track_id'], z['team']
        track = index.get(tid)
        if not track or tid in split or track.get('split_from') is not None or track.get('team') != team:
            continue
        if z['frames'] >= 30 and z['near'] * 10 >= 9 * z['frames']:
            local.add((z['period'], team, tid))
        pid = owned.get(tid)
        if pid in spans and sides[pid] == side_map[team]:
            frames[pid] += z['frames']
            near[pid] += z['near']
    candidates = {pid for pid, n in frames.items() if n >= 1500 and near[pid] * 10 >= 7 * n}
    # Simultaneous candidates on the same side are ambiguous, even if one has more frames.
    pool = existing | candidates
    keepers = {
        pid
        for pid in candidates
        if not any(p != pid and sides[p] == sides[pid] and _overlap(spans[p], spans[pid]) for p in pool)
    }
    return keepers, local


def _recover_saves(rows, saves, resolve, keepers, local):
    """Enrich a single existing save. Never copy a name from a teammate or a nearby time."""
    candidates = defaultdict(list)
    for s in saves:
        candidates[s['period'], s['team'], s['at_ms']].append(s['track_id'])
    pending = defaultdict(list)
    for r in rows:
        if r['kind'] == 'save' and r['track_id'] is None:
            pending[r['period'], r['team'], r['start_ms']].append(r)
    for (period, team, ms), matches in pending.items():
        if len(matches) != 1:
            continue
        r = matches[0]
        options = candidates.get((period, team, ms), ())
        if len(options) != 1 or (period, team, options[0]) not in local:
            continue
        tid = options[0]
        pid, reason = resolve(tid, ms, r['side'], team=team)
        if reason not in ('assigned', 'unassigned'):
            continue
        if pid is not None and pid not in keepers:
            pid, reason = None, 'unconfirmed_keeper'
        r.update(track_id=tid, player_id=pid, identity=reason)


def _identify(rows, run_id, side_map, resolve):
    for i, r in enumerate(rows):
        side = side_map[r['team']]
        pid, reason = resolve(
            r['track_id'],
            r['start_ms'],
            side,
            touchline=r.get('evidence') == 'touchline',
            returned_by=r['end_ms'] if r.get('evidence') == 'kick_in_return' else None,
        )
        recipient = resolve(r['recipient_track_id'], r['end_ms'], side)[0]
        opponent = resolve(r['opponent_track_id'], r['opponent_ms'], 'home' if side == 'away' else 'away')[0]
        key = f'aifootball:ledger:{run_id}:{r["period"]}'
        chain = str(uuid5(NAMESPACE_URL, f'{key}:{r["team"]}:{r["sequence"]}')) if r['sequence'] else None
        yield dict(
            **r,
            id=str(uuid5(NAMESPACE_URL, f'{key}:event:{i}')),
            side=side,
            player_id=pid,
            recipient_id=recipient,
            opponent_id=opponent,
            identity=reason,
            possession_id=chain,
            shot_id=None,
        )


def _classify(rows, goals):
    """Keep the original evidence. Only a single event can earn defensive points per recovery."""

    def key(r):
        return r['period'], r['track_id'], r['start_ms']

    def opponent(r):
        return r['period'], r['opponent_track_id'], r['opponent_ms']

    live = [r for r in rows if not r['excluded']]
    gains = {key(r): r for r in live if r['kind'] == 'recovery'}
    won = {key(r) for r in live if r['kind'] == 'duel' and r['success']}
    losses = {key(r) for r in live if r['kind'] == 'turnover'}
    defenses = defaultdict(list)
    for r in live:
        if r.get('evidence') == 'defense' and r['kind'] in ('tackle', 'interception') and r['opponent_ms'] is not None:
            defenses[opponent(r)].append(r)
    for r in rows:
        kind = r['kind']
        paired = opponent(r)
        if r['excluded']:
            yield 'stoppage_or_replay'
        elif r.get('evidence') in (
            'no_control',
            'shot_release',
            'restart_cross',
            'keeper_response',
            'pass_through',
            'pressing',
        ):
            yield r['evidence']
        elif kind == 'pass' and r['player_id'] and r['player_id'] == r['recipient_id']:
            yield 'same_player'
        elif kind == 'turnover' and r.get('evidence') == 'defense_loss':
            # The defender may be anonymous even when the subsequent holder is known.
            matches = defenses[key(r)]
            if (
                len(matches) != 1
                or matches[0]['side'] == r['side']
                or matches[0]['track_id'] not in (None, r['opponent_track_id'])
                or not r['start_ms'] < matches[0]['start_ms'] <= r['end_ms'] == r['opponent_ms']
            ):
                yield 'unconfirmed_change'
            else:
                yield None
        elif kind == 'turnover' and (
            paired not in gains
            or opponent(gains[paired]) != key(r)
            or gains[paired]['side'] == r['side']
            or paired[2] <= r['start_ms']
        ):
            yield 'unconfirmed_change'
        elif (
            r.get('evidence') not in ('defense', 'contest')
            and kind in ('interception', 'duel')
            and (kind != 'duel' or r['success'])
            and (key(r) not in gains or paired not in losses or opponent(gains[key(r)]) != paired)
        ):
            yield 'unconfirmed_change'
        elif kind == 'interception' and key(r) in won:
            yield 'same_contest'
        elif kind == 'shot' and (r['side'], r['start_ms']) in goals:
            yield 'protocol_goal'
        else:
            yield None


def _links(rows, window):
    """Only direct reception → shot or gain → counter in one observed phase."""
    gains = {(r['period'], r['track_id'], r['start_ms']): r for r in rows if r['kind'] == 'recovery'}
    losses = {}
    for r in rows:
        if r['kind'] == 'turnover':
            gain = gains.get((r['period'], r['opponent_track_id'], r['opponent_ms']))
            if gain and gain['possession_id']:
                losses[gain['possession_id']] = r
    latest = {}
    shots = defaultdict(list)
    for r in rows:
        if r['kind'] == 'shot':
            shots[r['period'], r['side']].append(r)
    linked = set()
    for r in rows:
        # A specialist alert is centred on a contact window. Only pair it
        # with a shot corroborated by the same detector, including early windows.
        if r['kind'] in ('shot_block', 'save'):
            other = 'away' if r['side'] == 'home' else 'home'

            def matches(shot, response=r):
                dt = response['start_ms'] - shot['start_ms']
                if response.get('evidence') == 'lineblock':
                    return shot.get('evidence') in ('keeper_contact', 'release') and -220 <= dt <= 1300
                if response.get('evidence') == 'held':
                    return shot.get('evidence') == 'held' and 0 <= dt <= 1200
                return 0 <= dt <= 1000

            options = [s for s in shots[r['period'], other] if matches(s)]
            if len(options) == 1 and options[0]['id'] not in linked:
                r['shot_id'] = options[0]['id']
                linked.add(r['shot_id'])
        seq = r['possession_id']
        if not seq:
            continue
        if r['kind'] == 'pass':
            latest[seq] = r
        if r['kind'] != 'shot':
            continue
        p = latest.pop(seq, None)
        if (
            p
            and p['success']
            and p['recipient_track_id'] == r['track_id']
            and p['recipient_id'] == r['player_id']
            and (not p['player_id'] or p['player_id'] != r['player_id'])
            and p['end_ms'] <= r['start_ms']
            and 0 < r['start_ms'] - p['start_ms'] <= window
        ):
            p['shot_id'] = r['id']
        loss = losses.pop(seq, None)
        if loss and loss['side'] != r['side'] and 0 < r['start_ms'] - loss['end_ms'] <= window:
            loss['shot_id'] = r['id']


def _rate(rows, match, pitch, policy):
    attempts = []
    losses = []
    actions = []
    for r in rows:
        kind = r['kind']
        event = dict(id=r['id'], player_id=r['player_id'], t=r['start_ms'], shot_id=r['shot_id'])
        if kind == 'pass':
            if event['player_id']:
                # Team-level evidence can exist without a uniquely identified recipient.
                if not r['recipient_id']:
                    event['shot_id'] = None
                attempts.append(dict(**event, success=r['success']))
            continue
        # Attribute the player at release, locate the loss at the actual transfer.
        if kind == 'turnover':
            event['t'] = r['end_ms']
        point = (r['end_xy'] or r['start_xy']) if kind == 'turnover' else r['start_xy']
        if point:
            x, y = point
            event.update(
                x_m=x,
                y_m=y,
                length_m=pitch['length_m'],
                width_m=pitch['width_m'],
                direction=None if r['direction'] == 'unknown' else r['direction'],
            )
        if kind == 'turnover':
            if event['player_id']:
                losses.append(event)
            continue
        # A recovery alone is not evidence of an interception. Unattributed saves
        # must not silently default to the only goalkeeper in the roster.
        if kind in ('recovery', 'carry', 'pickup') or (kind == 'save' and not event['player_id']):
            continue
        actions.append(
            dict(
                **event,
                side=r['side'],
                kind={'interception': 'recovery', 'tackle': 'duel'}.get(kind, kind),
                success=r['success'],
                on_target=r['on_target'],
                source='cv' if kind == 'shot' else 'ledger',
            )
        )
    result = match_points_v2(
        match=dict(**match, actions=actions, passes=dict(Counter(r['player_id'] for r in attempts))),
        attempts=attempts,
        losses=losses,
        policy=policy,
    )
    result['on_court_source'] = 'video' if match['presence'] else None
    return result


def _statistics(rows):
    """One event may have several pieces of evidence, never score raw recoveries as interceptions."""
    teams = {side: Counter() for side in ('home', 'away')}
    players = defaultdict(Counter)
    for r in rows:
        kind = r['kind']
        counts = Counter({kind: 1})
        if kind == 'pass':
            counts['completed'] += int(r['success'])
            counts['chances'] += int(bool(r['shot_id']))
        elif kind == 'turnover':
            counts['counter_shots'] += int(bool(r['shot_id']))
        elif kind == 'shot':
            counts['on_target'] += int(r['on_target'] is True)
        elif kind in ('duel', 'tackle'):
            counts['won'] += int(r['success'])
        teams[r['side']].update(counts)
        if r['player_id']:
            if kind == 'pass' and not r['recipient_id']:
                counts['chances'] = 0
            players[r['player_id']].update(counts)
        else:
            teams[r['side']]['without_player'] += 1
    return teams, dict(players)


def _video_preview(hints, board, rows, match, pitch, policy):
    """Private what-if for a score-only protocol, never fill or reorder protocol events."""
    if (
        not board
        or not hints
        or any(g['own_goal'] or g['player_id'] or g['assist_id'] or g['t'] is not None for g in match['goals'])
    ):
        return None
    if Counter(g['side'] for g in hints) != Counter(g['side'] for g in match['goals']):
        return None
    markers = {(g['side'], g['period'], round(1000 * g['t_s'])) for g in board['goals']}
    if (
        len(markers) != len(board['goals'])
        or len(markers) != len(hints)
        or markers != {(h['plate'], h['period'], h['board_ms']) for h in hints}
    ):
        return None
    moments = sorted(h['at_ms'] for h in hints)
    if any(b - a < 2500 for a, b in zip(moments, moments[1:])):
        return None
    goals = [
        dict(
            id=f'video-{h["at_ms"]}',
            side=h['side'],
            player_id=h['player_id'],
            assist_id=h['assist_player_id'],
            t=h['at_ms'],
            own_goal=False,
        )
        for h in hints
    ]
    # Do not award extra shot points for a finish or for a cross first
    # classified as a shot. Rebuild dependent links on a private copy.
    contacts = {(h['side'], ms) for h in hints for ms in (h['at_ms'], h['assist_ms']) if ms is not None}
    attempts = [
        r | dict(shot_id=None) for r in rows if not (r['kind'] == 'shot' and (r['side'], r['start_ms']) in contacts)
    ]
    _links(attempts, policy['shot_window_ms'])
    return _rate(attempts, match | dict(goals=goals), pitch, policy)


def auto_ledger(
    *,
    run_id,
    ledger,
    tracks,
    assigned,
    side_map,
    lineup,
    protocol,
    pitch,
    duration_ms,
    players_on_pitch,
    recovery=None,
    scoreboard=None,
    pass_decisions=(),
):
    """Replay with existing identity bindings and protocol facts only. Never read action labels."""
    sides = {p['player_id']: p['side'] for p in lineup}
    index = {t['track_id']: t for t in tracks}
    owned = {tid: pid for tid, pid in assigned.items() if pid in sides and tid in index}
    spans = presence(index, owned, sides, duration_ms, players_on_pitch)
    recovery = recovery or {}
    resolve = _actor_index(tracks, owned, sides)
    # Existing role/identity decisions must survive a replay with optional evidence.
    keeper_ids = {pid for pid, role in video_roles(index, owned, spans, sides).items() if role == 'goalkeeper'}
    supported, local = _keeper_zones(recovery.get('zones', ()), index, owned, side_map, sides, spans, keeper_ids)
    keepers = {'home': [], 'away': []}
    for pid in sorted(keeper_ids | supported):
        keepers[sides[pid]].append(dict(player_id=pid, intervals=spans[pid]))
    goals = [
        dict(
            id=e['id'],
            side=e['side'],
            player_id=e.get('player_id'),
            assist_id=e.get('assist_id'),
            own_goal=bool(e.get('own_goal')),
            t=e.get('video_ms'),
        )
        for e in protocol
        if e['kind'] == 'goal' and e.get('side') in keepers
    ]
    cards = [dict(player_id=e.get('player_id'), card=e['card']) for e in protocol if e['kind'] == 'card']
    policy = load_policy_v2()
    rows = list(_identify(ledger, run_id, side_map, resolve))
    times = {(g['side'], g['t']) for g in goals if g['t'] is not None}
    for r, reason in zip(rows, _classify(rows, times), strict=True):
        r['skip'] = reason
    apply_pass_review(rows, pass_decisions, sides, side_map, keeper_ids | supported)
    usable = [r for r in rows if not r['skip']]
    if recovery.get('saves'):
        _recover_saves(usable, recovery['saves'], resolve, supported, local)
    _links(usable, policy['shot_window_ms'])
    match = dict(
        lineup=lineup,
        goals=goals,
        cards=cards,
        goalkeepers=keepers,
        presence=spans,
        partial=['passes', 'shots', 'saves', 'duels', 'recoveries', 'shot_blocks', 'turnovers'],
        policy=load_policy(),
    )
    rating = _rate(usable, match, pitch, policy)
    teams, players = _statistics(usable)
    hints = _finish_review(recovery.get('goals', ()), side_map, resolve)
    return dict(
        teams=teams,
        players=players,
        run_id=str(run_id),
        rows=rows,
        finish_review=hints,
        video_rating_preview=_video_preview(hints, scoreboard, usable, match, pitch, policy),
        rating=rating,
        goals_without_time=sum(g['t'] is None for g in goals),
        presence_ms={pid: sum(b - a for a, b in intervals) for pid, intervals in spans.items()},
    )
