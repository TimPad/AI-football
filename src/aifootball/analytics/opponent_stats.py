"""Private, read-only replay of a validated ledger with local identity evidence.

Requires the web extra for the shared ledger implementation, but no database.
Only the selected side gets new bindings. A short observation is not a shift,
a goalkeeper role, a reason to bridge a tracking gap or a protocol amendment.
"""

from collections import Counter, defaultdict
from itertools import pairwise
from uuid import UUID

from aifootball.analytics.exchange import ValidatedResult
from aifootball.analytics.ledger_pass_review import apply_pass_review
from aifootball.ratings.match_points import load_policy
from aifootball.ratings.match_points_v2 import load_policy_v2
from aifootball.service.ratings import ledger
from aifootball.service.ratings.auto import presence, video_roles


def _uuid(value):
    return str(UUID(str(value)))


def _lineup(snapshot, side, aliases):
    lineup = list(snapshot['lineup'])
    known = {_uuid(p['player_id']) for p in lineup}
    if len(known) != len(lineup):
        raise ValueError('Duplicate player in snapshot')
    for alias in aliases:
        pid = _uuid(alias['player_id'])
        label = alias.get('display_name')
        if pid in known or alias['side'] != side or not isinstance(label, str) or not label.strip():
            raise ValueError('Invalid or conflicting alias')
        known.add(pid)
        lineup.append(dict(player_id=pid, side=side, display_name=label.strip()))
    return lineup


def _resolver(result, snapshot, side, bindings, sides, assigned, duration):
    current = {t['track_id']: t for t in result.tracks['tracks']}
    frozen = defaultdict(list)
    for t in snapshot['tracks']:
        tid = t.get('split_from', t['track_id'])
        spans = current.get(tid, {}).get('intervals', ())
        if not all(any(c - 0.001 <= a and b <= d + 0.001 for c, d in spans) for a, b in t['intervals']):
            raise ValueError('Incompatible frozen track intervals')
        if t['track_id'] in assigned:
            for a, b in t['intervals']:
                frozen[tid].append((round(a * 1000), round(b * 1000), assigned[t['track_id']]))

    windows = defaultdict(list)
    for row in bindings:
        tid, start, end = row['track_id'], row['start_ms'], row['end_ms']
        pid = _uuid(row['player_id'])
        if any(type(n) is not int for n in (tid, start, end)) or not 0 <= start < end <= duration:
            raise ValueError('Invalid track or time window')
        track = current.get(tid)
        if (
            not track
            or track.get('role') not in ('player', 'goalkeeper')
            or snapshot['side_map'].get(track['team']) != side
            or sides.get(pid) != side
        ):
            raise ValueError('Unknown player, track or wrong team')
        # Clip to observed parts instead of extending the mask over a gap.
        used = False
        for a, b in track['intervals']:
            lo, hi = max(start, round(a * 1000)), min(end, round(b * 1000))
            if lo >= hi:
                continue
            if any(other != pid and x < hi and lo < y for x, y, other in frozen[tid]):
                raise ValueError('Binding conflicts with frozen identity')
            windows[tid].append((lo, hi, pid))
            used = True
        if not used:
            raise ValueError('Binding outside track')

    existing = ledger._actor_index(snapshot['tracks'], assigned, sides)

    def resolve(tid, ms, event_side, **options):
        pid, reason = existing(tid, ms, event_side, **options)
        if event_side != side or ms is None or reason not in ('unassigned', 'outside_track'):
            return pid, reason
        candidates = {p for start, end, p in windows.get(tid, ()) if start <= ms < end}
        if len(candidates) > 1:
            return None, 'ambiguous'
        return (candidates.pop(), 'assigned') if candidates else (pid, reason)

    return resolve


def _finishes(goals, hints, board, side):
    """Align the score progression, never the protocol clock. Keep all original authors.

    A team with official goals need not have all of its finishes on camera.
    For a score-only match require complete marker coverage on both sides,
    as in the private video preview. Unknown players stay in the denominator.
    """
    if not board or not goals or any(g['own_goal'] for g in goals):
        return []
    plate = {'home': 'left', 'away': 'right'}
    labels = [plate[g['side']] for g in goals]
    if labels != [m['side'] for m in board['goals']] or any(
        board['final'][p] != labels.count(p) for p in plate.values()
    ):
        return []
    fixed = {g['side'] for g in goals if g['player_id'] or g['assist_id'] or g['t'] is not None}
    if side in fixed:
        return []
    requested = set(plate.values()) if not fixed else {plate[side]}
    selected = sorted((h for h in hints if h['plate'] in requested), key=lambda h: h['at_ms'])
    markers = [(m['side'], m['period'], round(m['t_s'] * 1000)) for m in board['goals'] if m['side'] in requested]
    # Several delayed scoreboard changes for the same team in the same half may
    # arrive out of shot order. Require every marker once and the exact score path.
    if len(set(markers)) != len(markers) or Counter(markers) != Counter(
        (h['plate'], h['period'], h['board_ms']) for h in selected
    ):
        return []
    if [(p, period) for p, period, _ in markers] != [(h['plate'], h['period']) for h in selected]:
        return []
    if any(b['at_ms'] - a['at_ms'] < 2500 for a, b in pairwise(selected)):
        return []
    return selected


def _counts(rows, finishes):
    teams, players = ledger._statistics(rows)
    for h in finishes:
        for key, counts in (
            ('player_id', dict(goals=1, shot=1, on_target=1)),
            ('assist_player_id', dict(assists=1)),
        ):
            pid = h[key]
            if pid:
                players.setdefault(pid, Counter()).update(counts)
        teams[h['side']].update(goals=1, shot=1, on_target=1, without_player=int(not h['player_id']))
    return teams, {pid: dict(counts) for pid, counts in players.items()}


def opponent_stats(
    result: ValidatedResult, snapshot, bindings, *, side, players_on_pitch, aliases=(), pass_decisions=()
):
    """Apply approved [start_ms, end_ms) windows on original track IDs to a single match.

    Each binding has track_id, player_id (UUID), start_ms and end_ms. Extra
    participants must have a distinct player_id, side and display_name in aliases.
    The caller must reuse the snapshot's original tracking artifacts. The output
    is private: players and period_players are observed counts, never complete
    match totals. Only rating.items contains provisional, whole-match scores.
    """
    manifest = result.manifest
    mapping = snapshot['side_map']
    if (
        side not in ('home', 'away')
        or {mapping.get('A'), mapping.get('B')} != {'home', 'away'}
        or type(players_on_pitch) is not int
        or players_on_pitch < 1
        or manifest['match_id'] != snapshot['match_id']
        or manifest['source_video']['sha256'] != snapshot['video']['sha256']
        or not result.events
        or 'ledger' not in result.events
    ):
        raise ValueError('Incompatible match, video, teams or missing ledger')
    duration = round(manifest['source_video']['duration_s'] * 1000)
    lineup = _lineup(snapshot, side, aliases)
    sides = {p['player_id']: p['side'] for p in lineup}
    tracks = {t['track_id']: t for t in snapshot['tracks']}
    assigned = {int(tid): pid for tid, pid in snapshot['assigned'].items()}
    if not assigned.keys() <= tracks.keys() or not set(assigned.values()) <= {
        p['player_id'] for p in snapshot['lineup']
    }:
        raise ValueError('Invalid frozen assignment')
    resolve = _resolver(result, snapshot, side, bindings, sides, assigned, duration)
    recovery = result.events.get('recovery') or {}
    rows = list(ledger._identify(result.events['ledger'], manifest['run_id'], mapping, resolve))
    hints = ledger._finish_review(recovery.get('goals', ()), mapping, resolve)
    goals = [
        dict(
            id=e['id'],
            side=e['side'],
            player_id=e.get('player_id'),
            assist_id=e.get('assist_id'),
            t=e.get('video_ms'),
            own_goal=bool(e.get('own_goal')),
        )
        for e in snapshot['protocol']
        if e['kind'] == 'goal' and e.get('side') in ('home', 'away')
    ]
    finishes = _finishes(goals, hints, result.report.get('scoreboard'), side)
    times = {(g['side'], g['t']) for g in goals if g['t'] is not None}
    strikes = {(h['side'], h['at_ms']) for h in finishes}
    if finishes:
        selected = {h['side'] for h in finishes}
        for g, h in zip((g for g in goals if g['side'] in selected), finishes, strict=True):
            g.update(player_id=h['player_id'], assist_id=h['assist_player_id'])
            # Never introduce one-sided on-court penalties for the team whose
            # goals have official authors but no video clock.
            if len(finishes) == len(goals):
                g['t'] = h['at_ms']
    crosses = {(h['side'], h['assist_ms'], h['assist_track_id']) for h in finishes if h['assist_ms'] is not None}
    for r, reason in zip(rows, ledger._classify(rows, times), strict=True):
        if not reason and r['kind'] == 'shot' and (r['side'], r['start_ms']) in strikes:
            reason = 'video_goal'
        if not reason and r['kind'] == 'shot' and (r['side'], r['start_ms'], r['track_id']) in crosses:
            reason = 'assist_contact'
        r['skip'] = reason

    # Tiny identity windows establish an action, never goalkeeper or on-court minutes.
    spans = presence(tracks, assigned, sides, duration, players_on_pitch)
    keepers = {pid for pid, role in video_roles(tracks, assigned, spans, sides).items() if role == 'goalkeeper'}
    supported, local = ledger._keeper_zones(recovery.get('zones', ()), tracks, assigned, mapping, sides, spans, keepers)
    apply_pass_review(rows, pass_decisions, sides, mapping, keepers | supported)
    usable = [r for r in rows if not r['skip']]
    ledger._recover_saves(usable, recovery.get('saves', ()), resolve, supported, local)
    policy = load_policy_v2()
    ledger._links(usable, policy['shot_window_ms'])
    match = dict(
        lineup=lineup,
        goals=goals,
        cards=[dict(player_id=e.get('player_id'), card=e['card']) for e in snapshot['protocol'] if e['kind'] == 'card'],
        goalkeepers={
            team: [dict(player_id=p, intervals=spans[p]) for p in sorted(keepers | supported) if sides[p] == team]
            for team in ('home', 'away')
        },
        presence=spans,
        partial=['passes', 'shots', 'saves', 'duels', 'recoveries', 'shot_blocks', 'turnovers'],
        policy=load_policy(),
    )
    rating = ledger._rate(usable, match, result.report['pitch'], policy)
    rating.update(video_preview=True, complete=False)
    teams, players = _counts(usable, finishes)
    periods = {r['period'] for r in rows} | {h['period'] for h in finishes}
    return dict(
        run_id=manifest['run_id'],
        teams=teams,
        players=players,
        period_players={
            str(period): _counts(
                [r for r in usable if r['period'] == period], [h for h in finishes if h['period'] == period]
            )[1]
            for period in sorted(periods)
        },
        rows=rows,
        finish_review=hints,
        finishes=finishes,
        rating=rating,
    )
