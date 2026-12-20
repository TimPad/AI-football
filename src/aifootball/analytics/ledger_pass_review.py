"""Private, event-scoped decisions for a fixed video ledger. Never extend a track binding."""

from hashlib import sha256
from math import isfinite

from aifootball.analytics.exchange import load_json
from aifootball.analytics.pass_corrections import (
    RELATED,
    ball_endpoints,
    correct_pass,
    remove_linked,
    validate_correction,
)


def review_context(result, frozen_bytes, opponent_bytes, players_on_pitch):
    return dict(
        schema='pass-review-v1',
        match_id=result.manifest['match_id'],
        run_id=result.manifest['run_id'],
        content_hash=result.content_hash,
        snapshot_sha256=sha256(frozen_bytes).hexdigest(),
        opponents_sha256=sha256(opponent_bytes).hexdigest() if opponent_bytes is not None else None,
        players_on_pitch=players_on_pitch,
    )


_RESTART = {'success', 'merge_duplicate', 'false_continuation', 'incoming_pass', 'invalid_reception'}


def _measure_contacts(result, artifacts, decisions, job):
    import polars as pl

    if not artifacts:
        raise ValueError('Missing observation directory for corrected contact')
    meta = load_json((artifacts / 'meta.json').read_bytes(), 'meta')
    if (
        meta.get('camera_profile_id') != result.manifest['camera_profile_id']
        or meta.get('context_hash') != result.manifest['context_hash']
        or meta.get('source_sha256') != result.manifest['source_video']['sha256']
    ):
        raise ValueError('Different source of pass measurements')
    state = pl.read_parquet(artifacts / 'state.parquet', columns=['ts', 'track_id', 'x_m', 'y_m', 'interpolated'])
    pitch = result.report['pitch']
    ball_contacts = []
    kick_ins = []
    releases = {}
    for item in decisions:
        contacts = item['contacts']
        if not isinstance(contacts, dict) or set(contacts) != {'start', 'end'}:
            raise ValueError('Expected release and reception contacts')
        points = {}
        for name, pair in contacts.items():
            if (
                item['action'] == 'correct'
                and not item['success']
                and name == 'end'
                and isinstance(pair, list)
                and len(pair) == 2
                and pair[0] == 'ball'
                and type(pair[1]) is int
                and pair[1] >= 0
            ):
                ball_contacts.append((points, 'end', pair[1]))
                points.update(end_ms=pair[1], recipient_track_id=None)
                continue
            at_ball = (
                item['action'] == 'correct'
                and name == 'start'
                and isinstance(pair, list)
                and len(pair) == 3
                and pair[2] in ('ball', 'kick_in')
            )
            kick_in = at_ball and pair[2] == 'kick_in'
            if at_ball:
                pair = pair[:2]
            if not isinstance(pair, list) or len(pair) != 2 or not all(type(v) is int and v >= 0 for v in pair):
                raise ValueError('Invalid track or contact time')
            tid, ms = pair
            if at_ball:
                if ms in releases:
                    raise ValueError('Duplicate ball release')
                releases[ms] = tid
                if kick_in:
                    if not item['success'] or not item['player_id'] or not item['recipient_id']:
                        raise ValueError('Expected confirmed kick-in participants')
                    kick_ins.append(points)
                else:
                    ball_contacts.append((points, name, ms))
                points.update(track_id=tid, start_ms=ms)
                continue
            delta = (pl.col('ts') - ms / 1000).abs()
            nearest = state.filter((pl.col('track_id') == tid) & ~pl.col('interpolated') & (delta <= 0.2)).sort(delta)
            if nearest.is_empty():
                raise ValueError('Unobserved pass contact')
            x, y = nearest.select('x_m', 'y_m').row(0)
            if not (isfinite(x) and isfinite(y) and 0 <= x <= pitch['length_m'] and 0 <= y <= pitch['width_m']):
                raise ValueError('Pass contact outside the pitch')
            points[name + '_xy'] = [round(x, 3), round(y, 3)]
            points[name + '_ms'] = ms
            points['track_id' if name == 'start' else 'recipient_track_id'] = tid
        if item['action'] == 'correct':
            halves = {p['key']: p['spans'] for p in result.report.get('periods', ()) if p['key'] in ('h1', 'h2')}
            if halves:
                item['observed_periods'] = [
                    int(half[1:])
                    for half, spans in halves.items()
                    if any(
                        round(a * 1000) <= points['start_ms'] and points['end_ms'] <= round(b * 1000) for a, b in spans
                    )
                ]
        item['measured'] = points
    if kick_ins:
        from .pass_author_restart import measure_kick_ins

        measure_kick_ins(result, artifacts, job, kick_ins)
    if ball_contacts:
        endpoints = ball_endpoints(result, artifacts, job, {t for _, _, t in ball_contacts}, releases)
        for pts, name, t in ball_contacts:
            pts[name + '_xy'] = endpoints[t]


def read_review(path, result, frozen_bytes, opponent_bytes, players_on_pitch, *, artifacts=None, job=None):
    """Proposals cannot be substituted for an explicit list of decisions."""
    document = load_json(path.read_bytes(), 'pass review')
    decisions = document.pop('decisions', None)
    if document != review_context(result, frozen_bytes, opponent_bytes, players_on_pitch):
        raise ValueError('Pass review is stale or belongs to a different match, package or lineup')
    if not isinstance(decisions, list) or not decisions:
        raise ValueError('Expected confirmed pass decisions')
    for item in decisions:
        if not isinstance(item, dict) or not isinstance(item.get('id'), str):
            raise ValueError('Invalid reviewed event')
        if item.get('action') == 'reject':
            if set(item) - {'id', 'action', 'cancel_change'} or type(item.get('cancel_change', False)) is not bool:
                raise ValueError('Invalid rejection')
        elif item.get('action') == 'defer':
            if set(item) != {'id', 'action', 'remove'} or not isinstance(item['remove'], list) or not item['remove']:
                raise ValueError('Invalid cancellation for unresolved pass')
        elif item.get('action') == 'correct':
            validate_correction(item)
        elif item.get('action') == 'assign':
            if (
                not isinstance(item.get('player_id'), str)
                or set(item) - {'id', 'action', 'player_id', 'recipient_id', 'contacts'} - _RESTART
            ):
                raise ValueError('Invalid reviewed pass author')
        else:
            raise ValueError('Unknown pass decision')
    if len({r['id'] for r in decisions}) != len(decisions):
        raise ValueError('Repeated pass decision')
    refs = [d[key] for d in decisions for key in _RESTART - {'success'} if key in d]
    refs.extend(ref for d in decisions for key in RELATED for ref in d.get(key, ()))
    if (
        any(not isinstance(ref, str) for ref in refs)
        or len(set(refs)) != len(refs)
        or set(refs) & {d['id'] for d in decisions}
    ):
        raise ValueError('Invalid or overlapping related event')
    contacts = [d for d in decisions if 'contacts' in d]
    if contacts:
        _measure_contacts(result, artifacts, contacts, job)
    return decisions


def _cancel_change(rows, event):
    """A confirmed same-team restart cannot also be a turnover to its receiver.

    Only void the exact reciprocal contact. A dribble instead of a pass can
    still end in a real loss, so a rejection alone never cancels a change.
    """
    sender = event['track_id'], event['start_ms']
    receiver = event['opponent_track_id'], event['opponent_ms']
    if None in sender or None in receiver:
        raise ValueError('Missing paired contact')
    for r in rows:
        if r['skip'] or r['period'] != event['period']:
            continue
        actor = r['track_id'], r['start_ms']
        other = r['opponent_track_id'], r['opponent_ms']
        if (r['kind'] == 'turnover' and actor == sender and other == receiver and r['side'] == event['side']) or (
            r['kind'] in ('recovery', 'interception', 'tackle', 'duel')
            and actor == receiver
            and other == sender
            and r['side'] != event['side']
        ):
            r['skip'] = 'reviewed_no_change'


def _restart(rows, by_id, e, d, side, team, keepers):
    """Repair only explicitly linked events of the same distribution."""
    pid = d['player_id']
    recipient = d.get('recipient_id')
    if pid not in keepers or e['success'] is not False or d.get('success') is not True or e['recipient_id'] is not None:
        raise ValueError('Inconsistent reviewed goalkeeper distribution')
    _cancel_change(rows, e)
    for key in sorted(_RESTART - {'success'}):
        if key not in d:
            continue
        r = by_id.get(d[key])
        if not r or r['skip'] or r['period'] != e['period'] or abs(r['start_ms'] - e['start_ms']) > 5000:
            raise ValueError('Unrelated goalkeeper event')
        if key == 'invalid_reception':
            if (
                r['kind'] not in ('recovery', 'carry')
                or r['track_id'] != e['track_id']
                or r['start_ms'] >= e['start_ms']
                or r['side'] != e['side']
            ):
                raise ValueError('Unrelated keeper reception')
            r['skip'] = 'reviewed_no_change'
        elif key == 'incoming_pass':
            if (
                r['kind'] != 'pass'
                or r['side'] != side
                or r['success'] is not False
                or r['opponent_track_id'] != e['track_id']
                or r['end_ms'] > e['start_ms']
                or r['player_id'] in (None, pid)
            ):
                raise ValueError('Unrelated back pass')
            _cancel_change(rows, r)
            r.update(
                success=True,
                identity='reviewed_pass',
                recipient_id=pid,
                recipient_track_id=e['track_id'],
                opponent_id=None,
                opponent_track_id=None,
                opponent_ms=None,
            )
        elif key == 'merge_duplicate':
            if (
                r['kind'] != 'pass'
                or r['side'] != side
                or r['player_id'] != pid
                or r['recipient_id'] != recipient
                or not r['success']
                or not r['end_xy']
                or r['track_id'] != e['opponent_track_id']
                or r['start_ms'] <= e['start_ms']
            ):
                raise ValueError('Not a duplicate distribution')
            r['skip'] = 'reviewed_duplicate'
            e.update(end_xy=r['end_xy'], end_ms=r['end_ms'])
        elif key == 'false_continuation':
            if (
                r['kind'] != 'pass'
                or r['side'] != e['side']
                or r['success'] is not False
                or r['opponent_track_id'] != e['opponent_track_id']
                or r['start_ms'] <= e['end_ms']
            ):
                raise ValueError('Unrelated continuation')
            _cancel_change(rows, r)
            r['skip'] = 'reviewed_no_pass'
    e.update(
        team=team,
        side=side,
        direction={'left': 'right', 'right': 'left', 'unknown': 'unknown'}[e['direction']],
        success=True,
        recipient_id=recipient,
        recipient_track_id=None,
        opponent_id=None,
        opponent_track_id=None,
        opponent_ms=None,
        possession_id=None,
        sequence=None,
    )


def apply_pass_review(rows, decisions, sides, side_map, keepers):
    """Run on fresh, identified rows, before linking shots and computing either rating."""
    if not decisions:
        return
    by_id = {r['id']: r for r in rows}
    teams = {v: k for k, v in side_map.items()}
    for d in decisions:
        e = by_id.get(d['id'])
        if (
            not e
            or e['kind'] != 'pass'
            or e['skip']
            or e['player_id'] != d.get('previous_player_id')
            or (e['player_id'] is not None and d['action'] != 'correct')
            or (e['player_id'] is None and e['identity'] not in ('unassigned', 'outside_track'))
        ):
            raise ValueError('Review must match a visible pass and its original author')
        if d['action'] == 'defer':
            remove_linked(e, by_id, d, e)
            continue
        if d['action'] == 'correct':
            correct_pass(e, by_id, d, sides, teams)
            continue
        if d['action'] == 'reject':
            if d.get('cancel_change'):
                _cancel_change(rows, e)
            e['skip'] = 'automatic_replay' if d.get('automatic') else 'reviewed_no_pass'
            continue
        pid = d['player_id']
        side = sides.get(pid)
        recipient = d.get('recipient_id', e['recipient_id'])
        if (
            side not in teams
            or pid == recipient
            or (recipient is not None and (not isinstance(recipient, str) or sides.get(recipient) != side))
            or e['recipient_id'] not in (None, recipient)
        ):
            raise ValueError('Missing pass author, conflicting recipient or pass to self')
        if side != e['side']:
            _restart(rows, by_id, e, d, side, teams[side], keepers)
        elif _RESTART.intersection(d):
            raise ValueError('An author-only decision cannot change the pass outcome')
        if 'recipient_id' in d:
            if not e['success'] or not recipient:
                raise ValueError('Missing or unsuccessful reviewed reception')
            e['recipient_id'] = recipient
        if 'measured' in d:
            points = d['measured']
            if (
                not e['success']
                or not recipient
                or points['start_ms'] >= points['end_ms']
                or points['track_id'] == points['recipient_track_id']
                or any(abs(points[k] - e[k]) > 1500 for k in ('start_ms', 'end_ms'))
            ):
                raise ValueError('Unrelated pass contact times')
            e.update(points, possession_id=None, sequence=None)
        e.update(player_id=pid, identity='automatic_pass' if d.get('automatic') else 'reviewed_pass')
    if any('measured' in d for d in decisions):
        rows.sort(key=lambda r: r['start_ms'])
