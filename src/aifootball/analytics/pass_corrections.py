"""Explicit contact corrections. No inference or extension of player bindings."""

from math import isfinite

RELATED = ('remove', 'sender_actions', 'receiver_actions', 'opponent_actions', 'first_time_shot')
_REQUIRED = {'id', 'action', 'player_id', 'side', 'recipient_id', 'success', 'contacts'}
_ALLOWED = _REQUIRED | set(RELATED) | {'previous_player_id', 'opponent_id'}


def validate_correction(d):
    if (
        not _REQUIRED <= d.keys() <= _ALLOWED
        or d['side'] not in ('home', 'away')
        or type(d['success']) is not bool
        or any(
            d.get(k) is not None and not isinstance(d[k], str)
            for k in ('player_id', 'recipient_id', 'opponent_id', 'previous_player_id')
        )
        or any(not isinstance(d.get(k, []), list) for k in RELATED)
        or len(d.get('first_time_shot', ())) > 1
        or (d['player_id'] is None and (d['recipient_id'] is None or 'previous_player_id' in d))
    ):
        raise ValueError('Invalid reviewed correction')
    if d.get('opponent_id' if d['success'] else 'recipient_id') is not None:
        raise ValueError('Incompatible pass outcome')
    if (
        (d.get('opponent_actions') and not d.get('opponent_id'))
        or ((d.get('receiver_actions') or d.get('first_time_shot')) and not d['recipient_id'])
        or (d.get('sender_actions') and not d['player_id'])
    ):
        raise ValueError('Missing player for linked action')


def ball_endpoints(result, artifacts, job, times, releases):
    """Project actual ball observations when a failed pass has no receiving player."""
    import polars as pl

    from aifootball.geometry.registration import frame_homographies

    from .pass_author_restart import review_pitch

    reference = review_pitch(result, job).require_homography()
    balls = (
        pl.read_parquet(artifacts / 'detections.parquet', columns=['frame_id', 'ts', 'cls', 'x1', 'x2', 'y2', 'conf'])
        .with_columns((pl.col('ts') * 1000).round().cast(pl.Int64).alias('ms'))
        .filter((pl.col('cls') == 'ball') & (pl.col('conf') >= 0.35) & pl.col('ms').is_in(list(times)))
    )
    if releases:
        people = pl.read_parquet(artifacts / 'tracks.parquet', columns=['frame_id', 'track_id', 'x1', 'x2', 'y1', 'y2'])
        people = people.filter(pl.col('frame_id').is_in(balls['frame_id'].to_list()))
    transforms = frame_homographies(
        pl.read_parquet(artifacts / 'registration.parquet').filter(
            pl.col('frame_id').is_in(balls['frame_id'].to_list())
        )
    )
    pitch = result.report['pitch']
    points = {}
    for ms, frame, u, v in balls.select('ms', 'frame_id', (pl.col('x1') + pl.col('x2')) / 2, 'y2').iter_rows():
        if frame not in transforms:
            continue
        if ms in releases:
            boxes = people.filter((pl.col('frame_id') == frame) & (pl.col('track_id') == releases[ms]))
            if boxes.height != 1:
                continue
            left, right, top, bottom = boxes.select('x1', 'x2', 'y1', 'y2').row(0)
            if not (abs(u - (left + right) / 2) <= (bottom - top) * 0.65 and abs(v - bottom) <= (bottom - top) * 0.45):
                continue
        x, y, w = reference @ transforms[frame] @ [u, v, 1]
        if not isfinite(w) or abs(w) < 1e-8:
            continue
        x, y = float(x / w), float(y / w)
        if ms in releases:
            # At a kick-in the bottom edge of the detected ball can straddle
            # the line. Never move a distant point back onto the pitch.
            if -0.10 <= x <= pitch['length_m'] + 0.10 and -0.10 <= y <= pitch['width_m'] + 0.10:
                x = min(max(x, 0.0), pitch['length_m'])
                y = min(max(y, 0.0), pitch['width_m'])
        if 0 <= x <= pitch['length_m'] and 0 <= y <= pitch['width_m']:
            if ms in points:
                raise ValueError('Ambiguous ball endpoint')
            points[ms] = [round(x, 3), round(y, 3)]
    if points.keys() != times:
        raise ValueError('Unobserved ball endpoint')
    return points


def _side(row, side, teams):
    if side != row['side']:
        row.update(
            side=side,
            team=teams[side],
            possession_id=None,
            sequence=None,
            direction={'left': 'right', 'right': 'left', 'unknown': 'unknown'}[row['direction']],
        )


def _tracks(row):
    return {row['track_id'], row['recipient_track_id'], row['opponent_track_id']} - {None}


def _phantom_continuation(row, linked):
    """The alleged interceptor never touched the ball. Only void their paired pass."""
    if len(linked) != 2 or row['success'] is not False:
        return False
    gain, outgoing = sorted(linked, key=lambda e: e['kind'] == 'pass')
    return (
        gain['kind'] in ('recovery', 'interception')
        and outgoing['kind'] == 'pass'
        and outgoing['success'] is True
        and gain['side'] == outgoing['side'] != row['side']
        and gain['track_id'] == outgoing['track_id'] == row['opponent_track_id']
        and row['opponent_track_id'] is not None
        and gain['opponent_track_id'] == row['track_id']
        and gain['start_ms'] == row['opponent_ms'] == row['end_ms']
        and gain['opponent_ms'] == row['start_ms']
        and gain['possession_id'] is not None
        and gain['possession_id'] == outgoing['possession_id']
        and gain['start_ms'] <= outgoing['start_ms'] <= gain['start_ms'] + 1500
        and not outgoing.get('shot_id')
    )


def remove_linked(row, by_id, d, points):
    """Only allow voiding named actions in the same local chain, never shots, saves or goals."""
    involved = _tracks(row) | ({points['track_id'], points['recipient_track_id']} - {None})
    start = min(row['start_ms'], points['start_ms'])
    end = max(row['end_ms'], points['end_ms'])
    pending = []
    for ref in d.get('remove', ()):
        r = by_id.get(ref)
        if (
            not r
            or r['skip']
            or r['period'] != row['period']
            or r is row
            or r['kind'] not in ('pass', 'turnover', 'recovery', 'interception', 'carry', 'duel', 'tackle')
            or r['end_ms'] < start - (2500 if r['kind'] == 'pass' else 4100)
            or r['start_ms'] > end + (4500 if r['kind'] == 'recovery' else 3000)
        ):
            raise ValueError('Unrelated cancellation')
        pending.append(r)
    if d['action'] == 'defer' and any(r['kind'] == 'pass' for r in pending) and not _phantom_continuation(row, pending):
        raise ValueError('Unrelated continuation of unresolved pass')
    # A spurious possession can contain several connected contacts, e.g.
    # recovery → carry → return. Verify connectivity independently of list order.
    while pending:
        connected = [r for r in pending if _tracks(r) & involved]
        if not connected:
            raise ValueError('Unrelated track in cancellation')
        for r in connected:
            involved.update(_tracks(r))
            pending.remove(r)
            r['skip'] = 'reviewed_no_pass' if r['kind'] == 'pass' else 'reviewed_no_change'


def _related(row, by_id, d):
    for key in ('sender_actions', 'receiver_actions', 'opponent_actions', 'first_time_shot'):
        for ref in d.get(key, ()):
            r = by_id.get(ref)
            if not r or r['skip'] or r['period'] != row['period'] or r is row:
                raise ValueError('Missing or unrelated action')
            yield key, r


def _first_time_shot(row, r, d):
    pts = d['measured']
    target, recipient, side = pts['recipient_track_id'], d['recipient_id'], d['side']
    # A shot attributed to the passer can actually be the receiver
    # striking first time. Use only a single unlinked attempt, with
    # no goal, save or other finish evidence to displace.
    if (
        not d['success']
        or r['kind'] != 'shot'
        or r['side'] != side
        or r['track_id'] != row['track_id']
        or r['possession_id']
        or r.get('evidence')
        or r.get('on_target') is not False
        or abs(r['start_ms'] - pts['end_ms']) > 750
    ):
        raise ValueError('Unrelated first time shot')
    chain = row['id']
    r.update(
        track_id=target,
        player_id=recipient,
        identity='reviewed_contact',
        possession_id=chain,
        start_ms=pts['end_ms'],
        end_ms=pts['end_ms'],
        start_xy=pts['end_xy'],
    )

    return chain


def _opponent_contact(r, d, teams):
    pts = d['measured']
    target, side = pts['recipient_track_id'], d['side']
    pid, opponent = d['player_id'], d.get('opponent_id')
    if (
        d['success']
        or target is None
        or r['kind'] not in ('recovery', 'interception')
        or r['track_id'] != target
        or abs(r['start_ms'] - pts['end_ms']) > 500
    ):
        raise ValueError('Unrelated opponent action')
    _side(r, 'away' if side == 'home' else 'home', teams)
    r.update(
        start_ms=pts['end_ms'],
        end_ms=pts['end_ms'],
        start_xy=pts['end_xy'],
        player_id=opponent,
        opponent_id=pid,
        opponent_track_id=pts['track_id'],
        opponent_ms=pts['start_ms'],
        identity='reviewed_contact',
    )


def _participant_contact(r, key, d, teams):
    pts = d['measured']
    target, side = pts['recipient_track_id'], d['side']
    pid, recipient, opponent = d['player_id'], d['recipient_id'], d.get('opponent_id')
    receive = key == 'receiver_actions'
    track = target if receive else pts['track_id']
    t = pts['end_ms'] if receive else pts['start_ms']
    delta = (r['start_ms'] if receive or r['kind'] != 'carry' else r['end_ms']) - t
    if (
        r['track_id'] != track
        or (receive and (not d['success'] or r['kind'] not in ('carry', 'shot')))
        or (not receive and r['kind'] not in ('carry', 'turnover', 'recovery', 'interception'))
        or (r['kind'] == 'turnover' and d['success'])
        or (r['kind'] == 'shot' and (side != r['side'] or not 0 <= delta <= 4000))
        or (r['kind'] != 'shot' and abs(delta) > 1800)
    ):
        raise ValueError('Unrelated action by pass participant')
    _side(r, side, teams)
    r.update(player_id=recipient if receive else pid, identity='reviewed_contact')
    if r['kind'] == 'carry' and r['start_ms'] < t < r['end_ms']:
        if receive:
            r.update(start_ms=t, start_xy=pts['end_xy'])
        else:
            r.update(end_ms=t, end_xy=pts['start_xy'])
    if r['kind'] == 'turnover':
        r.update(
            pts,
            recipient_track_id=None,
            opponent_id=opponent,
            opponent_track_id=target,
            opponent_ms=pts['end_ms'] if target is not None else None,
        )


def correct_pass(row, by_id, d, sides, teams):
    side = d['side']
    pid, recipient, opponent = d['player_id'], d['recipient_id'], d.get('opponent_id')
    pts = d['measured']
    target = pts['recipient_track_id']
    start = d.get('contacts', {}).get('start', [])
    if (
        len(start) == 3
        and start[2] == 'kick_in'
        and (
            row['start_xy'] is not None
            or not row['success']
            or row['side'] != side
            or row['recipient_track_id'] != target
            or row['recipient_id'] not in (None, recipient)
        )
    ):
        raise ValueError('Unrelated kick-in reception')
    if (
        side not in teams
        or any(p is not None and sides.get(p) != side for p in (pid, recipient))
        or (pid is not None and pid == recipient)
        or (opponent is not None and (opponent not in sides or sides[opponent] == side))
        or (target is None and (d['success'] or opponent is not None))
        or d.get('opponent_id' if d['success'] else 'recipient_id') is not None
    ):
        raise ValueError('Inconsistent reviewed participants')
    if (
        pts['track_id'] == target
        or row['period'] not in d.get('observed_periods', (row['period'],))
        or not 0 < pts['end_ms'] - pts['start_ms'] <= 5500
        or abs(pts['start_ms'] - row['start_ms']) > 2500
        or abs(pts['end_ms'] - row['end_ms']) > (4500 if target is None else 2500)
    ):
        raise ValueError('Unrelated pass measurements')

    # Only a verified, direct continuation can reuse a different possession.
    chain = row['possession_id'] if side == row['side'] and target == row['recipient_track_id'] else None
    remove_linked(row, by_id, d, pts)
    linked_shot = False
    for key, r in _related(row, by_id, d):
        if r['kind'] == 'shot':
            if linked_shot:
                raise ValueError('Multiple shots for one pass')
            linked_shot = True
        if key == 'first_time_shot':
            chain = _first_time_shot(row, r, d)
        elif key == 'opponent_actions':
            _opponent_contact(r, d, teams)
        else:
            _participant_contact(r, key, d, teams)
            if r['kind'] == 'shot':
                chain = r['possession_id']
    _side(row, side, teams)
    row.update(pts)
    row.update(
        player_id=pid,
        recipient_id=recipient,
        success=d['success'],
        identity='reviewed_pass',
        recipient_track_id=target if d['success'] else None,
        opponent_id=opponent,
        opponent_track_id=None if d['success'] else target,
        opponent_ms=pts['end_ms'] if not d['success'] and target is not None else None,
        possession_id=chain,
        sequence=None,
    )
