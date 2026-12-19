"""Private, experimental action stream. Legacy pass totals and the official protocol stay separate."""

from aifootball.analytics.events import owner_runs
from aifootball.analytics.interceptions import TOUCH_AFTER_S, TOUCH_BEFORE_S


def _ms(t):
    return round(t * 1000)


def _point(xy, length, width):
    if not xy or None in xy or not (0 <= xy[0] <= length and 0 <= xy[1] <= width):
        return None
    return [round(float(c), 3) for c in xy]


def period_ledger(period, owners, players, events, touches, track_ids, attack, length, width, stops, replays):
    """Continue a possession only across an observed, uninterrupted pass to the next control run."""

    def overlaps(a, b, windows):
        return any(start <= b and end >= a for start, end in windows)

    passes = {
        (e['track_id'], e['recipient_track_id'], e['start_s'], e['end_s'])
        for e in events
        if e['kind'] == 'pass' and e['success']
    }
    excluded = [*stops, *replays]
    starts, ends = {}, {}
    previous = None
    phase = None
    for i, run in enumerate(owner_runs(owners, players), 1):
        a, b, tid = run['ts_start'], run['ts_end'], run['track_id']
        if tid not in track_ids or overlaps(a, b, excluded):
            previous = None
            continue
        if not (
            previous
            and previous['team'] == run['team']
            and (previous['track_id'], tid, previous['ts_end'], a) in passes
            and not overlaps(previous['ts_end'], a, excluded)
        ):
            phase = i
        starts[tid, _ms(a)] = ends[tid, _ms(b)] = phase
        previous = run

    def row(e):
        tid = e['track_id']
        a = e['start_s']
        b = e.get('end_s', a)
        kind = e['kind']
        team = e['team']
        direction = ('left' if attack[team] == 0 else 'right') if attack and team in attack else 'unknown'
        # A shot can itself trigger the stoppage classifier, so do not discard it here.
        blocked = overlaps(a, b, replays) or (kind not in ('shot', 'shot_block', 'save') and overlaps(a, b, stops))
        seq = (
            starts if kind in ('carry', 'recovery', 'save', 'shot_block') or kind == 'duel' and e['success'] else ends
        ).get((tid, _ms(a)))
        target = e.get('recipient_track_id')
        if kind == 'pass' and e['success'] and starts.get((target, _ms(b))) != seq:
            seq = None
        return dict(
            period=period,
            kind=kind,
            team=team,
            track_id=int(tid),
            start_ms=_ms(a),
            end_ms=_ms(b),
            start_xy=_point(e.get('start_xy'), length, width),
            end_xy=_point(e.get('end_xy'), length, width),
            direction=direction,
            sequence=seq,
            recipient_track_id=target if target in track_ids else None,
            opponent_track_id=None,
            opponent_ms=None,
            success=e.get('success'),
            on_target=e.get('on_target'),
            confidence=round(float(e['confidence']), 3),
            excluded=blocked,
        )

    rows = [row(e) for e in events if e['track_id'] in track_ids and e['team'] in ('A', 'B')]
    recoveries = [e for e in events if e['kind'] == 'recovery']
    by_start = {(e['track_id'], _ms(e['start_s'])): e for e in recoveries}
    by_end = {(e['opponent_track_id'], _ms(e['opponent_s'])): e for e in recoveries}
    for r in rows:
        key = r['track_id'], r['start_ms']
        if r['kind'] == 'recovery' or r['kind'] == 'duel' and r['success']:
            hit = by_start.get(key)
            if hit and hit['opponent_track_id'] in track_ids:
                r.update(opponent_track_id=hit['opponent_track_id'], opponent_ms=_ms(hit['opponent_s']))
        elif r['kind'] in ('pass', 'duel', 'turnover') and not r['success']:
            hit = by_end.get(key)
            if hit and hit['track_id'] in track_ids and (r['kind'] != 'pass' or _ms(hit['start_s']) == r['end_ms']):
                r.update(opponent_track_id=hit['track_id'], opponent_ms=_ms(hit['start_s']))
    # Keep touch evidence separate from recovery. The scoring adapter resolves competing events.
    for touch in touches:
        matches = [
            e
            for e in recoveries
            if e['track_id'] == touch['track_id']
            and e['opponent_track_id'] == touch['opponent_track_id']
            and -TOUCH_BEFORE_S - 0.001 <= touch['start_s'] - e['start_s'] <= TOUCH_AFTER_S + 0.001
        ]
        if len(matches) == 1:
            hit = matches[0]
            r = row(hit)
            r.update(
                kind='interception',
                opponent_track_id=hit['opponent_track_id'],
                opponent_ms=_ms(hit['opponent_s']),
                confidence=None,
            )
            rows.append(r)
    return sorted(rows, key=lambda r: (r['start_ms'], r['kind']))
