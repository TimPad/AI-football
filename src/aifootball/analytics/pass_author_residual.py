"""Private diagnostics for passes still unsigned after applying the current review.

Neither a suggested identity nor an apparent stoppage is a ledger decision.
"""

import numpy as np

from . import pass_author_kit as kit
from . import pass_author_ranking as rank
from .pass_author_flight import observe
from .pass_author_lineup import conflict, lineups
from .pass_author_references import compare_tracks


def _result(state, reason, *, model=None, player_id=None, track_id=None, contact_ms=None, evidence=None):
    return dict(
        state=state,
        reason=reason,
        player_id=player_id,
        track_id=track_id,
        contact_ms=contact_ms,
        score=model['score'] if model else None,
        margin=model['margin'] if model else None,
        evidence=evidence,
    )


def _decide(row, *, model, hit, lineup, visual, bound, restart, original):
    def hold(reason):
        return _result('hold', reason, model=model)

    if not model['player_id'] or not model['agreement']:
        return hold('weak_rank')
    pid, tid = hit['player_id'], hit['tid']
    if hit['side'] != row['side'] or pid == row.get('recipient_id') or tid == row.get('recipient_track_id'):
        return hold('side_or_self')
    e = hit['evidence']
    flight, line = e['flight'], e['line']
    if not (
        flight
        and line
        and flight['alone'] >= 2
        and line['near'] >= 2
        and line['others'] < 2
        and abs(flight['t'] - line['t']) <= 300
    ):
        return hold('no_clear_launch')
    when = row['start_ms'] + round((flight['t'] + line['t']) / 2)
    if restart:
        # A player disappearing over the sideline can return with a new track.
        # Require the same player at the original timestamp and a nearby binding.
        if abs(when - restart['release_ms']) > 250 or original['player_id'] != pid or not e['anchor']:
            return hold('broken_track')
        when = restart['release_ms']
    if when < 0 or when >= row['end_ms']:
        return hold('no_clear_launch')
    if e['conflict'] or conflict(bound, tid, when, pid):
        return hold('conflicting_tracks')
    if not row['success'] or not row.get('recipient_id'):
        return hold('no_confirmed_target')
    receiver = lineup.get(row.get('recipient_track_id'), {})
    votes = sum(receiver.get(k) == row['recipient_id'] for k in ('best', 'local', 'nn', 'joint'))
    if votes < 3:
        return hold('receiver_mismatch')
    prior, top = visual.get('prior', []), visual.get('top', [])
    # For similar kits, the three nearest independently reviewed tracks must
    # all agree. Never promote a shirt number into a player identifier.
    verified = (
        len(prior) == 3
        and all(a['player_id'] == pid and a['score'] >= 0.60 for a in prior)
        and pid in [player for _, player in top]
        and tid == row['track_id']
        and visual.get('samples', 0) >= 12
    )
    strong = top and top[0][1] == pid and top[0][0] >= 0.60 and all(e['kit']) and rank._strong(lineup[tid])
    if not verified and not strong:
        return hold('identity')
    reason = 'restart' if restart else 'reviewed_tracks' if verified else 'agreement'
    return _result(
        'suggest',
        reason,
        model=model,
        player_id=pid,
        track_id=tid,
        contact_ms=when,
        evidence=dict(
            flight=flight,
            line=line,
            receiver_votes=votes,
            anchor=e['anchor'],
            samples=visual['samples'],
            reviewed=prior if verified else [],
        ),
    )


def _windows(events, restarts):
    """Cover extended sideline pauses, selecting by measured release time, never by maximum score."""
    windows, selected = [], {}
    for row in events:
        key, start = row['id'], row['start_ms']
        length = row['end_ms'] - start
        offsets = [0]
        if length >= 1450:
            offsets.extend(range(500, length - 250, 500))
        release = restarts.get(key, {}).get('release_ms', start)
        chosen = min(offsets, key=lambda dt: abs(start + dt - release))
        for dt in offsets:
            window = dict(row, id=(key, dt), start_ms=start + dt)
            windows.append(window)
            if dt == chosen:
                selected[key] = window
    return windows, selected


def _kits(events, windows, passes, tracks, bound, roster, gallery, video, models, cache):
    samples, features = gallery
    covered = {(r['id'], r['track_id'], r['start_ms']) for r in passes if not r.get('player_id')}
    missing = [r for r in events if (r['id'], r['track_id'], r['start_ms']) not in covered]
    if missing:
        seen = {(s.track, s.ts) for s in samples}
        extra = [
            s for s in kit._samples(tracks, missing, bound, roster) if (s.track, s.ts) not in seen and s.player is None
        ]
        if extra:
            lookup = cache.with_suffix('.off.npz') if cache else None
            features = np.vstack([features, kit._features(video, extra, models, lookup)])
            samples = samples + extra
    return kit._classify(samples, features, list(roster), windows)


def residual_proposals(
    events,
    *,
    passes,
    tracks,
    bound,
    roster,
    gallery,
    training,
    artifacts,
    video,
    models,
    cache,
    reviewed_tracks,
    restarts,
    repeats,
):
    """Return one review-only record per remaining pass, including incomplete map endpoints.

    'passes' and 'gallery' are the pre-review references. 'events' has the
    current receiver and side. Physical track IDs in reviewed_tracks refer to
    this match only. Use a separate cache stem from the ordinary ranking.
    """
    result = {}
    pending = []
    for row in events:
        key = row['id']
        restart = restarts.get(key)
        if key in repeats:
            result[key] = _result('hold', 'replay')
        elif restart and restart['flag'] == 'corner_setup':
            result[key] = _result('false', 'outside_then_still')
        elif not (row.get('start_xy') and row.get('end_xy')) and (not restart or restart['flag'] != 'kick_in'):
            result[key] = _result('hold', 'missing_endpoint')
        elif not gallery or not gallery[0] or len(roster) < 2 or training is None or not training.y.size:
            result[key] = _result('hold', 'missing_reference')
        else:
            pending.append(row)
        if restart and key in result:
            result[key]['restart'] = restart
    if not pending:
        return result

    windows, selected = _windows(pending, restarts)
    # Use all overlapping windows to populate the lineup, but only fit the
    # ball trajectory at the ledger start and the independently detected kick.
    _, extended = lineups(tracks, windows, bound, roster, gallery, video, models, cache)
    wanted = {w['id'] for w in selected.values()}
    windows = [w for w in windows if w['id'][1] == 0 or w['id'] in wanted]
    kits = _kits(pending, windows, passes, tracks, bound, roster, gallery, video, models, cache)
    positions = observe(tracks, artifacts, windows) if extended else {}
    candidates = []
    for row in windows:
        k = row['id']
        candidates.extend(
            rank._candidates(row, extended.get(k, {}), positions.get(k, {}), roster, kits.get(k, kit.Kit()), bound)
        )
    ranked = rank._score(candidates, training)
    models_by_window = {w['id']: rank._select(ranked.get(w['id'], []), w) for w in windows}
    comparisons = compare_tracks(
        pending,
        tracks,
        gallery,
        reviewed_tracks,
        video,
        models,
        cache.with_suffix('.whole.npz') if cache else None,
    )
    for key, row in selected.items():
        window = row['id']
        restart = restarts.get(key)
        items = ranked.get(window)
        result[key] = _decide(
            row,
            model=models_by_window[window],
            hit=items[0] if items else None,
            lineup=extended.get(window, {}),
            visual=comparisons.get(key, {}),
            bound=bound,
            restart=restart,
            original=models_by_window[key, 0],
        )
        if restart:
            result[key]['restart'] = restart
    return result
