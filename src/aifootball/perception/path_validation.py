"""Final temporal and physical checks on the assembled trajectories."""

from collections import defaultdict

import polars as pl

from aifootball.state.project import project_identity_tracks as project_tracks
from aifootball.state.quality import audit_steps


def validate_paths(rows, venue, events):
    """Split at incompatible measured positions, preserving every raw observation.

    Projection sees only in-pitch observations, and smoothing changes endpoints.
    Recheck only affected paths when a cut creates a new endpoint.
    """
    next_id = int(rows['fragment_id'].max()) + 1
    pending = rows
    while not pending.is_empty():
        audit = audit_steps(project_tracks(pending, venue), venue.max_physical_speed)
        if audit.invalid:
            raise ValueError('Invalid projected path')
        if not audit.jumps:
            break
        cuts = defaultdict(dict)
        for jump in audit.jumps:
            cuts[jump['track_id']][jump['frame_id']] = jump
        affected = pl.col('track_id').is_in(list(cuts))
        rebuilt = []
        tails = {}
        removed = set()
        for (tid,), group in (
            pending.filter(affected).sort('track_id', 'frame_id').group_by('track_id', maintain_order=True)
        ):
            current = tid
            previous = None
            identities = []
            fragments = []
            reasons = []
            for frame, frag, reason in group.select('frame_id', 'fragment_id', 'split_reason').iter_rows():
                jump = cuts[tid].get(frame)
                if jump is not None:
                    left = fragments[-1]
                    if previous == frag:
                        tails[frag] = next_id
                        next_id += 1
                    else:
                        removed.add((previous, frag))
                    current = tails.get(frag, frag)
                    reason = 'path_speed'
                    events.append({**jump, 'from': left, 'to': current, 'reason': reason})
                identities.append(current)
                fragments.append(tails.get(frag, frag))
                reasons.append(reason)
                previous = frag
            rebuilt.append(
                group.with_columns(
                    track_id=pl.Series(identities, dtype=pl.Int32),
                    fragment_id=pl.Series(fragments, dtype=pl.Int32),
                    split_reason=pl.Series(reasons, dtype=pl.String),
                )
            )
        for event in events:
            if event['reason'] == 'path_speed':
                continue
            edge = event['from'], event['to']
            if edge in removed and event['reason'] == 'accepted':
                event['reason'] = 'path_rejected'
            if edge[0] in tails:
                event['from'] = tails[edge[0]]
        pending = pl.concat(rebuilt)
        rows = pl.concat([rows.filter(~affected), pending])
    if rows.select('track_id', 'frame_id').is_duplicated().any():
        raise ValueError('Simultaneous observations in identity path')
    return rows
