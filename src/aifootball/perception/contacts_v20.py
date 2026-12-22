"""Read-only, time-bounded extensions to existing proposals. No match/track-specific exceptions."""

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
import polars as pl

from aifootball.perception.contact_appearance import appearance, arrivals, colour_run, sample


class Candidate(TypedDict):
    track_id: int
    role: str
    leader: bool
    sam: float
    sam_gap: float
    rev: float


@dataclass(frozen=True)
class Contact:
    """A directional contact, with all track IDs local to one match."""

    frame: int
    source: int
    role: str
    status: str
    previous: int | None
    candidates: list[Candidate]
    context: tuple[int, ...] = ()

    def __post_init__(self):
        if self.status not in ('manual', 'link', 'review'):
            raise ValueError(f'Unknown contact status: {self.status}')
        ids = {self.source}
        for c in self.candidates:
            if c['track_id'] in ids:
                raise ValueError('Duplicate candidate or self match')
            ids.add(c['track_id'])
            if type(c['leader']) is not bool or not c['role']:
                raise ValueError('Invalid mask leader or role')
            if not (0 <= c['sam'] <= 1 and -1 <= c['sam_gap'] <= 1 and 0 <= c['rev'] <= 1):
                raise ValueError('Invalid mask scores')
        if not self.role or any(type(i) is not int for i in [*ids, self.frame, *self.context]):
            raise ValueError('Invalid source role, track or frame')
        if self.previous is not None and type(self.previous) is not int:
            raise ValueError('Expected previous track ID or null')


@dataclass(frozen=True)
class Suggestion:
    kind: str
    start: float
    end: float


def propose(
    z: dict, mask: Candidate, arrivals: list[tuple[int, float]], *, extended: bool = False
) -> Suggestion | None:
    """Apply the frozen thresholds to one eligible pair."""
    w = z['w']
    c = z['colour']

    def strong(x):
        return mask['leader'] and mask['sam'] >= x and mask['sam_gap'] > 0.04

    pair = z['npre'] >= 4 and z['ndpre'] >= 4
    # Short hand-off followed by an immediate local tracker reset.
    if (
        pair
        and strong(0.5)
        and mask['rev'] >= 0.75
        and z['closest'] < 0.35
        and 0 <= z['s_end'] < z['d_end'] < 1
        and arrivals
        and min(d for _, d in arrivals) <= 0.4
        and c['strength'] >= 25
        and c['frames'] >= 2
        and c['score'] >= 0.12
        and w[1]['swap'] >= 0.4
        and w[1]['both']
        and w[1]['new'] >= 0.5
    ):
        return Suggestion('short', c['start'], z['d_end'])
    # Two independently visible kits re-emerge in opposite boxes after a long overlap.
    late = w[4:6]
    if (
        pair
        and z['closest'] <= 0.32
        and w[0]['both']
        and w[0]['swap'] < -0.20
        and min(r['both'] for r in late) >= 3
        and min(r['swap'] for r in late) >= 0.30
        and min(r['second'] for r in late) >= 0.65
        and min(r['new'] for r in late) >= 0.65
        and min(r['new'] - r['old'] for r in late) > 0.10
        and (strong(0.5) or min(r['new'] for r in late) > 0.75)
    ):
        start = max(0.8, c['start']) if c['frames'] >= 3 and c['strength'] >= 25 else 0.8
        end = min(1.6, z['s_end'], z['d_end'])
        if start < end:
            return Suggestion('delayed', start, end)
    # Optional extension for tracking pairs that separate later than the scoring window.
    if (
        extended
        and pair
        and z['closest'] < 0.35
        and c['frames'] >= 4
        and 1.0 < c['start'] < 1.4
        and c['strength'] >= 35
        and c['score'] >= 0.30
        and c['duration'] >= 0.30
        and (strong(0.55) or (mask['sam'] >= 0.50 and min(r['swap'] for r in w[6:8]) >= 0.65))
        and all(r['both'] >= 4 and r['swap'] >= 0.45 for r in w[6:8])
    ):
        return Suggestion('after', c['start'], c['end'])
    # A new track starts as a previously lost track reappears on the other player.
    if (
        z['nearly'] >= 5
        and z['ds'] <= 1
        and -0.2 <= z['d_start'] <= 0.15
        and z['closest'] < 0.85
        and w[1]['both'] >= 3
        and z['d_end'] > 0.6
        and strong(0.60)
        and z['retnew'] >= 0.43
        and z['retnew'] - z['retbad'] >= 0.10
    ):
        return Suggestion('gap', max(0.0, z['d_start']), min(0.85, z['d_end']))
    # Keep a reversible swap short and ensure the original kit comes back.
    if (
        pair
        and strong(0.55)
        and mask['rev'] >= 0.6
        and z['closest'] <= 0.30
        and c['frames'] >= 3
        and c['duration'] >= 0.10
        and c['continuous'] >= 0.75
        and c['sampled'] >= 5
        and c['end'] < 1.0
        and max(c['reset'], c['recovery']) >= 0.45
        and c['strength'] >= 25
        and c['score'] >= 0.20
        and (w[0]['swap'] > 0.50 or c['recovery'] > 0.7)
    ):
        return Suggestion('temporary', c['start'], c['end'])
    return None


def choose(candidates):
    if len(candidates) != 1:
        return None
    return candidates[0]


def eligible_candidates(event: Contact, centre: float, locks: list[tuple[int, float]]) -> list[Candidate]:
    """Protect both ends of a proposed exchange and retain every previous decision."""
    if event.status != 'review' or event.previous is not None or event.role == 'referee':
        return []
    protected = {track for track, t in locks if abs(centre - t) <= 1.05}
    if event.source in protected:
        return []
    return [c for c in event.candidates if c['role'] == event.role and c['track_id'] not in protected]


def supported(suggestion: Suggestion, candidate: int, observations: np.ndarray) -> dict | None:
    """Snap to observed frames only, keeping the original precision of the offline timestamps."""
    times = [(round(float(t), 5), int(frame)) for t, frame in observations[observations[:, 2] == candidate, :2]]
    take = [(t, frame) for t, frame in times if suggestion.start - 0.00055 <= t <= suggestion.end + 0.00055]
    if len({frame for _, frame in take}) < 2:
        return None
    return dict(
        candidate=candidate,
        kind=suggestion.kind,
        start=round(take[0][0], 4),
        end=round(take[-1][0], 4),
        support=[frame for _, frame in take],
    )


def _review(cap, tracks, starts, event, centre, locks, extended):
    options = []
    ids = {event.source, *event.context, *(c['track_id'] for c in event.candidates)}
    eligible = eligible_candidates(event, centre, locks)
    if not eligible:
        return None
    obs, hist, patches = sample(cap, tracks, centre, ids)
    local = (
        tracks.filter(pl.col('ts') >= centre - 1.6, pl.col('ts') < centre + 3)
        .select('track_id', 'ts', 'x1', 'y1', 'x2', 'y2')
        .to_numpy()
    )
    for c in eligible:
        src, dst = event.source, c['track_id']
        if src not in obs[:, 2] or dst not in obs[:, 2]:
            continue
        profile = appearance(obs, hist, src, dst)
        profile['colour'] = colour_run(obs, patches, src, dst)
        result = propose(
            profile,
            c,
            arrivals(local, starts, src, dst),
            extended=extended,
        )
        if result is not None and (item := supported(result, dst, obs)) is not None:
            options.append(item)
    return choose(options)


def refine(video: Path, tracks: pl.DataFrame, contacts: list[Contact], *, extended: bool = False) -> list[dict]:
    """Return one decision per input window. Include all locks for both teams in this match."""
    tracks = tracks.sort('ts', 'track_id')
    centres = tracks.filter(pl.col('frame_id').is_in([c.frame for c in contacts])).select('frame_id', 'ts').unique()
    times = dict(centres.iter_rows())
    if len(times) != len(centres) or set(times) != {c.frame for c in contacts}:
        raise ValueError('Missing or inconsistent contact frame timestamps')
    locks = [(c.source, times[c.frame]) for c in contacts if c.status != 'review']
    starts = tracks.unique('track_id', keep='first').select('track_id', 'ts', 'x1', 'y1', 'x2', 'y2').to_numpy()
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
    try:
        if not cap.isOpened():
            raise OSError(f'Cannot open video: {video}')
        output = []
        for event in contacts:
            change = _review(cap, tracks, starts, event, times[event.frame], locks, extended)
            output.append(
                dict(
                    frame=event.frame,
                    source=event.source,
                    status=event.status,
                    previous=event.previous,
                    suggestion=change,
                )
            )
        return output
    finally:
        cap.release()
