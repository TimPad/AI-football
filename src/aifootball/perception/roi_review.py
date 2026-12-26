"""Read-only motion evidence for contact review. Frame IDs belong to the observations, not the decoder."""

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import av
import cv2
import numpy as np
import polars as pl

from aifootball.perception.keyframe_roi import PlayerROI

_EPS = 0.00055
_COLUMNS = ['ts', 'frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2']


def _match(prediction, rows):
    """Compare against all boxes. Do not resolve an overlap by ID or input order."""
    if prediction is None or not len(rows):
        return None
    box = np.asarray(prediction)
    candidates = rows[:, 3:7]
    lo = np.maximum(box[:2], candidates[:, :2])
    hi = np.minimum(box[2:], candidates[:, 2:])
    common = np.prod((hi - lo).clip(0), axis=1)
    union = np.prod(box[2:] - box[:2]) + np.prod(candidates[:, 2:] - candidates[:, :2], axis=1) - common
    scores = common / np.maximum(union, 1)
    best = int(np.argmax(scores))
    if scores[best] < 0.30 or (len(scores) > 1 and scores[best] - np.partition(scores, -2)[-2] < 0.10):
        return None
    return int(rows[best, 2])


def _frames(video, start, end):
    stream = video.streams.video[0]
    offset = float((stream.start_time or 0) * stream.time_base)
    video.seek(max(0, int((start + offset - 0.1) / stream.time_base)), stream=stream)
    for frame in video.decode(stream):
        ts = frame.time - offset
        if ts < start - _EPS:
            continue
        if ts > end + _EPS:
            break
        yield ts, cv2.resize(frame.to_ndarray(format='bgr24'), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


@dataclass
class _Window:
    result: dict
    seed: np.ndarray
    at: float
    end: float
    tracker: PlayerROI | None = None
    keyframes: list[dict] = field(default_factory=list)
    votes: list[int | None] = field(default_factory=list)
    frames: int = 0

    @property
    def start(self):
        return float(self.seed[0])

    def advance(self, ts, image, sample, interval):
        if self.tracker is None:
            if abs(ts - self.start) > _EPS:
                raise ValueError('Seed time does not match the video')
            self.tracker = PlayerROI(image, self.seed[3:7] * 0.5, interval=interval)
            return
        self.frames += 1
        step = self.tracker.update(image, sample[:, 3:7] * 0.5)
        if step.reason:
            self.keyframes.append(
                dict(
                    ts=ts,
                    reason=step.reason,
                    updated=step.committed,
                    support=step.support,
                    displacement_px=[2 * v for v in step.motion] if step.motion is not None else None,
                )
            )
        if len(sample) and sample[0, 0] >= self.at + 0.12 - 1e-6:
            prediction = np.asarray(step.box) * 2 if step.box is not None else None
            self.votes.append(_match(prediction, sample))

    def finish(self):
        self.tracker = None  # release the last frame even if more windows follow
        leaders = Counter(v for v in self.votes if v is not None).most_common(1)
        winner, count = leaders[0] if leaders else (None, 0)
        if count < 3 or count * 2 <= len(self.votes):
            winner = None
        self.result.update(
            start=self.start,
            end=self.end,
            frames=self.frames,
            keyframes=self.keyframes,
            observations=len(self.votes),
            support=count,
            continuation=winner,
            status='review' if winner is not None else 'uncertain',
        )


def _trace(video, rows, windows, interval):
    """Decode each overlapping span once, advancing all active players at the same timestamp."""
    stamps = rows[:, 0]
    pending = deque(sorted(windows, key=lambda window: window.start))
    while pending:
        start, end = pending[0].start, pending[0].end
        waiting = deque()
        while pending and pending[0].start <= end:
            window = pending.popleft()
            waiting.append(window)
            end = max(end, window.end)
        index = np.searchsorted(stamps, start)
        active = []
        for ts, image in _frames(video, start, end):
            sample = rows[:0]
            if index < len(stamps) and stamps[index] <= ts + _EPS:
                if stamps[index] < ts - _EPS:
                    raise ValueError('Observation timestamps do not match the video')
                hi = np.searchsorted(stamps, stamps[index], side='right')
                sample = rows[index:hi]
                index = hi
            while waiting and waiting[0].start <= ts + _EPS:
                active.append(waiting.popleft())
            for window in active:
                window.advance(ts, image, sample, interval)
                if ts >= window.end - _EPS:
                    window.finish()
            active = [w for w in active if w.tracker is not None]
        if waiting or active or (index < len(stamps) and stamps[index] <= end):
            raise ValueError('Observation timestamps do not match the video')


def review(
    video: Path,
    tracks: pl.DataFrame,
    requests: list[tuple[int, int]],
    *,
    interval: int = 8,
    protected: tuple[tuple[int, int], ...] = (),
) -> list[dict]:
    """Collect evidence around (contact frame, source track) pairs without changing assignments."""
    if type(interval) is not int or interval < 1:
        raise ValueError('Expected a positive keyframe interval')
    if not requests:
        return []
    data = tracks.select(_COLUMNS).sort('ts', 'track_id').to_numpy()
    stamps = data[:, 0]
    if not np.isfinite(data).all() or np.any(data[:, 5:7] <= data[:, 3:5]):
        raise ValueError('Invalid tracking observations')
    clock = {}
    frames = [f for f, _ in requests] + [f for f, _ in protected]
    for frame, ts in tracks.select('frame_id', 'ts').filter(pl.col('frame_id').is_in(frames)).unique().iter_rows():
        if frame in clock:
            raise ValueError('Inconsistent contact time')
        clock[frame] = ts
    for frame in frames:
        if frame not in clock:
            raise ValueError(f'No observations for contact frame {frame}')
    locks = [(clock[f], source) for f, source in protected]
    result = []
    windows = []
    for frame, source in requests:
        event = dict(frame=frame, source=source, continuation=None)
        result.append(event)
        at = clock[frame]
        if any(source == target and abs(t - at) <= 1.05 for t, target in locks):
            event['status'] = 'protected'
            continue
        lo, hi = np.searchsorted(stamps, [at - 1.0, at + 1.05 + 1e-6])
        rows = data[lo:hi]
        before = rows[(rows[:, 2] == source) & (rows[:, 0] <= at - 0.16 + 1e-6)]
        if not len(before) or rows[-1, 0] < at + 0.12:
            event['status'] = 'missing_window'
            continue
        seed = before[np.argmin(abs(before[:, 0] - at + 0.5))]
        if np.count_nonzero(before[:, 0] == seed[0]) != 1 or min(seed[5:7] - seed[3:5]) < 12:
            event['status'] = 'invalid_seed'
            continue
        windows.append(_Window(event, seed, at, float(rows[-1, 0])))
    if windows:
        with av.open(str(video)) as container:
            container.streams.video[0].thread_count = 2
            _trace(container, data, windows, interval)
    for window in windows:
        winner = window.result['continuation']
        if any(winner == target and abs(t - window.at) <= 1.05 for t, target in locks):
            window.result.update(status='protected', continuation=None)
    return result
