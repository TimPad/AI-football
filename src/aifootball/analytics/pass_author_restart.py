"""Find stationary restarts in video even when the ledger lacks a pitch endpoint."""

from dataclasses import dataclass
from hashlib import sha256
from math import hypot

import numpy as np
import polars as pl

from .exchange import canonical, load_json
from .finishes import ball_points


@dataclass(frozen=True)
class _Pitch:
    length_m: float
    width_m: float
    matrix: np.ndarray

    def require_homography(self):
        return self.matrix


def review_pitch(result, job):
    """Use only the original camera transform for a measured correction."""
    if not job:
        raise ValueError('Ball endpoints require the original camera job')
    context = load_json(job.read_bytes(), 'camera job')['context']
    camera = context['camera']
    pitch = result.report['pitch']
    if (
        sha256(canonical(context)).hexdigest() != result.manifest['context_hash']
        or context['match_id'] != result.manifest['match_id']
        or camera['id'] != result.manifest['camera_profile_id']
        or camera['motion'] != 'ptz'
        or camera['calibration'] is not None
        or any(context.get('pitch', pitch)[k] != pitch[k] for k in ('length_m', 'width_m'))
    ):
        raise ValueError('Different or unsupported camera for pass measurements')
    matrix = np.asarray(camera['homography'], dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError('Invalid camera transform for pass measurements')
    return _Pitch(pitch['length_m'], pitch['width_m'], matrix)


def _resting_center(samples):
    if len(samples) < 6 or np.ptp(samples[:, 0]) < 250:
        return None
    center = np.median(samples[:, 1:3], axis=0)
    support = samples[np.linalg.norm(samples[:, 1:3] - center, axis=1) < 0.25]
    if len(support) < len(samples) * 0.8 or np.ptp(support[:, 0]) < 250:
        return None
    return center


def _departures(future, center, t, venue):
    """Fit the first roll into the court and extrapolate back to the stationary ball."""
    for j, p in enumerate(future):
        for r in future[j + 1 :]:
            if r[0] - p[0] < 180:
                continue
            velocity = (r[1:] - p[1:]) / (r[0] - p[0])
            speed = np.linalg.norm(velocity)
            if not 0.003 <= speed <= 0.028:
                continue
            release = p[0] + (center - p[1:]) @ velocity / speed**2
            if abs(release - t) > 110 or np.linalg.norm(p[1:] + velocity * (release - p[0]) - center) > 0.24:
                continue
            err = np.linalg.norm(future[:, 1:] - (future[:, 0, None] - p[0]) * velocity - p[1:], axis=1)
            ok = future[err < 0.16]
            if len(ok) < 6 or np.ptp(ok[:, 0]) < 240 or np.linalg.norm(ok[-1, 1:] - center) < 1.6:
                continue
            if 0 < ok[-1, 2] < venue.width_m and 0 < ok[-1, 1] < venue.length_m:
                yield len(ok), -np.median(err), int(round(release)), round(float(speed) * 1000, 2)


def _restart(points, start, end, venue):
    z = np.asarray([[round(r.t * 1000), r.u, r.v] for r in points]).reshape(-1, 3)
    times = z[:, 0]
    before = z[(times >= start - 250) & (times <= end + 60)]
    length, width = venue.length_m, venue.width_m
    outside = sum(1 for _, x, y in before if x < 0 or y < 0 or x > length or y > width)
    corner = _resting_center(z[(times >= end + 300) & (times <= end + 1350)])
    if (
        corner is not None
        and min(abs(corner[0]), abs(length - corner[0])) < 1.6
        and min(abs(corner[1]), abs(width - corner[1])) < 1.6
        and outside >= 5
        and outside >= 0.8 * len(before)
    ):
        return dict(flag='corner_setup', outside=outside, count=len(before), at=corner.tolist())

    best = None
    for t in before[:, 0]:
        if t < start - 180 or t > end - 250:
            continue
        past = z[(times <= t) & (times > t - 520)]
        center = _resting_center(past)
        if center is None or not 0 <= center[0] <= length or min(abs(center[1]), abs(center[1] - width)) > 0.5:
            continue
        future = z[(times > t) & (times <= min(end + 60, t + 570))]
        if len(future) < 6:
            continue
        for support, score, ms, speed in _departures(future, center, t, venue):
            if best is None or (support, score) > best[:2]:
                best = (
                    support,
                    score,
                    dict(
                        flag='kick_in',
                        stationary=len(past),
                        after=support,
                        release_ms=ms,
                        speed=speed,
                        observed=center.round(3).tolist(),
                        projected=[round(float(center[0]), 3), 0 if center[1] < width / 2 else width],
                    ),
                )
    return best[2] if best else dict(flag='unknown', count=len(before), outside=outside)


def _windows(events, artifacts, venue):
    balls = (
        pl.read_parquet(artifacts / 'detections.parquet', columns=['frame_id', 'ts', 'cls', 'x1', 'x2', 'y2', 'conf'])
        .filter((pl.col('cls') == 'ball') & (pl.col('conf') >= 0.35))
        .select('frame_id', 'ts', ((pl.col('x1') + pl.col('x2')) * 0.5).alias('x'), 'y2', 'conf')
    )
    registration = pl.read_parquet(artifacts / 'registration.parquet')
    for row in events:
        start, end = row['start_ms'], row['end_ms']
        window = balls.filter(pl.col('ts').is_between(start / 1000 - 1, end / 1000 + 2))
        frames = registration.filter(pl.col('frame_id').is_in(window['frame_id'].to_list()))
        strongest = (
            window.sort('conf', descending=True, maintain_order=True).unique(subset=['ts'], keep='first').sort('ts')
        )
        points = list(ball_points(strongest.iter_rows(), frames, venue, []))
        yield row, _restart(points, start, end, venue), points, window


def detect_restarts(events, artifacts, venue):
    """Private evidence only. A setup at the corner is a reason to check a false event."""
    missing = [e for e in events if not e.get('start_xy') or not e.get('end_xy')]
    if not missing or venue is None:
        return {}
    return {row['id']: info for row, info, _, _ in _windows(missing, artifacts, venue)}


def measure_kick_ins(result, artifacts, job, contacts):
    """Verify each reviewed kick-in against motion, the actual ball and one player at release."""
    venue = review_pitch(result, job)
    tracks = pl.read_parquet(artifacts / 'tracks.parquet', columns=['frame_id', 'track_id', 'x1', 'x2', 'y1', 'y2'])
    for row, info, points, window in _windows(contacts, artifacts, venue):
        ms = row['start_ms']
        if info['flag'] != 'kick_in' or abs(ms - info['release_ms']) > 80:
            raise ValueError('Unobserved kick-in release')
        # Actual contact may fall between samples. Require a registered frame
        # at the resting position just before departure, with no competing ball.
        near = [
            p
            for p in points
            if abs(p.t * 1000 - ms) <= 80 and hypot(p.u - info['observed'][0], p.v - info['observed'][1]) <= 0.25
        ]
        if not near:
            raise ValueError('Missing kick-in ball contact')
        p = min(near, key=lambda p: abs(p.t * 1000 - ms))
        ball = window.filter(pl.col('ts') == p.t)
        if ball.height != 1:
            raise ValueError('Ambiguous kick-in ball contact')
        h = pl.col('y2') - pl.col('y1')
        people = tracks.filter(
            (pl.col('frame_id') == ball['frame_id'][0])
            & ((p.x - (pl.col('x1') + pl.col('x2')) / 2).abs() <= h * 0.65)
            & ((p.y - pl.col('y2')).abs() <= h * 0.45)
        )
        if people['track_id'].to_list() != [row['track_id']]:
            raise ValueError('Missing or ambiguous kick-in author')
        row['start_xy'] = info['projected']
