"""Find possible interceptions using direct views of the ball and a change of control."""

from bisect import bisect_left, bisect_right

import numpy as np
import polars as pl

CONTROL_WINDOW_S = 1.65
TOUCH_BEFORE_S = 0.22
TOUCH_AFTER_S = 0.46


def _foot_distance(pixel, box):
    x, y = pixel
    x1, y1, x2, y2 = box
    dx = max(0, abs(x - (x1 + x2) / 2) - 0.43 * (x2 - x1))
    return np.hypot(dx, y - y2) / max(8, y2 - y1)


def _near_body(pixel, box):
    x, y = pixel
    x1, y1, x2, y2 = box
    height = max(8, y2 - y1)
    dx = max(x1 - x, 0, x - x2)
    dy = max(y1 + 0.12 * height - y, 0, y - y2)
    return np.hypot(dx, dy) <= 0.13 * height


def _changes_motion(times, points, i, before, after):
    incoming = (points[i] - points[before]) / abs(times[i] - times[before])
    outgoing = (points[after] - points[i]) / abs(times[after] - times[i])
    speed, outgoing_speed = np.linalg.norm(incoming), np.linalg.norm(outgoing)
    if speed < 2.7:
        return False
    return outgoing_speed <= 0.58 * speed or incoming @ outgoing <= np.cos(np.pi / 6) * speed * outgoing_speed


def _motion_window(times, i):
    touch = times[i]
    before = bisect_left(times, touch - 0.27)
    after = bisect_right(times, touch + 0.27) - 1
    if touch - times[before] >= 0.045 and times[after] - touch >= 0.045:
        return before, after
    return None


def _sender_played(times, points, nearby):
    for i in nearby:
        for j in nearby:
            dt = times[i] - times[j]
            if dt >= 0.13 and np.linalg.norm(points[i] - points[j]) <= 3 * dt:
                return True
        if window := _motion_window(times, i):
            before, after = window
            # An angle change or acceleration at the sender also supports a first-time pass.
            if _changes_motion(times, points, i, before, after):
                return True
            if _changes_motion(times, points, i, after, before):
                return True
    return False


def _control_after(observations, touch, team):
    """A teammate can establish control after the defender redirects the pass."""
    nearby = [(t, side) for t, side in observations if 0.08 <= t - touch <= CONTROL_WINDOW_S and side is not None]
    own = [t for t, side in nearby if side == team]
    return (
        len(own) >= 5
        and own[-1] - own[0] >= 0.25
        and len(own) >= 0.60 * len(nearby)
        and not any(side != team and t - touch < 0.25 for t, side in nearby)
    )


def interception_candidates(ball, state, tracks, events, excluded=()):
    """Each record describes one opposing pass, from the previous owner to the first defensive touch."""
    changes = [e for e in events if e['kind'] == 'recovery']
    if not changes or ball.is_empty():
        return []
    observed = ball.filter(~pl.col('interpolated')).sort('ts')
    if observed.is_empty():
        return []
    times = observed['ts'].to_list()
    points = observed.select('x_m', 'y_m').to_numpy()
    pixels = observed.select('image_x', 'image_y').to_numpy()
    frames = observed['frame_id'].to_list()
    player_boxes = (
        state.filter(~pl.col('interpolated') & pl.col('team').is_in(['A', 'B']))
        .select('frame_id', 'track_id', 'team')
        .join(tracks.select('frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2'), on=['frame_id', 'track_id'])
        .filter(pl.col('frame_id').is_in(observed['frame_id'].implode()))
    )
    by_frame = {}
    for frame, track, team, *box in player_boxes.iter_rows():
        by_frame.setdefault(frame, {})[track] = (team, box)

    result = []
    for change in changes:
        track, opponent = change['track_id'], change['opponent_track_id']
        start, release = change['start_s'], change['opponent_s']
        first, last = start - TOUCH_BEFORE_S, start + TOUCH_AFTER_S
        if any(a <= last + CONTROL_WINDOW_S and b >= release for a, b in excluded):
            continue
        release_frames = range(bisect_left(times, release - 0.50), bisect_right(times, release + 0.12))
        outgoing = [
            j
            for j in release_frames
            if (sender := by_frame.get(frames[j], {}).get(opponent)) is not None
            and _foot_distance(pixels[j], sender[1]) <= 0.40
        ]
        if not _sender_played(times, points, outgoing):
            continue
        control = []
        for j in range(bisect_left(times, first + 0.08), bisect_right(times, last + CONTROL_WINDOW_S)):
            distance, side = min(
                ((_foot_distance(pixels[j], box), team) for team, box in by_frame.get(frames[j], {}).values()),
                default=(np.inf, None),
            )
            control.append((times[j], side if distance <= 0.42 else None))
        for i in range(bisect_left(times, first), bisect_right(times, last)):
            touch = times[i]
            receiver = by_frame.get(frames[i], {}).get(track)
            if receiver is None or not _near_body(pixels[i], receiver[1]):
                continue
            motion = _motion_window(times, i)
            if motion is None:
                continue
            # A pass must travel away from the previous player's feet before reaching the defender.
            sources = [
                j for j in outgoing if times[j] <= touch - 0.06 and np.linalg.norm(points[i] - points[j]) >= 1.25
            ]
            if not sources:
                continue
            before, after = motion
            if not _changes_motion(times, points, i, before, after) or not _control_after(
                control, touch, change['team']
            ):
                continue
            result.append(
                {
                    'team': change['team'],
                    'track_id': track,
                    'opponent_track_id': opponent,
                    'opponent_s': round(times[sources[-1]], 3),
                    'start_s': round(touch, 3),
                }
            )
            break
    # Ownership runs can point back to the same touch when a track briefly disappears.
    unique = {e['start_s']: e for e in reversed(result)}
    return [unique[time] for time in sorted(unique)]
