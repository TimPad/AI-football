"""Translate scene timestamps (seconds since the first video PTS) exactly once."""

from fractions import Fraction

import av


def origin_ticks(stream):
    if stream.start_time is None:
        raise ValueError('Missing video stream start_time')
    return int(stream.start_time)


def target_ticks(seconds, base, origin):
    return origin + Fraction(str(seconds)) / base


def align(frames, targets):
    """Match ordered presentation timestamps, breaking true ties towards the earlier frame."""
    frames = iter(frames)
    previous = None
    upcoming = next(frames, None)
    last = None
    for target in targets:
        if last is not None and target < last:
            raise ValueError('Non-monotone scene times')
        last = target
        while upcoming is not None and upcoming.pts < target:
            previous = upcoming
            upcoming = next(frames, None)
            if upcoming is not None and upcoming.pts <= previous.pts:
                raise ValueError('Non-monotone video PTS')
        eligible = [v for v in (previous, upcoming) if v is not None]
        if not eligible:
            raise ValueError('No decodable frames')
        yield min(eligible, key=lambda v: abs(v.pts - target))


def matched(path, times):
    """Read both mappings from one video stream. The first is for the historical control only."""
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        stream.thread_count = 2
        origin = origin_ticks(stream)
        base = stream.time_base
        if (stream.width, stream.height) != (1920, 1080):
            raise ValueError('Unexpected source dimensions')
        requests = sorted(
            (target_ticks(t, base, off), i, slot) for i, t in enumerate(times) for slot, off in enumerate((0, origin))
        )
        src.seek(max(origin, int(requests[0][0] - Fraction(1, 4) / base)), stream=stream)
        pending = {}
        next_i = 0
        for (tick, i, slot), frame in zip(requests, align(src.decode(stream), (r[0] for r in requests)), strict=True):
            if frame.time_base != base or abs(frame.pts - tick) * base > Fraction(1, 10):
                raise ValueError('Missing source frame')
            pending[i, slot] = frame
            while (next_i, 0) in pending and (next_i, 1) in pending:
                yield origin, base, pending.pop((next_i, 0)), pending.pop((next_i, 1))
                next_i += 1
        if pending or next_i != len(times):
            raise ValueError('Truncated sequence')
