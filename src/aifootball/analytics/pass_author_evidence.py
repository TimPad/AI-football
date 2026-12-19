"""Direct ball observations, half boundaries and broadcast replays for pass proposals."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import dist

import numpy as np
import polars as pl


@dataclass(frozen=True)
class Evidence:
    contacts: int
    unopposed: bool
    reached: bool
    joint: bool
    ball_gap_ms: float
    track_gap_ms: float


def _gap(ticks, lo, hi):
    return float(np.diff(np.r_[lo, ticks[(ticks >= lo) & (ticks <= hi)], hi]).max())


def _kickoffs(events, periods, pitch, observed):
    """Only queue a continuous centre restart immediately before the annotated half."""
    result = set()
    for part in periods:
        if part['key'] not in ('h1', 'h2') or not part['spans']:
            continue
        start = round(part['spans'][0][0] * 1000)
        period = int(part['key'][-1])
        seq = [r for r in events if r['period'] == period and 0 < start - r['start_ms'] <= 5000]
        if not seq or dist(seq[0]['start_xy'], (pitch['length_m'] / 2, pitch['width_m'] / 2)) > 1:
            continue
        prev = None
        for row in seq:
            if not row['success'] or row['side'] != seq[0]['side']:
                break
            if prev and (
                prev.get('recipient_track_id') != row['track_id']
                or not 0 <= row['start_ms'] - prev['end_ms'] <= 1500
                or dist(row['start_xy'], prev['end_xy']) > 2
            ):
                break
            times = observed.get(row['track_id'])
            if times is None or _gap(times, row['start_ms'], start + 100) > 120:
                break
            result.add(row['id'])
            prev = row
    return result


def _contacts(tracks, balls):
    # Normalise distances by the player's height to compare near and far sidelines.
    joined = tracks.filter(pl.col('y2') > pl.col('y1')).join(balls, on='ts')
    h = pl.col('y2') - pl.col('y1')
    dx = ((pl.col('x1') + pl.col('x2')) / 2 - pl.col('u')) / h
    dy = (pl.col('y2') - pl.col('v')) / h
    joined = joined.with_columns((dx**2 + dy**2).sqrt().alias('dist'))
    distance = pl.col('dist')
    close = joined.filter((distance <= 0.48) & (distance - distance.min().over('ts', 'u', 'v') <= 0.055))
    contacts = defaultdict(set)
    for ts, tid in close.select('ts', 'track_id').iter_rows():
        contacts[round(ts * 1000)].add(tid)
    return contacts


def collect_evidence(tracks, events, periods, pitch, artifacts):
    balls = (
        pl.read_parquet(artifacts / 'detections.parquet', columns=['ts', 'cls', 'x1', 'y1', 'x2', 'y2', 'conf'])
        .filter((pl.col('cls') == 'ball') & (pl.col('conf') >= 0.15))
        .select(
            'ts', ((pl.col('x1') + pl.col('x2')) * 0.5).alias('u'), ((pl.col('y1') + pl.col('y2')) * 0.5).alias('v')
        )
    )
    contacts = _contacts(tracks, balls)
    ticks = np.rint(tracks['ts'].unique().sort().to_numpy() * 1000)
    ball_ticks = np.rint(balls['ts'].unique().sort().to_numpy() * 1000)
    observed = {
        tid: np.array(ts) * 1000 for tid, ts in tracks.group_by('track_id').agg(pl.col('ts').sort()).iter_rows()
    }
    kickoffs = _kickoffs(events, periods, pitch, observed)

    def evidence(row):
        start, end = row['start_ms'], row['end_ms']
        tid, receiver = row['track_id'], row.get('recipient_track_id')
        before = Counter(i for ms, ids in contacts.items() if start - 600 <= ms <= start for i in ids)
        after = sum(tid in ids for ms, ids in contacts.items() if start < ms <= start + 200)
        own = before.pop(tid, 0)
        reached = any(receiver in ids for ms, ids in contacts.items() if end - 200 <= ms <= end + 450)
        joint = np.intersect1d(observed.get(tid, ()), observed.get(receiver, ()))
        return Evidence(
            contacts=own + after,
            unopposed=own >= 3 and own > max(before.values(), default=0),
            reached=reached,
            joint=bool(((joint >= start - 400) & (joint <= end + 400)).any()),
            ball_gap_ms=_gap(ball_ticks, start, end),
            track_gap_ms=_gap(ticks, start - 200, end + 200),
        )

    return {row['id']: evidence(row) for row in events}, kickoffs


def replays(events, video, artifacts, venues):
    """Check all supplied badge variants in a wider window than the original registration."""
    badges = [(v.replay_badge, v.replay_badge_xy) for v in venues if v.replay_badge is not None and v.replay_badge_xy]
    if not badges:
        return set()
    import cv2

    from aifootball.geometry.registration import REPLAY_SCORE
    from aifootball.perception.frames import FrameReader

    def hit(gray, badge, xy):
        x, y = xy
        h, w = badge.shape
        area = gray[max(y - 64, 0) : y + h + 64, max(x - 64, 0) : x + w + 64]
        if area.shape[0] < h or area.shape[1] < w:
            return False
        return cv2.matchTemplate(area, badge, cv2.TM_CCOEFF_NORMED).max() >= REPLAY_SCORE

    ticks = pl.read_parquet(artifacts / 'registration.parquet', columns=['ts'])['ts'].sort().to_numpy()
    if not len(ticks):
        raise ValueError('Нет временных меток для поиска повторов')
    result = set()
    with FrameReader(video) as reader:
        for row in events:
            times = np.arange(row['start_ms'] - 500, row['end_ms'] + 501, 200) / 1000
            samples = sorted({ticks[np.argmin(abs(ticks - t))] for t in times})
            hits = 0
            for ts in samples:
                frame = reader.read(ts)
                if frame is None:
                    raise ValueError(f'Нет кадра для проверки повтора в {ts} с')
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if any(hit(gray, badge, xy) for badge, xy in badges):
                    hits += 1
                if hits >= 2:
                    result.add(row['id'])
                    break
    return result
