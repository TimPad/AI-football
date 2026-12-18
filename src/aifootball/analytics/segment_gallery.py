"""Read-only helpers for the offline identity replay. IDs are local to a single match."""

from dataclasses import dataclass
from uuid import UUID

import numpy as np
import polars as pl

from aifootball.analytics.player_candidates import Fragment

BOX = ['frame_id', 'x1', 'y1', 'x2', 'y2']


def align_crops(
    labels: pl.DataFrame, original: pl.DataFrame, replay: pl.DataFrame, spans: pl.DataFrame
) -> pl.DataFrame:
    """Link only exact, unique observations. Never join different tracker runs by numeric ID."""
    if labels['key'].n_unique() != len(labels):
        raise ValueError('Duplicate crop key')
    old = original.select(pl.col('track_id').alias('origin'), 'ts', *BOX)
    old = old.filter(~pl.struct('origin', 'ts').is_duplicated())
    current = replay.filter(~pl.struct(*BOX).is_duplicated()).select(*BOX, 'part', pl.col('ts').alias('pts'))
    joined = (
        labels.with_columns(pl.col('key').str.split('_').list.first().cast(int).alias('origin'))
        .join(old, on=['origin', 'ts'], validate='m:1')
        .join(current, on=BOX, validate='m:1')
    )
    joined = joined.filter((pl.col('ts') - pl.col('pts')).abs() <= 0.001)
    linked = joined.join(spans.select('part', 'first', 'last', 'track_id', 'segment_id'), on='part').filter(
        pl.col('frame_id').is_between(pl.col('first'), pl.col('last'))
    )
    if linked['key'].n_unique() != len(linked) or linked.n_unique(['segment_id', 'frame_id']) != len(linked):
        raise ValueError('Ambiguous segment or repeated observation')
    return linked.select(*labels.columns, 'origin', 'part', 'track_id', 'segment_id', *BOX).sort('ts', 'key')


def review_crops(linked: pl.DataFrame, decisions: pl.DataFrame, roster: dict[UUID, str]) -> pl.DataFrame:
    """Apply a sparse reviewed overlay. A blank correction explicitly withholds the crop."""
    checks = ['key', 'frame_id', 'segment_id', 'before']
    rows = linked.rename({'player': 'before'})
    if decisions['key'].n_unique() != len(decisions) or decisions.join(rows, on=checks, how='anti').height:
        raise ValueError('Duplicate or stale review decision')
    if decisions['reason'].null_count() or decisions.filter(pl.col('reason') == '').height:
        raise ValueError('Missing review reason')
    out = (
        rows.join(decisions.select(*checks, 'after', 'reason'), on=checks, how='left', validate='1:1')
        .with_columns(
            pl.when(pl.col('reason').is_null())
            .then(pl.col('before'))
            .otherwise(pl.col('after').replace('', None))
            .alias('player')
        )
        .drop('after')
        .sort('ts', 'key')
    )
    for pid, team in (
        out.filter(pl.col('reason').is_not_null()).drop_nulls('player').select('player', 'team').unique().rows()
    ):
        if UUID(pid) not in roster or roster[UUID(pid)] != team:
            raise ValueError('Correction not in match team')
    return out


@dataclass(frozen=True)
class Example:
    fragment: Fragment
    player: UUID
    origin: int


def choose_examples(eligible: list[Example], roster: dict[UUID, str]) -> tuple[dict[int, UUID], dict[int, UUID]]:
    """Select two disjoint galleries with no shared source or simultaneous appearances."""
    if len({x.origin for x in eligible}) != len(eligible) or len({x.fragment.track_id for x in eligible}) != len(
        eligible
    ):
        raise ValueError('Repeated example source')
    first, last = {}, {}
    for pid, team in roster.items():
        pool = sorted(
            (
                x.fragment
                for x in eligible
                if x.player == pid and x.fragment.team == team and len(x.fragment.frames) >= 12
            ),
            key=lambda x: (x.start, x.track_id),
        )
        used = []
        for gallery, order in [(first, pool), (last, reversed(pool))]:
            count = 0
            for f in order:
                if not any(f.overlaps(g) for g in used):
                    gallery[f.track_id] = pid
                    used.append(f)
                    count += 1
                    if count == 3:
                        break
            if count != 3:
                raise ValueError(f'Not enough disjoint examples for {pid}')
    return first, last


def weakest_boundary(frames: np.ndarray, centre: np.ndarray) -> tuple[float, int]:
    """Minimum cosine between centred prefix and suffix. Index counts embedded crops, not frames."""
    if frames.ndim != 2 or centre.shape != (frames.shape[1],) or len(frames) < 2:
        raise ValueError('Need two or more embeddings and a matching centre')
    if not np.isfinite(frames).all() or not np.isfinite(centre).all():
        raise ValueError('Non-finite embedding')

    def unit(v):
        return v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-9)

    x = unit(unit(frames) - centre)
    left = unit(np.cumsum(x[:-1], axis=0))
    right = unit(np.cumsum(x[:0:-1], axis=0))[::-1]
    scores = (left * right).sum(1)
    j = int(scores.argmin())
    return float(scores[j]), j + 1
