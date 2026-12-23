"""Timestamp-aligned evidence for the organizer. Never infer identity from overlapping time ranges."""

from dataclasses import dataclass

OVERLAP = 0.3


@dataclass
class Geometry:
    separate: dict[tuple[int, int], dict]
    overlaps: list[dict]
    contacts: frozenset[tuple[int, int]] = frozenset()


def geometry(path, tracks, groups):
    """Match within each group. Respect the exact half-open intervals of manual splits."""
    import polars as pl

    windows = [
        (track.get('split_from') or i, i, start, end, groups[i])
        for i, track in tracks.items()
        if groups.get(i)
        for start, end in track['intervals']
    ]
    if not windows:
        return Geometry({}, [])
    spans = pl.DataFrame(
        windows,
        schema={'track_id': pl.Int64, 'tid': pl.Int64, 'start': pl.Float64, 'end': pl.Float64, 'who': pl.String},
        orient='row',
    )
    rows = (
        pl.scan_parquet(path)
        .select(pl.col('track_id').cast(pl.Int64), 'ts', 'x1', 'y1', 'x2', 'y2')
        .join(spans.lazy(), on='track_id')
        .filter(
            pl.col('ts').is_between(pl.col('start'), pl.col('end'), closed='left'),
            pl.all_horizontal([pl.col(k).is_finite() for k in ('x1', 'y1', 'x2', 'y2')]),
            pl.col('x2') - pl.col('x1') >= 2,
            pl.col('y2') - pl.col('y1') >= 2,
        )
        .drop('start', 'end', 'track_id')
        .collect()
    )

    def separate(axis):
        a, b, c, d = (pl.col(axis + s) for s in ('1', '2', '1_b', '2_b'))
        return (a + b - c - d).abs() > 1.1 * (b - a + d - c)

    pair = ['tid', 'tid_b']

    def common(axis):
        return (pl.min_horizontal(axis + '2', axis + '2_b') - pl.max_horizontal(axis + '1', axis + '1_b')).clip(
            lower_bound=0
        )

    area = (pl.col('x2') - pl.col('x1')) * (pl.col('y2') - pl.col('y1'))
    rows = rows.with_columns(area.alias('area'))
    inter = common('x') * common('y')
    # A perspective overlap often encloses a second player's torso or legs.
    # Require consistent height and vertical centre in the very same frames.
    h1 = pl.col('y2') - pl.col('y1')
    h2 = pl.col('y2_b') - pl.col('y1_b')
    aligned = ((pl.col('y1') + pl.col('y2') - pl.col('y1_b') - pl.col('y2_b')).abs() <= 0.1 * (h1 + h2)) & (
        pl.min_horizontal(h1, h2) >= 0.8 * pl.max_horizontal(h1, h2)
    )
    pairs = (
        rows.join(rows, on=['who', 'ts'], suffix='_b')
        .filter(pl.col('tid') < pl.col('tid_b'))
        .select(
            *pair,
            'ts',
            aligned.alias('aligned'),
            (separate('x') | separate('y')).alias('apart'),
            (inter / (pl.col('area') + pl.col('area_b') - inter)).alias('iou'),
        )
    )

    def windows_for(mask, gap, *, frames=5, duration=OVERLAP):
        return (
            pairs.filter(mask)
            .group_by(*pair, 'ts')
            .agg(pl.col('iou').max())
            .sort(*pair, 'ts')
            .with_columns((pl.col('ts').diff().over(pair).fill_null(1) > gap).cum_sum().alias('segment'))
            .group_by(*pair, 'segment')
            .agg(
                pl.col('ts').min().alias('start'),
                pl.col('ts').max().alias('end'),
                pl.len().alias('frames'),
                pl.col('iou').median(),
            )
            .with_columns((pl.col('end') - pl.col('start')).alias('duration'))
            .filter(pl.col('frames') >= frames, pl.col('duration') > duration + 1e-6)
            .sort(['duration', 'start', *pair], descending=[True, False, False, False])
            .unique(subset=pair, keep='first', maintain_order=True)
            .select(*pair, 'start', 'end', 'frames', 'iou')
            .iter_rows()
        )

    apart = {
        (i, j): dict(team=tracks[i]['team'], track_ids=[i, j], start=a, end=b, frames=k)
        for i, j, a, b, k, _ in windows_for(pl.col('apart'), 0.15)
    }
    # Two boxes following the same body can briefly flicker. A sustained
    # separation elsewhere vetoes the duplicate hypothesis entirely.
    overlaps = [
        dict(team=tracks[i]['team'], track_ids=[i, j], start=a, end=b, frames=k, iou=round(v, 4))
        for i, j, a, b, k, v in windows_for((pl.col('iou') >= 0.50) & pl.col('aligned'), 0.200001)
        if (i, j) not in apart
    ]
    # Players can exchange boxes during a brief encounter and later be far
    # apart. Their separation alone cannot disambiguate the complete tracks.
    contacts = frozenset(
        (i, j) for i, j, *_ in windows_for(pl.col('iou') >= 0.30, 0.15, frames=3, duration=0.10) if (i, j) in apart
    )
    return Geometry(apart, overlaps, contacts)


def team_geometry(path, tracks, owners):
    return geometry(path, tracks, {i: t['team'] for i, t in tracks.items() if i not in owners or owners[i]})
