"""Refine player trajectories from a local recording and the original organizer package."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from aifootball.perception.kit_switches import read_kit_histograms, refine_segments


def match_observations(raw: pl.DataFrame, fragments: list[dict], index: list[dict]) -> pl.DataFrame:
    """Recover pre-stitch fragments and only the time ranges exported for review."""
    ids = raw.schema['track_id']
    frames = raw.schema['frame_id']
    source = (
        pl.DataFrame(fragments)
        .select(
            pl.col('track_id').cast(ids),
            pl.col('fragment_id').alias('part'),
            pl.col('first_frame', 'last_frame').cast(frames),
            'observations',
        )
        .sort('track_id', 'first_frame')
    )
    rows = raw.sort('track_id', 'frame_id').join_asof(
        source, by='track_id', left_on='frame_id', right_on='first_frame', check_sortedness=False
    )
    if (
        rows['part'].null_count()
        or (rows['frame_id'] > rows['last_frame']).any()
        or rows['part'].n_unique() != source.height
        or rows.filter(pl.len().over('part') != pl.col('observations')).height
    ):
        raise ValueError('Track source ranges do not match the observations')
    spans = pl.DataFrame(
        [(t['track_id'], start, end) for t in index for start, end in t['intervals']],
        schema={'track_id': ids, 'start': pl.Float64, 'end': pl.Float64},
        orient='row',
    ).sort('track_id', 'start')
    selected = rows.join_asof(spans, by='track_id', left_on='ts', right_on='start', check_sortedness=False).filter(
        pl.col('ts') < pl.col('end')
    )
    if selected['track_id'].n_unique() != len(index):
        raise ValueError('Expected original track-index.json for this recording')
    return selected.select(*raw.columns, 'part')


def reviewed_segments(
    result: pl.DataFrame,
    draft: list[dict],
    accepted: set[tuple[int, int]],
    *,
    adjusted: dict[tuple[int, int], int] | None = None,
) -> pl.DataFrame:
    """Overlay reviewed (source, frame) proposals on current organizer time ranges.

    review_track_id is a foreign key back to a snapshot, never a player UUID.
    Unchanged draft parts keep their IDs. Mark *both* sides of an additional
    split for review so that a parent label cannot silently apply to its children.
    """
    rows = result.with_row_index('_position').sort('track_id', 'ts')
    parents = rows['track_id'].to_numpy()
    times = rows['ts'].to_numpy()
    frames = rows['frame_id'].to_numpy()
    ids = np.full(len(rows), -1, dtype=np.int64)
    teams = {}
    for item in draft:
        key = item['track_id']
        source = item.get('split_from', key)
        if key in teams:
            raise ValueError('Duplicate draft track')
        teams[key] = item['team']
        lo, hi = np.searchsorted(parents, [source, source + 1])
        for a, b in item['intervals']:
            left, right = lo + np.searchsorted(times[lo:hi], [a, b])
            if a >= b or (ids[left:right] != -1).any():
                raise ValueError('Invalid draft ranges')
            ids[left:right] = key
    if (ids == -1).any() or set(np.unique(ids)) != set(teams):
        raise ValueError('Draft does not cover these observations')
    reasons = [None] * len(rows)
    boundaries = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    manual = boundaries[parents[boundaries] == parents[boundaries - 1]]
    for i in manual:
        reasons[i] = 'manual'
    pending = set(accepted)
    adjusted = adjusted or {}
    if not adjusted.keys() <= pending:
        raise ValueError('Only accepted proposals can be adjusted')
    affected = set()
    starts = []
    for i in np.flatnonzero(rows['split_reason'].is_not_null().to_numpy()):
        key = (int(parents[i]), int(frames[i]))
        if key not in pending:
            continue
        pending.remove(key)
        pos = i
        if key in adjusted:
            matches = np.flatnonzero((ids == ids[i]) & (frames == adjusted[key]) & (abs(times - times[i]) <= 0.5))
            if len(matches) != 1:
                raise ValueError('Adjustment outside the reviewed track or time window')
            pos = matches[0]
        if (
            (parents[manual] == parents[i])
            & (np.minimum(abs(times[manual] - times[i]), abs(times[manual] - times[pos])) <= 0.5)
        ).any():
            continue
        if not pos or ids[pos] != ids[pos - 1] or reasons[pos] is not None:
            raise ValueError('Invalid reviewed boundary')
        starts.append(pos)
        reasons[pos] = rows['split_reason'][int(i)]
        affected.add(int(ids[i]))
    if pending:
        raise ValueError('Review does not match automatic proposals')
    segment = ids.copy()
    first = 1 + max(max(teams), rows['part'].max(), int(parents.max()))
    segment[starts] = first + np.arange(len(starts))
    roots = np.zeros(len(rows), dtype=int)
    roots[boundaries] = boundaries
    roots[starts] = starts
    return (
        rows.with_columns(
            pl.Series('review_track_id', ids),
            pl.Series('segment_id', segment[np.maximum.accumulate(roots)]),
            pl.Series('split_reason', reasons, dtype=pl.String),
            pl.Series('needs_review', np.isin(ids, list(affected))),
        )
        .with_columns(review_team=pl.col('review_track_id').replace_strict(teams, return_dtype=pl.String))
        .sort('_position')
        .drop('_position')
    )


def refine(artifacts: Path, video: Path, package: Path, output: Path):
    meta = json.loads((artifacts / 'meta.json').read_text())
    if not 24.9 <= meta['target_fps'] <= 30.1:
        raise ValueError('Only validated for 25–30 observations per second')
    with video.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != meta['source_sha256']:
            raise ValueError('Recording does not match the original detector input')
    with zipfile.ZipFile(package) as archive:
        index = json.loads(archive.read('track-index.json'))['tracks']
    fragments = json.loads((artifacts / 'track-sources.json').read_text())['fragments']
    rows = match_observations(pl.read_parquet(artifacts / 'tracks.parquet'), fragments, index)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    hist = read_kit_histograms(video, rows)
    size = meta['frame_width'], meta['frame_height']
    result = refine_segments(rows, hist, frame_size=size)
    cuts = result.filter(pl.col('split_reason').is_not_null()).sort('ts', 'track_id')
    if (
        not result.select(rows.columns).equals(rows)
        or result.select('segment_id', 'frame_id').is_duplicated().any()
        or result['segment_id'].n_unique() != rows['track_id'].n_unique() + len(cuts)
    ):
        raise ValueError('Inconsistent derived trajectories')
    result.write_parquet(output / 'segments.parquet')
    cuts.select('track_id', 'part', 'segment_id', 'ts', 'frame_id', 'team', 'role', 'split_reason').write_csv(
        output / 'switches.csv'
    )
    return {'observations': len(rows), 'parents': len(index), 'boundaries': len(cuts)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('artifacts', 'video', 'package', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    print(refine(**vars(parser.parse_args())))
