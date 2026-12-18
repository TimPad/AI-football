"""Replay a folder of per-match player observation caches into a new local directory."""

import argparse
from pathlib import Path

import polars as pl

from aifootball.perception.identity_switches import split_identity_switches
from aifootball.perception.stitch import stitch_tracks


def evaluate(file: Path, output: Path, gap: float) -> dict:
    match = file.stem
    raw = pl.read_parquet(file).with_columns(track_id=pl.col('part'))
    baseline = stitch_tracks(raw, max_gap_s=gap)
    split = split_identity_switches(baseline)
    cuts = split.filter(pl.col('split_reason').is_not_null()).sort('ts', 'part')
    if not split.select(baseline.columns).equals(baseline) or raw.height != split.height:
        raise ValueError(f'{match}: changed observations')
    if split.select('segment_id', 'frame_id').is_duplicated().any():
        raise ValueError(f'{match}: duplicate IDs in a frame')
    n_tracks = baseline['track_id'].n_unique()
    n_segments = split['segment_id'].n_unique()
    if n_segments != n_tracks + len(cuts):
        raise ValueError(f'{match}: inconsistent segment count')
    segments = (
        split.group_by('part', 'track_id', 'segment_id')
        .agg(
            first=pl.col('frame_id').min(),
            last=pl.col('frame_id').max(),
            start=pl.col('ts').min(),
            stop=pl.col('ts').max(),
            observations=pl.len(),
            reason=pl.col('split_reason').drop_nulls().first(),
        )
        .sort('track_id', 'first')
    )
    if segments.height != raw['part'].n_unique() + cuts.height or segments['observations'].sum() != raw.height:
        raise ValueError(f'{match}: incomplete lineage')
    segments.write_csv(output / f'{match}-segments.tsv', separator='\t')
    cuts.select('part', 'track_id', 'segment_id', 'frame_id', 'ts', 'split_reason').write_csv(
        output / f'{match}-cuts.tsv', separator='\t'
    )
    return dict(
        match=match,
        observations=raw.height,
        parts=raw['part'].n_unique(),
        baseline=n_tracks,
        changed=cuts['track_id'].n_unique(),
        cuts=cuts.height,
        segments=n_segments,
        first_ts=raw['ts'].min(),
        last_ts=raw['ts'].max(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gap', type=float, default=1.0)
    args = parser.parse_args()
    if len({file.stem for file in args.inputs}) != len(args.inputs):
        parser.error('Use a distinct file stem for each match')
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for file in args.inputs:
        rows.append(evaluate(file, args.output, args.gap))
        print(rows[-1], flush=True)
    pl.DataFrame(rows).write_csv(args.output / 'coverage.tsv', separator='\t')


if __name__ == '__main__':
    main()
