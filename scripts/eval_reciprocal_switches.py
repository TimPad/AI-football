"""Reproduce the two-person check from local tracking caches. Never update match artifacts."""

import argparse
from pathlib import Path

import polars as pl

from aifootball.perception.reciprocal_switches import split_reciprocal_switches
from aifootball.perception.stitch import stitch_tracks


def evaluate(file: Path, baseline: Path, output: Path, gap: float) -> dict:
    match = file.stem
    raw = pl.read_parquet(file).with_columns(track_id=pl.col('part'))
    stitched = stitch_tracks(raw, max_gap_s=gap)
    result, pairs = split_reciprocal_switches(stitched)
    if raw.height != result.height or not result.select(stitched.columns).equals(stitched):
        raise ValueError(f'{match}: observations changed')
    if result.select('segment_id', 'frame_id').is_duplicated().any():
        raise ValueError(f'{match}: multiple boxes per segment and frame')
    old = pl.read_csv(baseline / f'{match}-cuts.tsv', separator='\t')
    cuts = result.filter(pl.col('split_reason').is_not_null()).sort('ts', 'part').select(old.columns)
    if not cuts.filter(pl.col('split_reason') != 'reciprocal').equals(old):
        raise ValueError(f'{match}: previous boundaries differ from reference')
    additional = cuts.filter(pl.col('split_reason') == 'reciprocal')
    segments = (
        result.group_by('part', 'track_id', 'segment_id')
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
    if (
        segments['observations'].sum() != raw.height
        or segments.height != raw['part'].n_unique() + cuts.height
        or result['segment_id'].n_unique() != stitched['track_id'].n_unique() + cuts.height
    ):
        raise ValueError(f'{match}: inconsistent segments')
    # Removing just the new boundaries must reproduce every old segment.
    ancestor = (
        result.sort('track_id', 'ts')
        .with_columns(
            segment_id=pl.when(pl.col('split_reason') != 'reciprocal')
            .then(pl.col('segment_id'))
            .forward_fill()
            .over('track_id')
            .fill_null(pl.col('track_id'))
        )
        .group_by('part', 'track_id', 'segment_id')
        .agg(first=pl.col('frame_id').min(), last=pl.col('frame_id').max(), observations=pl.len())
        .sort('track_id', 'first')
    )
    prior = pl.read_csv(baseline / f'{match}-segments.tsv', separator='\t').select(ancestor.columns)
    if not ancestor.equals(prior):
        raise ValueError(f'{match}: could not recover previous segments')
    info = [
        dict(
            first=p.first.part,
            frame_a=p.first.frame,
            ts_a=p.first.ts,
            existing_a=p.first.existing,
            second=p.second.part,
            frame_b=p.second.frame,
            ts_b=p.second.ts,
            existing_b=p.second.existing,
            peak_ts=p.peak_ts,
            advantage=p.advantage,
        )
        for p in pairs
    ]
    pl.DataFrame(
        info,
        schema={
            'first': pl.Int64,
            'frame_a': pl.Int64,
            'ts_a': pl.Float64,
            'existing_a': pl.Boolean,
            'second': pl.Int64,
            'frame_b': pl.Int64,
            'ts_b': pl.Float64,
            'existing_b': pl.Boolean,
            'peak_ts': pl.Float64,
            'advantage': pl.Float64,
        },
    ).write_csv(output / f'{match}-pairs.tsv', separator='\t')
    segments.write_csv(output / f'{match}-segments.tsv', separator='\t')
    cuts.write_csv(output / f'{match}-cuts.tsv', separator='\t')
    known = [int(p.first.existing) + int(p.second.existing) for p in pairs]
    return dict(
        match=match,
        observations=raw.height,
        original_tracks=stitched['track_id'].n_unique(),
        old=old.height,
        both_new=known.count(0),
        one_new=known.count(1),
        both_old=known.count(2),
        added=additional.height,
        changed_parents=additional['track_id'].n_unique(),
        total=cuts.height,
        parents=cuts['track_id'].n_unique(),
        segments=result['segment_id'].n_unique(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gap', type=float, default=1.0)
    args = parser.parse_args()
    if len({file.stem for file in args.inputs}) != len(args.inputs):
        parser.error('Use a distinct file stem for each match')
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for file in args.inputs:
        rows.append(evaluate(file, args.baseline, args.output, args.gap))
        print(rows[-1], flush=True)
    pl.DataFrame(rows).write_csv(args.output / 'coverage.tsv', separator='\t')


if __name__ == '__main__':
    main()
