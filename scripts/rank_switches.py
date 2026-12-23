"""Rank changes in player identity on a local copy. No database or organizer writes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scripts.refine_teammates import read_patches

from aifootball.perception.switch_ranking import (
    candidate_features,
    compare_rankers,
    contact_models,
    corroborated_changes,
    court_features,
    local_contrast,
    select_changes,
    suggested_action,
    training_rows,
)
from aifootball.perception.teammate_switches import Switch, apply_splits


def features_for_game(rows, video, meta, state=None):
    with video.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != meta['source_sha256']:
            raise ValueError('Recording does not match detector input')
    width = meta['frame_width']
    patches = read_patches(video, rows.with_row_index('row').sort('ts', 'track_id'))
    features = candidate_features(rows, patches, frame_width=width)
    if features.is_empty():
        raise ValueError('No player transitions')
    if state is None:
        return features
    local = local_contrast(rows, patches, features, frame_width=width)
    court = court_features(rows, state, features)
    return features.hstack(court).with_columns(pl.Series('a_local', local))


def proposals(rows, features, scores, *, limit, minimum, neighbours=None, prior=None):
    """Rank without access to manual labels, then protect all existing boundaries."""
    i = features['row'].to_numpy()
    keys = ['track_id', 'frame_id', 'ts']
    if not rows[i].select(keys).equals(features.select(keys)):
        raise ValueError('Ranking belongs to different observations')
    if not 0 < minimum <= 1:
        raise ValueError('Expected minimum score in (0, 1]')
    boundaries = rows.filter(pl.col('split_reason').is_not_null())
    blocked = boundaries.filter(pl.col('split_reason') != 'manual').select('track_id', 'ts').rows()
    if prior is not None:
        blocked = [(x['track_id'], x['ts']) for x in prior]
    if neighbours is None:
        indices = select_changes(features, scores, limit=limit, blocked=blocked, minimum=minimum)
        selected = [(j, 'single', float(scores[j])) for j in indices]
    else:
        selected = corroborated_changes(features, scores, neighbours, limit=limit, minimum=minimum, blocked=blocked)
    reserved = boundaries.select('track_id', 'ts').rows()
    result = []
    for j, channel, score in selected:
        f = features.row(j, named=True)
        track, frame, ts = (f[k] for k in keys)
        team = rows['review_team'][int(i[j])]
        if team not in ('A', 'B') or any(tid == track and abs(time - ts) <= 1 for tid, time in reserved):
            continue
        result.append(dict(track_id=track, frame_id=frame, ts=ts, team=team, score=score, channel=channel))
    return result


def plan(rows, features, queue):
    """Treat adjacent proposals and all existing segment boundaries as fragment limits."""
    keys = {(x['track_id'], x['frame_id']): x for x in queue}
    if len(keys) != len(queue):
        raise ValueError('Duplicate proposals')
    wanted = list({k[0] for k in keys})
    info = {
        (f['track_id'], f['frame_id']): f
        for f in features.filter(pl.col('track_id').is_in(wanted)).iter_rows(named=True)
        if (f['track_id'], f['frame_id']) in keys
    }
    if set(info) != set(keys):
        raise ValueError('Unknown proposal')
    actions = {}
    protected = rows.filter(pl.col('split_reason').is_not_null()).select('track_id', 'ts').rows()
    subset = rows.filter(pl.col('track_id').is_in(wanted)).sort('track_id', 'ts')
    for seg in subset.partition_by(['track_id', 'segment_id']):
        track = seg['track_id'][0]
        frames = seg['frame_id'].to_list()
        cuts = [j for j, frame in enumerate(frames) if (track, frame) in keys]
        bounds = [0, *cuts, len(frames)]
        for k, pos in enumerate(cuts, 1):
            key = (track, frames[pos])
            a, b = bounds[k - 1], bounds[k + 1]
            action = suggested_action(info[key], pos - a, b - pos)
            mask = frames[a:pos] if action == 'mask_start' else frames[pos:b] if action == 'mask_end' else []
            if mask:
                times = seg.filter(pl.col('frame_id').is_in(mask))['ts']
                if any(tid == track and abs(t - ts) <= 1 for tid, t in protected for ts in times):
                    action, mask = 'hold', []
            actions[key] = dict(keys[key], action=action, mask_frames=mask)
    return [actions[key] for key in keys]


def draft(rows, actions):
    """Only add internal splits and a quality flag. Keep the source observations and draft IDs."""
    mask = {(x['track_id'], f) for x in actions for f in x['mask_frames']}
    changes = [
        Switch(x['track_id'], x['frame_id'], x['team'], 'ranked_contact') for x in actions if x['action'] == 'split'
    ]
    out = apply_splits(rows, changes)
    if out['segment_id'].n_unique() != rows['segment_id'].n_unique() + len(changes):
        raise ValueError('Conflict with an existing boundary')
    if 'exclude_from_identity' in rows.columns:
        raise ValueError('Expected the original input, not a previous draft')
    flags = np.fromiter((k in mask for k in rows.select('track_id', 'frame_id').iter_rows()), dtype=bool)
    if flags.sum() != len(mask):
        raise ValueError('Invalid masked frames')
    return out.with_columns(pl.Series('exclude_from_identity', flags))


def identity_tracks(rows):
    """Provide one trajectory per segment for downstream identity scoring on a copy."""
    if 'source_track_id' in rows.columns:
        raise ValueError('Already segmented for identity scoring')
    return (
        rows.filter(~pl.col('exclude_from_identity'))
        .rename({'track_id': 'source_track_id'})
        .with_columns(pl.col('segment_id').alias('track_id'))
    )


def load_training(paths, sha):
    parts = []
    seen = {sha}
    for path in paths:
        df = pl.read_parquet(path)
        key = df['source_sha256'].unique().item()
        if not key or key in seen:
            raise ValueError('Duplicate recording or training on the evaluation match')
        seen.add(key)
        parts.append(df.drop('source_sha256'))
    return pl.concat(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('tracks', 'video', 'meta', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--examples', type=Path, help='JSON list of known switches in this training match only')
    mode.add_argument('--train', type=Path, nargs='+', help='Calibration parquet files from other matches')
    parser.add_argument(
        '--state', type=Path, help='Projected state for creating training folds or comparing all models'
    )
    parser.add_argument(
        '--prior',
        type=Path,
        help='Previous automatic candidates before manual protection, with source_sha256 and proposals',
    )
    parser.add_argument('--draft', type=Path, help='New local Parquet with conservative changes and an exclusion flag')
    parser.add_argument(
        '--identity', type=Path, help='Optional local copy grouped by segment with unreliable tails removed'
    )
    parser.add_argument('--limit', type=int, default=15, help='Maximum per channel before filtering')
    parser.add_argument('--minimum', type=float, default=0.8, help='Minimum contact model score')
    parser.add_argument(
        '--method', choices=['dual', 'consensus', 'gated', 'mix', 'trees', 'boost', 'neighbours'], default='dual'
    )
    args = parser.parse_args()
    full = args.examples is not None or args.method != 'dual'
    if full and not args.state:
        parser.error('Pass --state for calibration and comparisons')
    if args.examples and (args.prior or args.draft):
        parser.error('Use --prior and --draft only when predicting')
    if args.identity and not args.draft:
        parser.error('Use --identity together with --draft')
    outputs = [p.resolve() for p in (args.output, args.draft, args.identity) if p]
    if len(set(outputs)) != len(outputs):
        parser.error('Use distinct output paths')
    for path in outputs:
        if path.exists():
            raise FileExistsError(path)
    meta = json.loads(args.meta.read_text())
    if args.draft and not 24.9 <= meta.get('target_fps', 0) <= 30.1:
        parser.error('Draft export requires 25–30 Hz tracking. Use the JSON queue alone on other recordings.')
    sha = meta['source_sha256']
    rows = pl.read_parquet(args.tracks)
    prior = None
    if args.prior:
        doc = json.loads(args.prior.read_text())
        if doc['source_sha256'] != sha:
            raise ValueError('Prior candidates belong to a different recording')
        prior = doc['proposals']
    if args.train:
        train = load_training(args.train, sha)
    features = features_for_game(rows, args.video, meta, pl.read_parquet(args.state) if full else None)
    if args.examples:
        samples = training_rows(features, json.loads(args.examples.read_text()), background=7500)
        if not (samples['target_weight'] > 0).any():
            raise ValueError('No matching training examples')
        with args.output.open('xb') as f:
            samples.with_columns(pl.lit(sha).alias('source_sha256')).write_parquet(f)
        return
    if args.method == 'dual':
        scores, neighbours = contact_models(train, features)
    else:
        scores, neighbours = compare_rankers(train, features)[args.method], None
    result = proposals(
        rows, features, scores, limit=args.limit, minimum=args.minimum, neighbours=neighbours, prior=prior
    )
    actions = plan(rows, features, result)
    if args.draft:
        out = draft(rows, actions)
        with args.draft.open('xb') as file:
            out.write_parquet(file)
        if args.identity:
            with args.identity.open('xb') as file:
                identity_tracks(out).write_parquet(file)
    with args.output.open('x') as file:
        json.dump(
            dict(source_sha256=sha, method=args.method, minimum=args.minimum, limit=args.limit, proposals=actions),
            file,
            indent=2,
        )


if __name__ == '__main__':
    main()
