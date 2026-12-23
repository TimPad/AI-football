"""Refine a derived, reviewed tracking table offline, keeping the organizer read-only."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import polars as pl

from aifootball.perception.contact_context import review_context
from aifootball.perception.deferred_switches import decide_contacts
from aifootball.perception.frames import FrameReader
from aifootball.perception.occlusion_switches import ranked_occlusions, review_occlusions
from aifootball.perception.sports_appearance import MODEL_SHA256, appearance_features
from aifootball.perception.switch_continuity import refine_continuity
from aifootball.perception.switch_discovery import discover_switches
from aifootball.perception.teammate_switches import appearance, apply_splits, find_switches, sample_indices


def get_features(tracks, indices, video, checkpoint, output):
    with checkpoint.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != MODEL_SHA256:
            raise ValueError('Unexpected Sports OSNet checkpoint')
    selected = tracks[indices].with_row_index('row')
    patches = read_patches(video, selected)
    with appearance_features(video, checkpoint, selected, len(selected), output) as vectors:
        return appearance(vectors, patches)


def read_patches(video, selected):
    """Read by increasing video time, scatter into the source row order."""
    patches = np.empty((len(selected), 32, 16, 3), np.uint8)
    with FrameReader(video) as reader:
        last = None
        for i, t, *box in selected.select('row', 'ts', 'x1', 'y1', 'x2', 'y2').iter_rows():
            if t != last:
                image = reader.read(t)
                if image is None:
                    raise ValueError(f'No frame at {t}')
                last = t
            l, top, r, b = map(round, box)
            if not (0 <= l < r <= image.shape[1] and 0 <= top < b <= image.shape[0]):
                raise ValueError(f'Invalid crop at {t}')
            patches[i] = cv2.resize(image[top:b, l:r], (16, 32))
    return patches


def write_results(tracks, indices, features, labels, frame_size, output):
    if not np.array_equal(indices, sample_indices(tracks)):
        raise ValueError('Features belong to another set of observations')
    changes = find_switches(tracks, indices, features, labels, frame_size=frame_size)
    return write_proposals(tracks, changes, len(indices), output)


def write_proposals(tracks, changes, samples, output):
    result = apply_splits(tracks, changes)
    preserved = [c for c in tracks.columns if c not in ('segment_id', 'split_reason', 'needs_review')]
    boundaries = tracks['split_reason'].is_not_null()
    if (
        not tracks.select(preserved).equals(result.select(preserved))
        or not result.filter(boundaries)['split_reason'].equals(tracks.filter(boundaries)['split_reason'])
        or result.select('segment_id', 'frame_id').is_duplicated().any()
        or result.group_by('segment_id').agg(pl.col('review_track_id').n_unique())['review_track_id'].max() != 1
    ):
        raise ValueError('Non-additive change to reviewed tracks')
    added = result.filter(~boundaries & result['split_reason'].is_not_null())
    if result['segment_id'].n_unique() != tracks['segment_id'].n_unique() + len(added):
        raise ValueError('Invalid segment count')
    result.write_parquet(output / 'automatic.parquet')
    applied = set(added.select('track_id', 'frame_id').iter_rows())
    records = [{**asdict(c), 'applied': (c.track_id, c.frame_id) in applied} for c in changes]
    (output / 'proposals.json').write_text(json.dumps(records, indent=2))
    return dict(observations=len(tracks), samples=samples, proposed=len(changes), added=len(added))


def run(
    tracks: Path,
    video: Path,
    meta: Path,
    checkpoint: Path | None,
    assignments: Path | None,
    output: Path,
    *,
    occlusions_only=False,
    deferred=False,
    discover=False,
    continuity=False,
    context=False,
):
    if context and not continuity:
        raise ValueError('Contact context requires --continuity')
    if continuity and not discover:
        raise ValueError('Continuity requires --discover')
    if discover and not deferred:
        raise ValueError('Discovery requires --deferred')
    if deferred and not occlusions_only:
        raise ValueError('Deferred review requires --occlusions-only')
    metadata = json.loads(meta.read_text())
    if not 24.9 <= metadata['target_fps'] <= 30.1:
        raise ValueError('Expected tracking at 25–30 Hz')
    with video.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != metadata['source_sha256']:
            raise ValueError('Recording does not match the detector input')
    rows = pl.read_parquet(tracks)
    if occlusions_only:
        if checkpoint is not None or assignments is not None:
            raise ValueError('Occlusion review does not take a checkpoint or assignments')
        if rows.is_empty():
            raise ValueError('No observations')
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
        patches = read_patches(video, rows.with_row_index('row').sort('ts', 'track_id'))
        size = (metadata['frame_width'], metadata['frame_height'])
        if deferred:
            ranked, rejected = ranked_occlusions(rows, patches, frame_size=size)
            changes, decisions = decide_contacts(rows, patches, ranked, rejected, frame_size=size)
            if discover:
                extra = discover_switches(rows, patches, ranked, frame_size=size)
                (output / 'discovered.json').write_text(json.dumps([asdict(c) for c in extra], indent=2))
                changes.extend(extra)
            (output / 'decisions.json').write_text(json.dumps([asdict(d) for d in decisions], indent=2))
            withheld = [replace(c, reason=d.evidence) for c, d in zip(ranked, decisions, strict=True) if not d.accepted]
        else:
            changes, withheld = review_occlusions(rows, patches, frame_size=size)
        if continuity:
            changes, transfers, withdrawn = refine_continuity(rows, changes, ranked, frame_size=size)
            audit = {'added': [asdict(c) for c in transfers], 'withdrawn': [asdict(c) for c in withdrawn]}
            (output / 'continuity.json').write_text(json.dumps(audit, indent=2))
            withheld.extend(withdrawn)
            if context:
                review = review_context(rows, patches, changes, ranked, frame_size=size)
                changes = review.accepted
                withheld.extend(review.withdrawn)
                withheld.extend(review.uncertain)
                (output / 'context.json').write_text(json.dumps(asdict(review), indent=2))
        (output / 'withheld.json').write_text(json.dumps([asdict(c) for c in withheld], indent=2))
        return write_proposals(rows, changes, len(rows), output) | {'withheld': len(withheld)}
    if checkpoint is None or assignments is None:
        raise ValueError('Expected checkpoint and assignments for teammate review')
    refs = json.loads(assignments.read_text())
    labels = {a['track_id']: a['player_id'] for a in refs if a.get('player_id')}
    if not set(labels) <= set(rows['review_track_id']):
        raise ValueError('Assignments outside this draft')
    indices = sample_indices(rows)
    if not len(indices):
        raise ValueError('No valid samples')
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    features = get_features(rows, indices, video, checkpoint, output)
    return write_results(rows, indices, features, labels, (metadata['frame_width'], metadata['frame_height']), output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--occlusions-only',
        action='store_true',
        help='Check a prior segmentation at detector rate, without assignments',
    )
    parser.add_argument(
        '--deferred', action='store_true', help='Reconsider contacts after separation, including asynchronous exchanges'
    )
    parser.add_argument(
        '--discover', action='store_true', help='Look for additional switches outside ranked occlusions'
    )
    parser.add_argument(
        '--continuity', action='store_true', help='Check gap continuity, copied tails and separation after a merged box'
    )
    parser.add_argument(
        '--context', action='store_true', help='Resolve merged detections and flag mixed tails for review'
    )
    for name in ('checkpoint', 'assignments'):
        parser.add_argument('--' + name, type=Path)
    for name in ('tracks', 'video', 'meta', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    print(run(**vars(parser.parse_args())))
