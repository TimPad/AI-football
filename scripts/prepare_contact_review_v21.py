"""Stage V21 on top of a verified V20 review, with independent clips and verdicts."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import cv2
import polars as pl
from sqlalchemy.orm import Session

from aifootball.service.analysis.contact_review import ContactEpisode, ContactReport, fingerprint, folder, load, results
from aifootball.service.analysis.review_frames import review_folder
from aifootball.service.analysis.routes import scoped_run
from aifootball.service.config import Settings
from aifootball.service.db import make_engine

if __package__:
    from .prepare_contact_review import COLUMNS, render, review_track
else:
    from prepare_contact_review import COLUMNS, render, review_track


def additions(data, original: ContactReport):
    """Match every inherited episode exactly before reusing its evidence and verdict."""
    rows = data['decisions']
    expected = {e.key: e for e in original.episodes}
    if (
        data['version'] != 'V21'
        or len(expected) != len(original.episodes)
        or Counter(z['team'] for z in rows) != Counter(original.windows)
        or sum(z['control']['status'] != 'review' for z in rows) != original.protected
    ):
        raise ValueError('Different version or contact set')
    seen = set()
    fresh = []
    for row in rows:
        base = row['control']
        key = f'{base["frame"]}-{base["source"]}'
        if key in seen:
            raise ValueError('Duplicate contact')
        seen.add(key)
        item = row['review']
        if item or base['previous'] is not None:
            e = expected.pop(key, None)
            if (
                not e
                or row['extra']
                or base['status'] != 'review'
                or e.team != row['team']
                or e.at != row['at']
                or e.source != base['source']
                or e.candidate != (item['candidate'] if item else base['previous'])
                or e.kind != (item['kind'] if item else 'previous')
                or e.support != (item['support'] if item else [])
            ):
                raise ValueError('V20 episode changed')
        elif row['extra']:
            if (
                base['status'] != 'review'
                or base['suggestion']
                or row['extra']['kind'] not in ('late', 'before_return')
            ):
                raise ValueError('Invalid or protected contact')
            fresh.append((base['frame'], base['source'], row['at'], row['team'], row['extra']))
    if expected:
        raise ValueError('Not all V20 episodes were retained')
    for check in data['outages']['checks']:
        if check['status'] == 'review':
            fresh.append((check['frame'], check['source'], check['before'], check['team'], dict(check, kind='outage')))
    return fresh


def prepare(run, video, tracks, archive, data, old, out):
    original, _ = load(old, run)
    episodes = original.episodes.copy()
    fragments = run.tracks['tracks']
    keys = {e.key for e in episodes}
    for frame, src, at, team, item in additions(data, original):
        key = f'{frame}-{src}'
        dst = item['candidate']
        support = item['support']
        if key in keys or src == dst or len(set(support)) < 2:
            raise ValueError('Duplicate or empty cue')
        keys.add(key)
        rows = tracks.filter(pl.col('track_id').is_in([src, dst]), (pl.col('ts') - at).abs() <= 3.1).sort('ts')
        coords = ['track_id', 'ts', 'x1', 'y1', 'x2', 'y2']
        if (
            rows.join(archive.select(coords), on=coords, how='anti').height
            or rows.unique(['track_id', 'frame_id']).height != rows.height
            or rows.filter(pl.col('track_id') == src, pl.col('frame_id') == frame)['ts'].item() != at
        ):
            raise ValueError('Clip coordinates or timestamps differ from this run')
        source = review_track(fragments, src, at)
        targets = rows.filter(pl.col('track_id') == dst, pl.col('frame_id').is_in(support))
        if (
            targets['frame_id'].to_list() != support
            or abs(targets['ts'][0] - at - item['start']) > 0.00055
            or abs(targets['ts'][-1] - at - item['end']) > 0.00055
        ):
            raise ValueError('Missing or inconsistent evidence')
        parts = [review_track(fragments, dst, ts) for ts in targets['ts']]
        source_times = rows.filter(
            pl.col('track_id') == src, pl.col('ts').is_between(min(at, targets['ts'][0]), max(at, targets['ts'][-1]))
        )['ts']
        if (
            source['team'] != team
            or any(p['team'] != team or p['track_id'] != parts[0]['track_id'] for p in parts)
            or any(review_track(fragments, src, t)['track_id'] != source['track_id'] for t in source_times)
        ):
            raise ValueError('Cannot cross sides or manual boundaries')
        focus_frame = item['flow']['focus'] if item['kind'] == 'outage' else support[len(support) // 2]
        if focus_frame not in support:
            raise ValueError('Focus outside evidence')
        event = dict(frame=frame, source=src, suggestion=item)
        fps, focus = render(video, rows, out / f'{key}.mp4', event, at, focus_frame)
        episodes.append(
            ContactEpisode(
                key=key,
                team=team,
                at=at,
                source=src,
                candidate=dst,
                source_review=source['track_id'],
                candidate_review=parts[0]['track_id'],
                kind=item['kind'],
                support=support,
                focus=focus,
                fps=fps,
            )
        )
    for e in original.episodes:
        shutil.copyfile(old / f'{e.key}.mp4', out / f'{e.key}.mp4')
    report = ContactReport(
        fingerprint=fingerprint(run, 'v21'), windows=original.windows, protected=original.protected, episodes=episodes
    )
    (out / 'report.json').write_text(report.model_dump_json(indent=2), encoding='utf-8')
    return report


def install(run, old, out, dest):
    """Called under the same row lock as voting. Inherit the latest votes exactly once."""
    if dest.exists():
        raise FileExistsError('Review already installed. No files replaced.')
    original, state = load(old, run)
    report, _ = load(out, run, version='v21')
    if report.episodes[: len(original.episodes)] != original.episodes or not set(state['items']).issubset(
        {e.key for e in original.episodes}
    ):
        raise ValueError('V20 evidence or votes changed')
    results(original, state)
    if (old / 'verdicts.json').exists():
        shutil.copyfile(old / 'verdicts.json', out / 'verdicts.json')
    out.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--match', type=UUID, required=True)
    parser.add_argument('--run', type=UUID, required=True)
    for name in ('video', 'tracks', 'results'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument(
        '--install', action='store_true', help='Install alongside V20 without replacing existing reviews'
    )
    args = parser.parse_args()
    settings = Settings()
    root = settings.attachment_root
    old = folder(root, args.match, args.run)
    dest = folder(root, args.match, args.run, 'v21')
    if dest.exists() or not (old / 'report.json').is_file():
        parser.error('Expected an existing V20 review and an empty V21 slot')
    engine = make_engine(settings.database_url)
    with Session(engine) as db:
        run = scoped_run(db, args.match, args.run)
        db.expunge(run)
    if run.identity_workflow == 'team' or not run.side_map_verified:
        parser.error('Expected an organizer run with verified sides')
    with args.video.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != run.manifest['source_video']['sha256']:
            parser.error('Source video does not match this run')
    tracks = pl.read_parquet(args.tracks, columns=COLUMNS)
    archive = pl.read_parquet(
        review_folder(root, run.storage_key) / 'tracks.parquet', columns=['track_id', 'ts', 'x1', 'y1', 'x2', 'y2']
    )
    data = json.loads(args.results.read_text(encoding='utf-8'))
    cv2.setNumThreads(1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        report = prepare(run, args.video, tracks, archive, data, old, Path(tmp))
        if args.install:
            with Session(engine) as db:
                current = scoped_run(db, args.match, args.run, lock=True)
                install(current, old, Path(tmp), dest)
        print(report.model_dump_json(indent=2))


if __name__ == '__main__':
    main()
