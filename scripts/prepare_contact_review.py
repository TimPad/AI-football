"""Run V20 on a single match and stage private, annotated clips for organizer review."""

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import cv2
import polars as pl
from sqlalchemy.orm import Session

from aifootball.perception.contacts_v20 import Contact, refine
from aifootball.perception.frames import frame_time
from aifootball.service.analysis.contact_review import ContactEpisode, ContactReport, fingerprint, folder
from aifootball.service.analysis.review_frames import review_folder
from aifootball.service.analysis.routes import scoped_run
from aifootball.service.config import Settings
from aifootball.service.db import make_engine

COLUMNS = ['track_id', 'frame_id', 'ts', 'x1', 'y1', 'x2', 'y2', 'conf']


def review_track(tracks, raw, timestamp):
    matches = [
        t
        for t in tracks
        if t.get('split_from', t['track_id']) == raw and any(a <= timestamp < b for a, b in t['intervals'])
    ]
    if len(matches) != 1:
        raise ValueError(f'No unique review fragment for {raw} at {timestamp}')
    return matches[0]


def draw(image, row, source, highlight):
    x1, y1, x2, y2 = (round(row[k]) for k in ('x1', 'y1', 'x2', 'y2'))
    color = (10, 223, 255) if source else (91, 255, 90) if highlight else (255, 223, 39)
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), 8)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 4)
    point = (max(0, min(image.shape[1] - 105, x1)), max(30, y1 - 9) if source else min(image.shape[0] - 10, y2 + 34))
    for c, th in [((0, 0, 0), 7), (color, 3)]:
        cv2.putText(image, str(row['track_id']), point, cv2.FONT_HERSHEY_SIMPLEX, 1, c, th, cv2.LINE_AA)


def render(video, rows, out, event, at, focus_frame):
    """Use exact detector timestamps. No invented boxes on missing detections."""
    support = set((event['suggestion'] or {}).get('support', []))
    by_time = defaultdict(list)
    for row in rows.iter_rows(named=True):
        by_time[round(row['ts'], 3)].append(row)
    cap = cv2.VideoCapture(str(video))
    try:
        fps = round(cap.get(cv2.CAP_PROP_FPS), 3)
        if not 1 <= fps <= 120:
            raise ValueError('Invalid video frame rate')
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, event['frame'] - round(6 * fps)))
        # At 50/60 Hz the detector often samples only every second frame. Keep that
        # exact phase (including real gaps), otherwise boxes blink at half speed.
        rate = fps
        half = rate > 40 and all(round((r['ts'] - at) * rate) % 2 == 0 for group in by_time.values() for r in group)
        if half:
            fps = round(rate / 2)
        focus = None
        count = 0
        args = [
            'ffmpeg',
            '-nostdin',
            '-v',
            'error',
            '-f',
            'rawvideo',
            '-pix_fmt',
            'bgr24',
            '-s',
            '960x540',
            '-r',
            str(fps),
            '-i',
            '-',
            '-an',
            '-c:v',
            'libx264',
            '-preset',
            'veryfast',
            '-threads',
            '3',
            '-crf',
            '18',
            '-g',
            '12',
            '-pix_fmt',
            'yuv420p',
            '-movflags',
            '+faststart',
            str(out),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
            while cap.grab():
                ts = frame_time(cap)
                if ts < at - 3:
                    continue
                if ts > at + 3:
                    break
                if half and round((ts - at) * rate) % 2:
                    continue
                ok, image = cap.retrieve()
                if not ok:
                    raise ValueError('Unreadable video frame')
                for row in by_time.get(round(ts, 3), []):
                    source = row['track_id'] == event['source']
                    frame = row['frame_id']
                    draw(image, row, source, frame in support)
                    if not source:
                        if frame == focus_frame:
                            focus = (count + 0.5) / fps
                        support.discard(frame)
                output = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
                for col, thickness in [((0, 0, 0), 5), ((255, 255, 255), 2)]:
                    cv2.putText(
                        output,
                        f'{ts - at:+.2f} s',
                        (14, 34),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.72,
                        col,
                        thickness,
                        cv2.LINE_AA,
                    )
                encoder.stdin.write(output.tobytes())
                count += 1
        if encoder.returncode or focus is None or support:
            raise ValueError(f'Incomplete clip for frame {event["frame"]}')
        return fps, focus
    finally:
        cap.release()


def prepare(run, video, tracks, contacts, out):
    decisions = refine(video, tracks, contacts)
    windows = {'A': 0, 'B': 0}
    episodes = []
    protected = 0
    fragments = run.tracks['tracks']
    for event in decisions:
        frame, src = event['frame'], event['source']
        at = tracks.filter(pl.col('frame_id') == frame, pl.col('track_id') == src)['ts'].item()
        original = review_track(fragments, src, at)
        windows[original['team']] += 1
        protected += event['status'] != 'review'
        change = event['suggestion']
        dst = change['candidate'] if change else event['previous']
        if dst is None:
            continue
        if event['status'] != 'review':
            raise ValueError('Cannot propose a protected contact')
        rows = tracks.filter(pl.col('track_id').is_in([src, dst]), (pl.col('ts') - at).abs() <= 3.1)
        support = change['support'] if change else []
        # V19 has a direction only. Its nearest observed box is a viewing cue, never an inferred cut.
        candidate = rows.filter(pl.col('track_id') == dst).sort('ts')
        if support:
            candidate = candidate.filter(pl.col('frame_id').is_in(support))
            if len(candidate) != len(support):
                raise ValueError('Missing support frames')
        else:
            candidate = candidate.filter(pl.col('ts') >= at).head(1)
        targets = {review_track(fragments, dst, ts)['track_id'] for ts in candidate['ts']}
        if len(targets) != 1:
            raise ValueError('Evidence crosses multiple or missing review fragments')
        key = f'{frame}-{src}'
        focus_frame = candidate['frame_id'][len(candidate) // 2]
        fps, focus = render(video, rows, out / f'{key}.mp4', event, at, focus_frame)
        episodes.append(
            ContactEpisode(
                key=key,
                team=original['team'],
                at=at,
                source=src,
                candidate=dst,
                source_review=original['track_id'],
                candidate_review=targets.pop(),
                kind=change['kind'] if change else 'previous',
                support=support,
                focus=focus,
                fps=fps,
            )
        )
    if len({x.key for x in episodes}) != len(episodes):
        raise ValueError('Duplicate contact')
    report = ContactReport(fingerprint=fingerprint(run), windows=windows, protected=protected, episodes=episodes)
    (out / 'report.json').write_text(report.model_dump_json(indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--match', type=UUID, required=True)
    parser.add_argument('--run', type=UUID, required=True)
    for name in ('video', 'tracks', 'contacts'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument(
        '--install', action='store_true', help='Install a new review without replacing any previous votes'
    )
    args = parser.parse_args()
    settings = Settings()
    root = settings.attachment_root
    dest = folder(root, args.match, args.run)
    if dest.exists():
        parser.error('Review already installed. No files replaced.')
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
    original = pl.read_parquet(review_folder(root, run.storage_key) / 'tracks.parquet', columns=COLUMNS)
    if (
        tracks.join(original, on=COLUMNS, how='anti').height
        or tracks.unique(['track_id', 'frame_id']).height != tracks.height
    ):
        parser.error('Mismatched or duplicate track observations')
    contacts = [Contact(**row) for row in json.loads(args.contacts.read_text(encoding='utf-8'))]
    cv2.setNumThreads(1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        report = prepare(run, args.video, tracks, contacts, Path(tmp))
        print(report.model_dump_json(indent=2))
        if args.install:
            with Session(engine) as db:
                current = scoped_run(db, args.match, args.run, lock=True)
                if fingerprint(current) != report.fingerprint or dest.exists():
                    parser.error('Review or source tracks changed. No files replaced.')
                Path(tmp).rename(dest)


if __name__ == '__main__':
    main()
