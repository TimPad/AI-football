"""Recompute V26 from motion measurements and install private, independently graded clips."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import av
import cv2
import numpy as np
from scripts.eval_imm_recovery import predict_game
from scripts.eval_motion_links import GAMES, read
from scripts.prepare_motion_links import geometry
from sqlalchemy import select
from sqlalchemy.orm import Session

from aifootball.analytics.appearance_chains import raw_id
from aifootball.service.analysis.contact_review import ContactEpisode, ContactReport, fingerprint, folder, load
from aifootball.service.analysis.models import AnalysisAssignment, AnalysisRun
from aifootball.service.analysis.routes import scoped_run
from aifootball.service.config import Settings
from aifootball.service.db import make_engine

YELLOW = (28, 223, 255)
BLUE = (255, 219, 58)


def checked_run(db, snapshot, *, lock=False):
    ref = snapshot['run']
    mid, rid = UUID(ref['match_id']), UUID(ref['id'])
    run = scoped_run(db, mid, rid, lock=lock)
    newest = db.scalar(
        select(AnalysisRun.id)
        .where(AnalysisRun.match_id == mid)
        .order_by(AnalysisRun.created_at.desc(), AnalysisRun.id.desc())
        .limit(1)
    )
    fields = ('revision', 'side_map', 'storage_key', 'content_hash', 'tracks', 'manifest')
    if (
        newest != rid
        or not run.side_map_verified
        or run.identity_workflow != 'admin'
        or any(getattr(run, k) != ref[k] for k in fields)
    ):
        raise ValueError('Run changed since measurement')
    current = {
        str(a.track_id): (str(a.player_id) if a.player_id else None, a.excluded_reason)
        for a in db.scalars(select(AnalysisAssignment).where(AnalysisAssignment.run_id == rid))
    }
    if current != {i: (a['player_id'], a['excluded_reason']) for i, a in snapshot['ass'].items()}:
        raise ValueError('Assignments changed since measurement')
    return run


def viewport(shape, rows, ratio):
    """Fixed view covering the track ends, without tracking an unobserved trajectory."""
    height, width = shape[:2]
    x, y = rows[:, 1:3].min(axis=0)
    r, b = rows[:, 3:5].max(axis=0)
    h = min(height, int(width / ratio), round(max(80, (b - y) * 1.6, (r - x) * 1.35 / ratio)))
    w = round(h * ratio)
    left = max(0, min(width - w, round((x + r - w) / 2)))
    top = max(0, min(height - h, round((y + b - h) / 2)))
    return left, top, w, h


def panel(frame, view, size, box=None, color=None):
    x, y, w, h = view
    crop = frame.to_ndarray(format='bgr24')[y : y + h, x : x + w]
    image = cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR)
    if box is not None:
        p = np.rint((box[1:].reshape(2, 2) - [x, y]) * np.array(size) / [w, h]).astype(int)
        p = np.clip(p, [3, 3], np.array(size) - 4)
        for stroke, thickness in [((16, 24, 29), 5), (color, 3)]:
            cv2.rectangle(image, tuple(p[0]), tuple(p[1]), stroke, thickness, cv2.LINE_AA)
    return image


def nearby_portrait(rows, shape, endpoint):
    """Prefer a complete nearby observation to an edge-clipped head or shoe."""
    height, width = shape
    t, l, u, r, b = rows.T
    h = b - u
    distance = abs(t - endpoint)
    margins = np.minimum.reduce([l, u, width - r, height - b])
    visible = np.clip(margins / np.maximum(h * 0.1, 1), 0, 1)
    aspect = np.clip((r - l) / np.maximum(h, 1), 0.01, 10)
    score = visible + np.minimum(h / np.max(h), 1) - 0.55 * abs(np.log(aspect / 0.46)) - 0.48 * distance
    return rows[np.argmax(score)]


def render(src, stream, left, right, fps, path):
    # Source PTS can start above zero. Seek in stream time, sample relative to the same
    # origin used by motion_video and preserve the nearest frame on *both* boundaries.
    start, end = left[-1, 0], right[0, 0]
    offset = float((stream.start_time or 0) * stream.time_base)
    begin = max(0, start - 1.6)
    src.seek(int(max(0, begin + offset - 0.1) / stream.time_base), stream=stream)
    frames = []
    for frame in src.decode(stream):
        t = frame.time - offset
        if t < begin - 0.04:
            continue
        frames.append((t, frame))
        if t > end + 1.6:
            break
    times = np.array([t for t, _ in frames])
    before, after = [int(np.argmin(abs(times - t))) for t in (start, end)]
    if before >= after or max(abs(times[before] - start), abs(times[after] - end)) > 0.0175:
        raise ValueError('Source frames do not match the two boundaries')
    # Preserve real frames even on 50/60 Hz sources. Hold the two observed close-ups
    # in the right column; the left view never receives boxes in the gap.
    a, b = min(round((start - times[0]) * fps), round(1.6 * fps)), round((end - start) * fps)
    if a < 0 or b < 1:
        raise ValueError('Invalid review gap')
    targets = np.r_[
        start + np.arange(-a, 0) / fps,
        np.linspace(start, end, b, endpoint=False),
        end + np.arange(0, round(fps * 1.6) + 1) / fps,
    ]
    ids = [int(np.argmin(abs(times - t))) for t in targets if t <= times[-1] + 0.0175]
    if ids[a] != before or ids[a + b] != after:
        raise ValueError('Cannot seek to both endpoints')
    shape = (stream.height, stream.width)
    view = viewport(shape, np.vstack((left, right)), 736 / 576)
    stills = []
    for points, t, color in ((left, start, YELLOW), (right, end, BLUE)):
        row = nearby_portrait(points, shape, t)
        k = int(np.argmin(abs(times - row[0])))
        if abs(times[k] - row[0]) > 0.0175:
            row = points[-1] if color == YELLOW else points[0]
            k = before if color == YELLOW else after
        tile = panel(frames[k][1], viewport(shape, row[None, :], 1), (288, 288), row, color)
        stills.append(tile)
    aside = np.vstack(stills)
    aside[:, :4] = (28, 34, 32)
    with av.open(str(path), 'w', options={'movflags': '+faststart'}) as output:
        enc = output.add_stream('libx264', rate=fps)
        enc.width, enc.height, enc.pix_fmt = 1024, 576, 'yuv420p'
        enc.options = {'preset': 'veryfast', 'crf': '18', 'g': '12'}
        enc.thread_count = 2
        for n, k in enumerate(ids):
            t, frame = frames[k]
            points, color = (left, YELLOW) if n <= a else (right, BLUE)
            row = points[np.argmin(abs(points[:, 0] - t))]
            if a < n < a + b or abs(row[0] - t) > 0.0175:
                row = None
            img = panel(frame, view, (736, 576), row, color)
            current = av.VideoFrame.from_ndarray(np.hstack((img, aside)), format='bgr24')
            for packet in enc.encode(current):
                output.mux(packet)
        for packet in enc.encode():
            output.mux(packet)
    return a / fps, (a + b) / fps


def select_links(rows, batch, snapshot, boxes):
    tracks = {t['track_id']: t for t in snapshot['run']['tracks']['tracks']}
    locked = set(snapshot['protected']) | {int(i) for i, a in snapshot['ass'].items() if not a['player_id']}
    keys = batch['base'] | batch['recovered'].keys()
    matches = [r for r in rows if r['key'] in keys]
    if (
        len(matches) != len(keys)
        or {r['key'] for r in matches} != keys
        or batch['base'] & batch['recovered'].keys()
        or keys & (batch['controls'] | batch['extra_controls'])
    ):
        raise ValueError('Invalid selection or reference pairs')
    for r in sorted(matches, key=lambda r: r['start']):
        i, j = r['a'], r['b']
        l, h = tracks[i], tracks[j]
        if (
            r['key'] != f'{r["g"]}-{i}-{j}'
            or {i, j} & locked
            or l['team'] != h['team']
            or l['team'] != r['team']
            or l['role'] != h['role']
            or raw_id(l) == raw_id(h)
            or not 0 < r['end'] - r['start'] <= 1.601
            or boxes[i][-1, 0] != r['start']
            or boxes[j][0, 0] != r['end']
        ):
            raise ValueError(f'Stale or protected pair {r["key"]}')
        method = batch['recovered'].get(r['key'], 'motion')
        yield r, 'occlusion' if method == 'short' else method


def prepare(run, snapshot, game, results, video, attachments, out):
    with video.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != run.manifest['source_video']['sha256']:
            raise ValueError('Source video does not match the review')
    rows = [r for r in json.loads((results / 'result.json').read_text())['rows'] if r['g'] == game]
    batch = predict_game(results, game, rows, attachments)
    tracks = {t['track_id']: t for t in run.tracks['tracks']}
    boxes = geometry(attachments / run.storage_key / 'tracks.parquet', tracks)
    counts = Counter(r['team'] for r in rows)
    episodes = []
    fps = 30 if game in 'jh' else 25
    with av.open(str(video)) as src:
        stream = src.streams.video[0]
        stream.thread_count = 2
        for r, kind in select_links(rows, batch, snapshot, boxes):
            i, j = r['a'], r['b']
            key = f'{i}-{j}'
            left, right = boxes[i], boxes[j]
            focus, resume = render(
                src,
                stream,
                left[left[:, 0] >= r['start'] - 1.55],
                right[right[:, 0] <= r['end'] + 1.55],
                fps,
                out / f'{key}.mp4',
            )
            episodes.append(
                ContactEpisode(
                    key=key,
                    team=r['team'],
                    at=r['start'],
                    source=raw_id(tracks[i]),
                    candidate=raw_id(tracks[j]),
                    source_review=i,
                    candidate_review=j,
                    kind=kind,
                    support=[],
                    focus=focus,
                    resume=resume,
                    fps=fps,
                )
            )
    report = ContactReport(
        fingerprint=fingerprint(run, 'v26'),
        windows={s: counts[s] for s in 'AB'},
        protected=len(snapshot['protected']),
        episodes=episodes,
    )
    (out / 'report.json').write_text(report.model_dump_json(indent=2))
    return report


def install(run, out, dest):
    if dest.exists():
        raise FileExistsError('Review already installed. No files replaced.')
    report, state = load(out, run, version='v26')
    if state['revision'] or state['items'] or (out / 'verdicts.json').exists():
        raise ValueError('Cannot seed reviewer decisions')
    for e in report.episodes:
        if e.resume is None or e.resume <= e.focus or not (out / f'{e.key}.mp4').is_file():
            raise ValueError('Missing review video or boundary')
    out.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('game', choices=list(GAMES))
    parser.add_argument('--video', required=True, type=Path)
    parser.add_argument('--install', action='store_true')
    args = parser.parse_args()
    settings = Settings()
    snapshot = read(args.results, args.game)
    engine = make_engine(settings.database_url)
    with Session(engine) as db:
        run = checked_run(db, snapshot)
        db.expunge(run)
    root = settings.attachment_root
    dest = folder(root, run.match_id, run.id, 'v26')
    if dest.exists():
        parser.error('A V26 review already exists for this run')
    cv2.setNumThreads(1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        report = prepare(run, snapshot, args.game, args.results, args.video, root / 'track-review', Path(tmp))
        if args.install:
            with Session(engine) as db:
                install(checked_run(db, snapshot, lock=True), Path(tmp), dest)
        print(report.model_dump_json(indent=2))


if __name__ == '__main__':
    main()
