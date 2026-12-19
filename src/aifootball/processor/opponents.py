"""Private offline replay for one dark-kit side. No database or publication."""

import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import polars as pl

from aifootball.analytics.exchange import load_json, validate_result
from aifootball.analytics.kit_identity import make_identities, pitch_guard, propose
from aifootball.analytics.opponent_movement import movement_report
from aifootball.analytics.opponent_stats import opponent_stats
from aifootball.perception.appearance import TimmEmbedder
from aifootball.perception.frames import FrameReader
from aifootball.perception.jerseys import ShirtReader, dark_kit, kit_descriptor
from aifootball.processor.ledger_replay import replay


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class Samples:
    def __init__(self, archive):
        self.archive = archive
        self.names = {tuple(map(int, k[:-4].split('_'))): k for k in archive.namelist()}
        if len(self.names) != len(archive.namelist()):
            raise ValueError('Duplicate crop')

    def __iter__(self):
        return iter(self.names)

    def __getitem__(self, key):
        return cv2.imdecode(np.frombuffer(self.archive.read(self.names[key]), np.uint8), 1)


def extract(video, artifacts, meta, tracks, spans, out):
    step = max(1, round(meta['src_fps'] / 5))
    data = pl.read_parquet(artifacts / 'tracks.parquet').filter(pl.col('track_id').is_in(sorted(tracks)))
    sampled = defaultdict(list)
    for i, ts, k, x1, y1, x2, y2, c in data.select(
        'frame_id', 'ts', 'track_id', 'x1', 'y1', 'x2', 'y2', 'conf'
    ).iter_rows():
        if i % step or not any(lo <= ts <= hi for lo, hi in spans) or y2 - y1 < 82 or x2 - x1 < 21 or c < 0.35:
            continue
        sampled[ts].append((k, round(x1), round(y1), round(x2), round(y2)))
    with FrameReader(video) as frames, ZipFile(out, 'x') as archive:
        for ts, boxes in sorted(sampled.items()):
            frame = frames.read(ts)
            if frame is None:
                continue
            for tid, x, y, xx, yy in boxes:
                crop = frame[max(0, y) : yy, max(0, x) : xx]
                if not crop.size:
                    continue
                if len(crop) > 400:
                    crop = cv2.resize(crop, (round(crop.shape[1] * 400 / len(crop)), 400), interpolation=cv2.INTER_AREA)
                archive.writestr(
                    f'{tid}_{round(ts * 1000)}.jpg',
                    cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes(),
                )


def inputs(config, *, artifact_context_hash=None):
    artifacts = Path(config['artifacts'])
    source = validate_result(config['source'])
    result = validate_result(config['result'])
    snapshot_bytes = Path(config['snapshot']).read_bytes()
    snapshot = load_json(snapshot_bytes, 'snapshot')
    if not {'match_id', 'video', 'tracks', 'assigned', 'lineup', 'protocol', 'side_map', 'splits'} <= snapshot.keys():
        raise ValueError('Неполный снимок разметки матча')
    side = config['side']
    if side not in ('home', 'away'):
        raise ValueError('Choose a single side')
    meta = load_json((artifacts / 'meta.json').read_bytes(), 'meta.json')
    meta['snapshot_sha256'] = hashlib.sha256(snapshot_bytes).hexdigest()
    if not result.events or 'ledger' not in result.events:
        raise ValueError('Для идентификации игроков нужен журнал действий (--experimental-possession)')
    if (
        meta.get('context_hash') != (artifact_context_hash or result.manifest['context_hash'])
        or meta.get('camera_profile_id') != result.manifest['camera_profile_id']
        or meta.get('source_sha256') != result.manifest['source_video']['sha256']
        or meta['source_sha256'] != snapshot['video'].get('sha256')
        or digest(config['video']) != meta['source_sha256']
    ):
        raise ValueError('Mismatched artifacts or raw video')
    view = replay(source, result, snapshot, config['players_on_pitch']).model_dump(mode='json')
    spans = config.get('spans') or result.report['periods'][0]['spans']
    if not all(0 <= a < b <= meta['video_s'] + 0.1 for a, b in spans) or any(
        b > c for (_, b), (c, _) in zip(spans, spans[1:], strict=False)
    ):
        raise ValueError('Invalid playing periods')
    # Manual split IDs belong to the review only. Never look them up in raw detector output.
    selected = {
        t['track_id']
        for t in snapshot['tracks']
        if t.get('split_from') is None and snapshot['side_map'].get(t['team']) == side
    }
    return result, snapshot, meta, view, spans, selected


def keysets(samples, view, saves, readings):
    """Fit on sparse samples. Extra frames near actions can only refine the local decision."""
    near = defaultdict(list)
    for r in view['rows']:
        near[r['track_id']].append(r['start_ms'])
        near[r['recipient_track_id']].append(r['end_ms'])
    for h in view['finish_review']:
        near[h['track_id']].append(h['at_ms'])
        near[h['assist_track_id']].append(h['assist_ms'])
    for row in saves:
        near[row['track_id']].append(row['at_ms'])
    for row in readings:
        near[row['track_id']].append(row['ms'])
    base, dense = [], []
    seen = Counter()
    for tid, t in samples:
        if seen[tid] % 3 == 0:
            base.append((tid, t))
        elif any(ts is not None and abs(ts - t) <= 2000 for ts in near[tid]):
            dense.append((tid, t))
        seen[tid] += 1
    return base, dense


def features(net, samples, keys):
    torch = net.torch
    colors, dark, embeddings = [], [], []
    for start in range(0, len(keys), 64):
        batch = []
        for key in keys[start : start + 64]:
            im = samples[key]
            colors.append(kit_descriptor(im))
            dark.append(dark_kit(im))
            kit = im[round(0.15 * len(im)) :]
            batch.append(cv2.resize(kit, (112, 224), interpolation=cv2.INTER_AREA))
        x = (
            torch.from_numpy(np.stack(batch)[:, :, :, ::-1].copy())
            .permute(0, 3, 1, 2)
            .to(net.device, dtype=next(net.model.parameters()).dtype)
        )
        with torch.inference_mode():
            y = net.model(x / 127.5 - 1.0).float().cpu().numpy()
        embeddings.append(y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-8))
    return np.asarray(keys), np.vstack(embeddings), np.asarray(colors), np.asarray(dark)


def visible_tracks(windows, boxes, height):
    """Do not use a partial kit when the feet never enter the picture on this track."""
    if height <= 2:
        raise ValueError('Missing frame height')
    visible = set(boxes.filter(pl.col('y2') < height - 2)['track_id'])
    return [w for w in windows if w['track_id'] in visible]


def analyse(config, source, base, extra, readings):
    result, snapshot, meta, prior, spans, _ = source
    side = config['side']
    # Preserve the whole original track if any of its descendants was already assigned.
    fixed = set()
    occupied = defaultdict(list)
    for t in snapshot['tracks']:
        if pid := snapshot['assigned'].get(str(t['track_id'])):
            fixed.add(t.get('split_from', t['track_id']))
            occupied[pid].extend((round(a * 1000), round(b * 1000)) for a, b in t['intervals'])
    index = result.tracks['tracks']
    tracks = {
        t['track_id']: [(round(lo * 1000), round(hi * 1000)) for lo, hi in t['intervals']]
        for t in index
        if snapshot['side_map'].get(t['team']) == side
        and t['track_id'] not in fixed
        and t['role'] in ('player', 'goalkeeper')
    }
    keepers = {t['track_id'] for t in index if t['track_id'] in tracks and t['role'] == 'goalkeeper'}
    windows, model = propose(*base, tracks, keeper_tracks=keepers, extra=extra)
    directions = defaultdict(set)
    for r in prior['rows']:
        if r['side'] == side and r.get('direction'):
            directions[r['period']].add(r['direction'])
    if any(len(d) > 1 for d in directions.values()):
        raise ValueError('Ambiguous direction of play')
    state = pl.read_parquet(Path(config['artifacts']) / 'state.parquet')
    intervals, veto = pitch_guard(
        windows, state, spans, {k: next(iter(d)) for k, d in directions.items()}, result.report['pitch']
    )
    boxes = pl.read_parquet(Path(config['artifacts']) / 'tracks.parquet', columns=['track_id', 'y2'])
    complete = visible_tracks(intervals, boxes, meta['frame_height'])
    clipped = {w['track_id'] for w in intervals} - {w['track_id'] for w in complete}
    roster = config.get('roster', [])
    approved = {r['player_id'] for r in snapshot['lineup'] if r['side'] == side}
    if any(row['player_id'] not in approved for row in roster):
        raise ValueError('Verified roster IDs must be in this lineup')
    evidence = make_identities(
        snapshot['match_id'], result.manifest['run_id'], side, complete, readings, roster, occupied=occupied
    )
    view = opponent_stats(
        result,
        snapshot,
        evidence['bindings'],
        side=side,
        players_on_pitch=config['players_on_pitch'],
        aliases=evidence['aliases'],
    )
    return dict(
        match_id=result.manifest['match_id'],
        run_id=result.manifest['run_id'],
        content_hash=result.content_hash,
        snapshot_sha256=meta['snapshot_sha256'],
        players_on_pitch=config['players_on_pitch'],
        match=config['match'],
        team=config['team'],
        side=side,
        evidence=evidence,
        movement=movement_report(state, config['artifacts'], meta, result, evidence['bindings'], spans),
        view=view,
        diagnostics=dict(
            model=model,
            veto=veto,
            clipped_tracks=sorted(clipped),
            readings=readings,
            source_sha256=snapshot['video']['sha256'],
            ocr_sha256=digest(config['ocr_model']),
        ),
    )


def _infer(config, source):
    result, _, meta, prior, spans, selected = source
    with TemporaryDirectory() as root:
        path = Path(root) / 'samples.zip'
        extract(Path(config['video']), Path(config['artifacts']), meta, selected, spans, path)
        with ZipFile(path) as archive:
            samples = Samples(archive)
            readings = list(ShirtReader(config['ocr_model']).read(samples))
            saves = (result.events.get('recovery') or {}).get('saves', ())
            base, dense = keysets(samples, prior, saves, readings)
            if len(base) < 300:
                raise ValueError('Insufficient footage to learn local kit identities')
            net = TimmEmbedder('siglip', Path(config['hf_cache']))
            if net.device == 'mps':
                net.model = net.model.half()
            vectors = features(net, samples, base)
            extra = features(net, samples, dense) if dense else None
            return analyse(config, source, vectors, extra, readings)


def process(config, *, artifact_context_hash=None):
    """Compute one private identity view. No package, protocol or database mutations."""
    source = inputs(config, artifact_context_hash=artifact_context_hash)
    previous = {k: os.environ.get(k) for k in ('HF_HUB_OFFLINE', 'HF_HUB_CACHE')}
    threads = cv2.getNumThreads()
    try:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['HF_HUB_CACHE'] = str(Path(config['hf_cache']).resolve())
        cv2.setNumThreads(1)
        return _infer(config, source)
    finally:
        cv2.setNumThreads(threads)
        for key, value in previous.items():
            if value is not None:
                os.environ[key] = value
            else:
                os.environ.pop(key, None)


def private_path(out):
    """Resolve symlinks before excluding frontend and static export roots."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    return private_location(out)


def private_location(out):
    """Also check the parent of an existing private cache."""
    out = Path(out).resolve()
    for folder in out.parents:
        if (
            folder.name.casefold() in {'public', 'static-site', 'static-api', 'dist', 'dist-static'}
            or (folder / 'static-api').exists()
            or ((folder / 'index.html').exists() and (folder / 'assets').is_dir())
        ):
            raise ValueError('Приватный файл не может находиться в публичной папке. Выберите другой путь.')
    return out


def write_private(out, result):
    """Publish only a fully written file, never replacing an existing review."""
    out = private_path(out)
    out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile('w', encoding='utf-8', dir=out.parent) as tmp:
        json.dump(result, tmp, ensure_ascii=False, indent=2, allow_nan=False)
        tmp.flush()
        os.link(tmp.name, out)


@dataclass(frozen=True)
class OpponentRequest:
    config: dict
    output: Path
    artifact_context_hash: str | None = None

    @classmethod
    def load(cls, config_path, output, *, package=None, artifact_context_hash=None):
        output = private_path(output)
        config = load_json(Path(config_path).read_bytes(), 'opponent-config')
        required = ['match', 'team', 'source', 'snapshot', 'ocr_model', 'hf_cache']
        if package is None:
            required.extend(['result', 'artifacts', 'video'])
        if any(not isinstance(config.get(field), str) or not config[field].strip() for field in required):
            raise ValueError('Проверьте параметры идентификации игроков: ' + ', '.join(required))
        if config.get('side') not in ('home', 'away'):
            raise ValueError('Нужна сторона home или away')
        if type(config.get('players_on_pitch')) is not int or config['players_on_pitch'] < 1:
            raise ValueError('Проверьте число игроков на площадке')
        if package is not None:
            package = Path(package).resolve()
            if package in {output, Path(config['source']).resolve(), Path(config['snapshot']).resolve()}:
                raise ValueError('Для результата, исходной разметки и приватных ID нужны разные пути')
        return cls(config, output, artifact_context_hash)

    def save(self, *, package=None, video=None, artifacts=None):
        config = self.config
        if package is not None:
            # Paths from a previous replay may be stale. Bind to the actual staged ZIP and CV run.
            config = config | dict(result=package, video=video, artifacts=artifacts)
        result = process(config, artifact_context_hash=self.artifact_context_hash)
        write_private(self.output, result)
