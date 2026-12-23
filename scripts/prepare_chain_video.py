"""Generate private V27 crops and optional local jersey OCR. No network or database access."""

import argparse
import gzip
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scripts.prepare_motion_links import geometry


def targets(boxes, groups, width, height):
    picks = defaultdict(list)
    manifest = {}
    for ids in groups:
        for i in ids:
            if i in manifest or i not in boxes or not len(boxes[i]):
                raise ValueError(f'Invalid track {i}')
            z = boxes[i]
            ts, left, top, right, bottom = z.T
            h = bottom - top
            if np.any(h <= 0) or np.any(np.diff(ts) <= 0):
                raise ValueError('Bad detection geometry')
            edge = (left <= 2) | (right >= width - 3) | (bottom >= height - 3)
            q = np.minimum(h, 205) / 205 - 0.46 * edge - 0.24 * ((right - left) / h > 0.95)
            n = min(len(ts), max(6, min(44, round((ts[-1] - ts[0]) * 1.9))))
            samples = sorted(
                {0, len(ts) - 1, *(int(seg[q[seg].argmax()]) for seg in np.array_split(np.arange(len(ts)), n))}
            )
            for j in samples:
                picks[float(ts[j])].append((i, z[j]))
            manifest[i] = dict(
                chain=ids[0],
                ts=ts[samples].tolist(),
                q=[round(float(q[j]), 3) for j in samples],
                size=[round(float(h[j])) for j in samples],
                frames=len(ts),
            )
    return picks, manifest


def extract(video, source, boxes, groups, game, folder):
    with video.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != source['sha256']:
            raise ValueError('Source video mismatch')
    picks, manifest = targets(boxes, groups, source['width'], source['height'])
    blocks = []
    for ts in sorted(picks):
        if not blocks or ts - blocks[-1][-1] > 2.5:
            blocks.append([])
        blocks[-1].append(ts)
    tiles = {i: Image.new('RGB', (96 * len(m['ts']), 184)) for i, m in manifest.items()}
    offsets = defaultdict(int)
    with av.open(str(video)) as c:
        st = c.streams.video[0]
        st.thread_count = 2
        off = float((st.start_time or 0) * st.time_base)
        for block in blocks:
            c.seek(int(max(0, (block[0] + off - 0.2)) / st.time_base), stream=st)
            j = 0
            for f in c.decode(st):
                tm = f.time - off
                if tm < block[j] - 0.008:
                    continue
                if abs(tm - block[j]) >= 0.0175:
                    raise ValueError(f'PTS mismatch at {block[j]}')
                im = f.to_image()
                for i, z in picks[block[j]]:
                    _, l, u, r, d = z
                    h = d - u
                    crop = im.crop((l - 0.03 * h, u - 0.02 * h, r + 0.03 * h, d + 0.055 * h))
                    tiles[i].paste(crop.resize((96, 184)), (96 * offsets[i], 0))
                    offsets[i] += 1
                j += 1
                if j == len(block):
                    break
            if j != len(block):
                raise ValueError('Truncated video')
    for i, strip in tiles.items():
        with (folder / 'crops' / f'{game}{i}.jpg').open('xb') as f:
            strip.save(f, format='JPEG', quality=95)
    return manifest


def tiles(folder, game, query, references):
    for i in sorted(query) + sorted(references):
        with Image.open(folder / f'{game}{i}.jpg') as strip:
            if i in query:
                rows = [strip.crop((n, 0, n + 96, 184)) for n in range(0, strip.width, 96)]
            else:
                rows = [strip.crop((0, n, 64, n + 128)) for n in range(0, strip.height, 128)]
            for n, a in enumerate(rows):
                if i not in query and n % 2 == 1:
                    continue
                img = a.resize((160, 300)).crop((9, 29, 151, 145)).convert('L')
                img = ImageOps.autocontrast(img, cutoff=1).filter(
                    ImageFilter.UnsharpMask(radius=2, percent=145, threshold=3)
                )
                yield i, n, img


def read_jerseys(vision, images):
    results = defaultdict(list)
    with TemporaryDirectory() as tmp:
        maps = {}
        for j, (i, n, img) in enumerate(images):
            if j % 64 == 0:
                board = Image.new('L', (8 * 172, 8 * 146), 140)
                file = Path(tmp) / f'{j}.png'
                maps[file.name] = []
            board.paste(img, (j % 8 * 172 + 15, j % 64 // 8 * 146 + 15))
            maps[file.name].append((i, n))
            if j % 64 == 63:
                board.save(file)
        if not maps:
            return {}
        board.save(file)
        command = [vision, *[Path(tmp) / n for n in maps]]
        out = subprocess.run(command, text=True, capture_output=True, check=True)
        for line in out.stdout.splitlines():
            name, word, conf, cx, cy, w, h = line.split()
            xx, yy = float(cx) * 8, float(cy) * 8
            if not (
                0 <= xx < 8
                and 0 <= yy < 8
                and 0.19 < xx % 1 < 0.81
                and 0.16 < yy % 1 < 0.83
                and 0.125 < float(h) * 8 < 0.84
                and float(w) * 8 < 0.78
            ):
                continue
            pos = int(yy) * 8 + int(xx)
            if pos < len(maps[name]):
                i, n = maps[name][pos]
                results[i].append([n, int(word), float(conf)])
    return results


def binding(run, groups, parquet):
    with parquet.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    return dict(run=run['id'], video=run['manifest']['source_video']['sha256'], chains=groups, tracks=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['snapshot', 'parquet', 'chains', 'video', 'folder']:
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--vision', type=Path)
    parser.add_argument('--reference-crops', type=Path, help='Optional vertical V23 strips keyed by game and ID')
    parser.add_argument('--game', required=True, choices=list('sjmrh'))
    args = parser.parse_args()
    with gzip.open(args.snapshot, 'rt') as f:
        snapshot = json.load(f)
    run = snapshot['run']
    tracks = {v['track_id']: v for v in run['tracks']['tracks']}
    groups = json.loads(args.chains.read_text())
    folder = args.folder
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    (folder / 'crops').mkdir(mode=0o700, exist_ok=True)
    manifest = extract(
        args.video, run['manifest']['source_video'], geometry(args.parquet, tracks), groups, args.game, folder
    )
    reads = {}
    if args.vision:
        crops = tiles(folder / 'crops', args.game, manifest, [])
        if args.reference_crops:
            from itertools import chain

            teams = {tracks[i]['team'] for i in manifest}
            refs = [
                int(i)
                for i, a in snapshot['ass'].items()
                if a['player_id']
                and tracks[int(i)]['team'] in teams
                and (args.reference_crops / f'{args.game}{i}.jpg').is_file()
            ]
            crops = chain(crops, tiles(args.reference_crops, args.game, [], refs))
        reads = read_jerseys(args.vision, crops)
    for name, data in [('frames', manifest), ('reads', reads), ('binding', binding(run, groups, args.parquet))]:
        with (folder / f'{args.game}-{name}.json').open('x') as out:
            json.dump(data, out)


if __name__ == '__main__':
    main()
