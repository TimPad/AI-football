"""Reproduce the offline four-match pilot, then optionally score against video labels."""

import argparse
import csv
import json
import subprocess
from collections import Counter
from hashlib import sha256
from pathlib import Path

import polars as pl

from aifootball.analytics.tactics import analyze

WINDOWS = {
    'rehab': [[45, 1250], [1375, 2590]],
    'jwh': [[326, 1492], [1650, 3222]],
    'markhur': [[150, 1815], [1815, 3340]],
    'reservoir': [[0, 1620], [1760, 3420]],
}
TEAMS = {
    'rehab': ('РЕХАБ', 'ВШЭ Ю'),
    'jwh': ('ВШЭ Ю', 'JWH'),
    'markhur': ('ВШЭ Ю', 'Мархур'),
    'reservoir': ('ВШЭ Ю', 'Reservoir Dogs'),
}


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows, *, fields=None):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields or rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(
    data,
    output,
    name,
    processor=None,
    *,
    cache=None,
    refine=False,
    rebuild=False,
    live=False,
    duels=False,
    gap_estimates=None,
    crowded=False,
    releases=False,
    restarts=False,
    camera=False,
    contests=False,
    boundaries=False,
    use_colour=True,
):
    contests = contests or boundaries
    camera = camera or contests
    restarts = restarts or camera
    releases = releases or restarts
    crowded = crowded or releases
    artifacts = data / 'auto-ledger-v9' / name / 'artifacts'
    snapshot = data / 'auto-ledger-v9' / f'{name}-frozen.json'
    frozen = read(snapshot)
    reviewed = read(data / 'pass-authors-v3' / 'release' / f'{name}-reviewed.json')
    dest = output / name
    if processor:
        config = read(data / 'defense-v52' / 'manifest.json')[name]
        subprocess.run(
            [
                processor,
                Path(__file__).with_name('tactical_inputs.py'),
                artifacts,
                Path(config['work']) / 'venue',
                dest,
                '--spans',
                json.dumps(WINDOWS[name]),
                '--video',
                config['video'],
            ],
            check=True,
        )
    source = cache / name if cache else dest
    meta = read(source / 'input.json')
    if (
        frozen['match_id'] != reviewed['context']['match_id']
        or sha256(snapshot.read_bytes()).hexdigest() != reviewed['context']['snapshot_sha256']
        or meta['source_sha256'] != frozen['video']['sha256']
        or meta['source_sha256'] != read(artifacts / 'meta.json')['source_sha256']
        or [p['span'] for p in meta['periods']] != WINDOWS[name]
    ):
        raise ValueError(f'{name}: mismatched inputs')
    camera_input = None
    if camera:
        from scripts.camera_inputs import inputs, write_flights

        camera_input = inputs(data, name, artifacts)
    tracks = None
    if crowded and use_colour:
        columns = ['ts', 'frame_id', 'team', 'role', 'track_id', 'torso_l', 'torso_a', 'torso_b']
        if boundaries:
            columns.extend(('x1', 'y1', 'x2', 'y2'))
        tracks = pl.read_parquet(artifacts / 'tracks.parquet', columns=columns)
        if boundaries:
            # Ball candidates use a 1920 x 1080 reference frame.
            info = read(artifacts / 'meta.json')
            tracks = tracks.with_columns(
                pl.col('x1', 'x2') * (1920 / info['frame_width']), pl.col('y1', 'y2') * (1080 / info['frame_height'])
            )
    results = analyze(
        pl.read_parquet(artifacts / 'state.parquet'),
        pl.read_parquet(source / 'control.parquet'),
        meta,
        frozen['side_map'],
        reviewed['preview']['rows'],
        refine=refine,
        rebuild=rebuild,
        live=live,
        duels=duels,
        gap_estimates=gap_estimates,
        crowded=crowded,
        releases=releases,
        restarts=restarts,
        camera=camera_input,
        contests=contests,
        boundaries=boundaries,
        tracks=tracks,
    )
    dest.mkdir(parents=True, exist_ok=True)
    if camera_input is not None:
        write_flights(name, dest, camera_input[2], artifacts, source)
    if rebuild or live or duels or crowded:
        contacts = [r for r in results if r['contact_reason']]
        (dest / 'contacts.json').write_text(json.dumps(contacts, indent=2, allow_nan=False))
        results = [r for r in results if not r['contact_reason']]
    (dest / 'episodes.json').write_text(json.dumps(results, indent=2, allow_nan=False))
    print(
        name,
        len(results),
        Counter((r['side'], r['result']) for r in results),
        [(r['side'], r['keeper']) for r in results if r['keeper'] is not None],
        flush=True,
    )
    return results


def labels(file):
    rows = []
    with file.open(encoding='utf-8-sig') as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            for k in ('start', 'end', 'keeper', 'press'):
                if row[k] not in ('', '?'):
                    row[k] = float(row[k])
            if not (
                row['side'] in ('home', 'away')
                and row['quality'] in ('ok', 'unsure')
                and row['start'] < row['end']
                and row['result'] in ('', '?', 'settled', 'lost', 'reset', 'shot')
            ):
                raise ValueError(f'{file}:{i} invalid label {row}')
            rows.append(dict(row, id=i))
    return sorted(rows, key=lambda x: x['start'])


def similarity(a, b, kind, iou, tolerance):
    if a['side'] != b['side']:
        return 0
    seconds = min(a['end'], b['end']) - max(a['start'], b['start'])
    if seconds <= 0:
        return 0
    if kind == 'possession':
        score = seconds / (max(a['end'], b['end']) - min(a['start'], b['start']))
        return score if score >= iou else 0
    key = 'press' if kind == 'exit' else kind
    delta = abs(a[key] - b[key])
    return 1 / (1 + delta) if delta <= tolerance else 0


def pair(ref, pred, kind, iou=0.4, tolerance=3):
    """Maximum number of one-to-one ordered pairs, then best total similarity."""
    n, m = len(ref), len(pred)
    dp = [[(0, 0.0)] * (m + 1) for _ in range(n + 1)]
    take = set()
    for i, a in enumerate(ref, 1):
        for j, b in enumerate(pred, 1):
            best = max(dp[i - 1][j], dp[i][j - 1])
            score = similarity(a, b, kind, iou, tolerance)
            count, total = dp[i - 1][j - 1]
            if score and (count + 1, total + score) > best:
                best = count + 1, total + score
                take.add((i, j))
            dp[i][j] = best
    i, j = n, m
    pairs = {}
    while i and j:
        if (i, j) in take:
            i -= 1
            j -= 1
            pairs[i] = j
        elif dp[i - 1][j] == dp[i][j]:
            i -= 1
        else:
            j -= 1
    return pairs


def eligible(row, kind):
    if kind == 'possession':
        return True
    if kind == 'exit':
        return row['press'] not in (None, '', '?') and row['result'] in ('settled', 'shot')
    return row[kind] not in (None, '', '?')


def uncertain(row, kind):
    if row['quality'] != 'ok':
        return True
    if kind == 'exit':
        return row['press'] == '?' or (row['press'] != '' and row['result'] in ('', '?'))
    return row.get(kind) == '?'


def evaluate(rows, episodes, side, kind, iou=0.4, tolerance=3):
    """Ambiguity is counted separately. No unknowns become verified negatives."""
    unknown = [r for r in rows if uncertain(r, kind)]
    ref = [r for r in rows if r['side'] == side and not uncertain(r, kind) and eligible(r, kind)]
    pred = [r for r in episodes if r['side'] == side and eligible(r, kind)]
    pairs = pair(ref, pred, kind, iou, tolerance)
    details = []

    def add(status, a=None, b=None):
        key = 'press' if kind == 'exit' else 'start' if kind == 'possession' else kind
        details.append(
            dict(
                side=side,
                kind=kind,
                status=status,
                reference=a['id'] if a else None,
                predicted=b['id'] if b else None,
                video_s=a[key] if a else None,
                model_s=b[key] if b else None,
                ref_start=a['start'] if a else None,
                ref_end=a['end'] if a else None,
                pred_start=b['start'] if b else None,
                pred_end=b['end'] if b else None,
                ref_result=a['result'] if a else None,
                pred_result=b['result'] if b else None,
                route=b['route'] if b else None,
                score=round(similarity(a, b, kind, iou, tolerance), 4) if status == 'TP' else None,
            )
        )

    for i, a in enumerate(ref):
        add('TP' if i in pairs else 'FN', a, pred[pairs[i]] if i in pairs else None)
    matched = set(pairs.values())
    for j, b in enumerate(pred):
        if j in matched:
            continue

        def obscured(a, b=b):
            if a['side'] != side and a['quality'] == 'ok':
                return False
            if kind == 'possession':
                overlap = min(a['end'], b['end']) - max(a['start'], b['start'])
                return overlap >= (b['end'] - b['start']) * 0.5
            t = b['press' if kind == 'exit' else kind]
            return a['start'] <= t <= a['end']

        ambiguous = next((a for a in unknown if obscured(a)), None)
        add('review' if ambiguous else 'FP', ambiguous, b)
    counts = Counter(r['status'] for r in details)
    outcomes = [d for d in details if kind == 'press' and d['status'] == 'TP' and d['ref_result'] not in ('', '?')]
    return dict(
        side=side,
        kind=kind,
        video=len(ref),
        detected=len(pred),
        tp=counts['TP'],
        fn=counts['FN'],
        fp=counts['FP'],
        review=counts['review'],
        outcomes=len(outcomes),
        correct=sum(d['ref_result'] == d['pred_result'] for d in outcomes),
    ), details


def score(output):
    tables = []
    checks = []
    sensitivity = []
    for name in WINDOWS:
        rows = labels(output / f'{name}.csv')
        eps = read(output / name / 'episodes.json')
        for side, team in zip(('home', 'away'), TEAMS[name], strict=True):
            for kind in ('possession', 'press', 'exit', 'keeper'):
                summary, events = evaluate(rows, eps, side, kind)
                tables.append(dict(match=name, team=team, **summary))
                checks.extend(dict(match=name, team=team, **d) for d in events)
                strict, _ = evaluate(rows, eps, side, kind, 0.5, 2)
                sensitivity.append(dict(match=name, team=team, **strict))
    write_csv(output / 'summary.csv', tables)
    write_csv(output / 'audit.csv', checks)
    write_csv(output / 'strict.csv', sensitivity)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/evals'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--processor', type=Path, help='PTZ-capable processor Python, omit to reuse projected frames')
    parser.add_argument('--score', action='store_true', help='Read existing visual annotations after inference')
    args = parser.parse_args()
    for name in WINDOWS:
        run(args.data, args.out, name, args.processor)
    if args.score:
        score(args.out)
