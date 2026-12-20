"""Re-score the frozen v8 video windows and inspect the missed kick-ins.

The camera flags describe overlapping conditions. They are joined *after*
one-to-one assignment on all complete windows, never used to tune a match.
The fixed/lost fields refer to the original audit, not the video windows.
"""

from pathlib import Path

from scripts.possession_diagnosis import read_csv
from scripts.possession_edges import FIELDS, KINDS, _assign, _identity, _key, _summary
from scripts.tactical_review import TEAMS, WINDOWS, labels, read, write_csv

FLAGS = ('pan', 'occluded', 'offscreen')
GAP_FIELDS = ['match', 'reference', 'side', 'live_start', 'live_end', *FLAGS, 'note']


def _frozen(baseline, cache, version):
    scores = tuple(f'{version}_{field}' for field in ('id', 'start', 'end', 'iou'))
    # All selected windows were FN in v7. Only v8 uses fixed as an absolute TP flag.
    status = 'fixed' if version == 'v8' else f'{version}_tp'
    refs = {
        (match, str(ref['id'])): (ref['side'], ref['start'], ref['end'])
        for match in WINDOWS
        for ref in labels(cache / f'{match}.csv')
        if ref['quality'] == 'ok'
    }
    cases = {}
    saved = {}
    for src in read_csv(baseline / 'edges.csv'):
        key = _key(src)
        match = key[0]
        if key in cases or _identity(src) != refs.get(key):
            raise ValueError(f'Invalid or repeated reference: {key}')
        row = {field: src[field] for field in [*FIELDS, 'team', 'cause']}
        live = [float(row[k]) for k in ('live_start', 'live_end') if row[k]]
        complete = int(len(live) == 2)
        times = [*refs[key][1:], *live]
        if (
            row['kind'] not in KINDS
            or row['team'] != TEAMS[match][row['side'] == 'away']
            or row['cause'] not in {'boundary', 'restart'}
            or not row['note'].strip()
            or src[status] not in {'0', '1'}
            or src['complete'] != str(complete)
            or (complete and live[0] >= live[1])
            or not any(all(a <= t <= b for t in times) for a, b in WINDOWS[match])
        ):
            raise ValueError(f'Invalid {version} edge: {key}')
        cases[key] = dict(row, complete=complete)
        cases[key][f'{version}_tp'] = int(src[status])
        saved[key] = tuple(src[k] for k in scores)
    if len(cases) != 91 or sum(row['complete'] for row in cases.values()) != 81:
        raise ValueError(f'Expected 91 {version} windows, 81 complete')
    for match in WINDOWS:
        subset = [row for row in cases.values() if row['match'] == match]
        _assign(subset, read(baseline / match / 'episodes.json'), version)
        for row in subset:
            if tuple('' if row[k] is None else str(row[k]) for k in scores) != saved[_key(row)]:
                raise ValueError(f'Cannot reproduce {version} assignment: {_key(row)}')
    if version != 'v8':
        for key, tp in _audit(cases, baseline, version).items():
            if cases[key][f'{version}_tp'] != tp:
                raise ValueError(f'Cannot reproduce {version} audit: {key}')
    return cases


def _audit(cases, dest, version):
    status = {}
    for entry in read_csv(dest / 'audit.csv'):
        key = _key(entry)
        if entry['kind'] != 'possession' or key not in cases:
            continue
        row = cases[key]
        if key in status or entry['status'] not in {'TP', 'FN'} or _identity(entry) != _identity(row):
            raise ValueError(f'Invalid {version} audit: {key}')
        status[key] = int(entry['status'] == 'TP')
    if missing := cases.keys() - status.keys():
        raise ValueError(f'Missing audit: {missing}')
    return status


def _gaps(rows, dest):
    expected = {_key(r): r for r in rows if r['kind'] == 'kick_in' and r['complete'] and not r['v8_id']}
    if len(expected) != 17:
        raise ValueError(f'Expected 17 missed v8 kick-ins, got {len(expected)}')
    checked = {}
    for match in WINDOWS:
        for review in read_csv(dest / f'{match}-gaps.csv'):
            key = _key(review)
            if (
                list(review) != GAP_FIELDS
                or None in review.values()
                or key in checked
                or key not in expected
                or key[0] != match
            ):
                raise ValueError(f'Invalid or repeated gap: {match} {key}')
            row = expected[key]
            if (
                any(review[k] != row[k] for k in ('side', 'live_start', 'live_end'))
                or any(review[k] not in {'0', '1'} for k in FLAGS)
                or not review['note'].strip()
            ):
                raise ValueError(f'Invalid camera review: {key}')
            flags = {k: int(review[k]) for k in FLAGS}
            checked[key] = dict(row, **flags, gap_note=review['note'], recovered=int(bool(row['v9_id'])))
    if checked.keys() != expected.keys():
        raise ValueError(f'Missing camera reviews: {expected.keys() - checked.keys()}')
    return [checked[key] for key in expected]


def compare_windows(baseline: Path, cache: Path, dest: Path, versions: tuple[str, str]):
    """Reproduce the previous assignments and compare both versions on the same video windows."""
    previous, current = versions
    cases = _frozen(baseline, cache, previous)
    for key, tp in _audit(cases, dest, current).items():
        row = cases[key]
        old = row[f'{previous}_tp']
        row[f'{current}_tp'] = tp
        row.update(fixed=int(tp > old), lost=int(tp < old))
    rows = list(cases.values())
    for match in WINDOWS:
        subset = [r for r in rows if r['match'] == match]
        _assign(subset, read(dest / match / 'episodes.json'), current)
    summary = []
    for kind in ['all', *sorted({r['kind'] for r in rows})]:
        group = [r for r in rows if kind == 'all' or kind == r['kind']]
        scores = _summary(group, kind, versions=versions)
        summary.append(dict(scores, lost=sum(r['lost'] for r in group)))
    return rows, summary


def report(baseline: Path, cache: Path, dest: Path):
    rows, summary = compare_windows(baseline, cache, dest, ('v8', 'v9'))
    gaps = _gaps(rows, dest)
    write_csv(dest / 'edges.csv', rows)
    write_csv(dest / 'edge_summary.csv', summary)
    write_csv(dest / 'gaps.csv', gaps)
    return summary
