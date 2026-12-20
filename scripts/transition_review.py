"""Paired v4/v5 possession assessment and a separate ball reconstruction audit."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from scripts.tactical_review import TEAMS, read, run

from aifootball.analytics.ball_gaps import fill_gaps


def trajectories(data, cache, dest, name, reports):
    """Export a new track without overwriting v4 or recycling its interpolations."""
    base = data / 'auto-ledger-v9'
    meta = read(cache / name / 'input.json')
    sides = read(base / f'{name}-frozen.json')['side_map']
    state = pl.read_parquet(base / name / 'artifacts/state.parquet')
    samples = pl.read_parquet(cache / name / 'control.parquet').sort('ts')
    old = set(samples['frame_id'])
    visible = samples.filter(~pl.col('interpolated'))
    measured = set(visible['frame_id'])
    estimates = {}
    rows = []
    for number, period in enumerate(meta['periods'], 1):
        part = samples.filter(pl.col('period') == number).to_dicts()
        estimates[number] = fill_gaps(part, state, meta, period, sides)
        # Shared team at both anchors is a hint, never a measured owner.
        rows.extend(dict(r, period=number) for r in estimates[number])
    estimated = {r['frame_id'] for r in rows}
    if estimated & measured or len(estimated) != len(rows):
        raise ValueError(f'Invalid synthetic frames in {name}')
    track = visible.with_columns(method=pl.lit('observed'))
    if rows:
        track = pl.concat([track, pl.DataFrame(rows, infer_schema_length=None)], how='diagonal_relaxed').sort('ts')
    (dest / name).mkdir(parents=True, exist_ok=True)
    track.write_parquet(dest / name / 'trajectory.parquet')
    additional = {}
    for r in rows:
        if r['frame_id'] not in old:
            gap = (r['start'], r['end'], sides.get(r['team'], ''))
            additional[gap] = additional.get(gap, 0) + 1
    for index, ((start, end, side), count) in enumerate(additional.items(), 1):
        reports.setdefault('new_gaps', []).append(
            dict(
                match=name,
                case_id=f'{name}-gap-{index}',
                side=side,
                team=TEAMS[name][side == 'away'] if side else 'Не определена',
                start=start,
                end=end,
                frames=count,
            )
        )
    return estimates, dict(
        match=name,
        measured=visible.height,
        legacy_interpolated=samples.height - visible.height,
        estimated=len(rows),
        revised=len(estimated & old),
        new_frames=len(estimated - old),
        gaps=len({(r['start'], r['end']) for r in rows}),
        added_gaps=len({(r['start'], r['end']) for r in rows if r['frame_id'] not in old}),
    )


def legacy_estimates(cache, name, periods):
    """Supply the same transition rules with the old track's interpolated points."""
    samples = pl.read_parquet(cache / name / 'control.parquet').sort('ts')
    anchor = pl.when(~pl.col('interpolated')).then(pl.col('ts'))
    legacy = samples.with_columns(
        start=anchor.forward_fill().over('period'), end=anchor.backward_fill().over('period')
    ).filter(pl.col('interpolated'), pl.col('start').is_not_null(), pl.col('end').is_not_null())
    return {n: legacy.filter(pl.col('period') == n).to_dicts() for n in periods}


def calculate(data, cache, dest, name, reports):
    estimates, counts = trajectories(data, cache, dest, name, reports)
    reports.setdefault('trajectory', []).append(counts)
    with TemporaryDirectory() as temp:
        no_gaps = run(data, Path(temp), name, cache=cache, duels=True, gap_estimates={n: [] for n in estimates})
        legacy = run(
            data, Path(temp), name, cache=cache, duels=True, gap_estimates=legacy_estimates(cache, name, estimates)
        )
    return run(data, dest, name, cache=cache, duels=True, gap_estimates=estimates), no_gaps, legacy


def lineage(name, previous, episodes, details, before):
    """Map all prior rows including previously deferred contacts and disputed changes of side."""
    status = {r['predicted']: r['status'] for r in before if r['match'] == name and r['predicted']}
    now = {r['predicted']: r for r in details if r['predicted']}
    remaining = {z['id']: z for z in previous}
    for e in episodes:
        entry = now.get(e['id'], {})
        parents = [remaining.pop(k) for k in e['sources'] + e['deflections'] if k in remaining]
        if not parents and (e.get('inferred') or e.get('split_from')):
            if e['sources'] != [e['id']] or e['id'] in status:
                raise ValueError(f'Invalid synthetic episode {e["id"]}')
            continue
        if not parents:
            raise ValueError(f'Missing parent for {e["id"]}')
        inherited = (
            min((z['id'] for z in parents if status.get(z['id']) == 'FP' and z['side'] == e['side']), default=None)
            if entry.get('status') == 'FP'
            else None
        )
        for z in sorted(parents, key=lambda x: x['start']):
            key = z['id']
            yield dict(
                match=name,
                new_id=e['id'],
                old_id=key,
                old_start=z['start'],
                old_end=z['end'],
                old_side=z['side'],
                new_start=e['start'],
                new_end=e['end'],
                new_side=e['side'],
                old_status=status.get(key, 'contact'),
                new_status=entry.get('status', 'contact'),
                fp_removed=int(status.get(key) == 'FP' and key != inherited),
            )
    if remaining:
        raise ValueError(f'Lost sources in {name}')


def focus(cases, parents):
    for case in cases:
        previous = [r for r in parents if case['case_id'] == f'{r["match"]}-{r["new_id"]}']
        a, b = case['start'], case['end']
        if previous and case['method'] == 'touchline_exit':
            # The restart and exit can both change on the original interval.
            a, b = min(a, previous[0]['old_start']), previous[0]['old_end']
        elif previous and case['method'] == 'shot_block':
            a, b = previous[0]['old_end'], case['end']
        elif previous and case['method'] == 'team_evidence':
            a, b = previous[-1]['old_start'], previous[-1]['old_end']
        elif len(previous) > 1 and case['method'] != 'reassigned':
            a, b = previous[0]['old_end'], previous[-1]['old_start']
        elif previous and case['method'] != 'breakaway':
            prior = previous[-1]
            if prior['old_start'] != a:
                a, b = sorted((prior['old_start'], a))
            elif prior['old_end'] != b:
                a, b = sorted((prior['old_end'], b))
        yield dict(
            case,
            focus_start=a,
            focus_end=b,
            old_ids=' '.join(r['old_id'] for r in previous),
            fp_removed=sum(r['fp_removed'] for r in previous),
        )


if __name__ == '__main__':
    from scripts.check_ball_gaps import process as check_gaps
    from scripts.live_review import process

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/evals'))
    parser.add_argument('--cache', type=Path, default=Path('output/tactical-review'))
    parser.add_argument('--baseline', type=Path, default=Path('output/tactical-v4'))
    parser.add_argument('--out', type=Path, default=Path('output/tactical-v5'))
    args = parser.parse_args()
    process(args.data, args.cache, args.baseline, args.out, duels=True)
    check_gaps(args.cache, args.data / 'auto-ledger-v9', args.out / 'gap_validation.csv')
