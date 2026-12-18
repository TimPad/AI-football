"""Offline-only retry of v5 boundary vetoes with an inconsistent third. No assignments."""

import argparse
from dataclasses import replace
from pathlib import Path
from uuid import UUID

import numpy as np
import polars as pl

from aifootball.analytics.player_candidates import matching_suggestions, suggest_players
from aifootball.analytics.segment_gallery import weakest_boundary

if __package__:
    from .eval_track_recovery import frozen_inputs, full_box, observations, read, trim
else:
    from eval_track_recovery import frozen_inputs, full_box, observations, read, trim


def eligible(reasons, core, risk, tip, *, pilot=False):
    """Do not retry ambiguity alone, a conflicted gallery, or any interval veto."""
    return (
        'inconsistent' in reasons
        and set(reasons) <= {'inconsistent', 'ambiguous', 'review'}
        and risk == 'recheck'
        and core >= 12
        and (pilot or tip >= 2)
    )


def safe_vote(earlier, proposed, fragment, occupied):
    if proposed is None or any(p and p != proposed for p in earlier):
        return False
    return not any(p == proposed and fragment.overlaps(f) for p, f in occupied)


def diagnose(fs, groups, checks, first, last, roster, centre, occupied, *, pilot=False):
    """The two independent galleries and untrimmed occupancy intervals remain fixed."""
    left, right = [suggest_players(list(fs.values()), seeds, roster) for seeds in (first, last)]
    audit = {}
    batch = fs.copy()
    selected = {}
    for s, c in checks.items():
        a, b = left[s], right[s]
        if a.candidate and a.candidate == b.candidate:
            continue
        g = groups[s]
        visible = g.select(full_box()).to_series().fill_null(False).to_numpy()
        indices = np.flatnonzero(visible[c.first : c.stop]) + c.first
        reasons = (a.reason, b.reason)
        risk = c.status
        if len(indices) >= 12 and weakest_boundary(fs[s].frames[indices], centre)[0] <= 0:
            risk = 'unstable'
        # A clipped edge or a single outlier cannot establish a second appearance.
        tip = int((visible[: c.cut] if 2 * c.cut < len(g) else visible[c.cut :]).sum())
        attempt = eligible(reasons, len(indices), risk, tip, pilot=pilot)
        audit[s] = dict(
            segment_id=s,
            frames=len(g),
            visible=int(visible.sum()),
            core=len(indices),
            tip=tip,
            cut=c.cut,
            left_ts=g['ts'][c.cut - 1],
            right_ts=g['ts'][c.cut],
            early=a.reason,
            late=b.reason,
            risk=risk,
            retry=attempt,
            kept=0,
        )
        if attempt:
            selected[s] = indices
            batch[s] = replace(fs[s], frames=fs[s].frames[indices])
    if not selected:
        return audit, {}
    new = matching_suggestions(list(batch.values()), first, last, roster)
    result = {}
    for s, indices in selected.items():
        pid = new[s].candidate
        if not safe_vote((left[s].candidate, right[s].candidate), pid, fs[s], occupied):
            continue
        # A competing rejection elsewhere must never unlock the current fragment.
        isolated = matching_suggestions([f if k != s else batch[s] for k, f in fs.items()], first, last, roster)
        if isolated[s].candidate != pid:
            continue
        audit[s]['kept'] = len(indices)
        result[s] = (pid, indices)
    return audit, result


def run_match(data, m, records, v5, stress, *, pilot=False):
    fs, groups, first, last, roster, centre = frozen_inputs(data, data / 'evals/player-identity-v4/result', m, records)
    ids = sorted(records.filter(pl.col('status') == 'check_boundary')['segment_id'])
    obs = observations(data, m, ids)
    checks = {}
    counts = (
        pl.read_parquet(data / 'evals/player-identity-v4/result' / f'{m}-audit.parquet').group_by('segment_id').len()
    )
    sizes = dict(counts.rows())
    for s in ids:
        g = groups[s]
        if len(g) != sizes[s] or g.join(obs[s], on=['frame_id', 'part', 'ts'], how='anti').height:
            raise ValueError('Incomplete crop sequence')
        cut = trim(fs[s].frames, centre, g, obs[s])
        if not cut or cut.cause != 'embedding':
            raise ValueError('Boundary no longer reproducible')
        checks[s] = cut
    occupied = [(UUID(p), fs[s]) for s, p in v5.select('segment_id', 'proposal').rows()]
    audit, proposals = diagnose(fs, groups, checks, first, last, roster, centre, occupied, pilot=pilot)
    expected = records.filter((pl.col('status') == 'check_boundary') & pl.col('unguarded').is_null())
    if set(audit) != set(expected['segment_id']) or set(audit) & set(v5['segment_id']):
        raise ValueError('Unresolved population changed')
    if not set(expected['reference']) <= {str(p) for p in roster}:
        raise ValueError('Missing reference in frozen gallery')
    changes = []
    for s, (pid, indices) in proposals.items():
        for i in indices:
            r = groups[s].row(int(i), named=True)
            changes.append(
                dict(match=m, segment_id=s, key=r['key'], frame_id=r['frame_id'], ts=r['ts'], proposal=str(pid))
            )
    hidden = []
    if stress:
        anchors = first | last
        for pid in roster:
            queries = {k: f for k, f in fs.items() if anchors.get(k) != pid}
            a, b = [{k: p for k, p in g.items() if p != pid} for g in (first, last)]
            reduced = {p: t for p, t in roster.items() if p != pid}
            # Omit v5 occupancy here, so no known assignment helps reject a hidden player.
            _, extra = diagnose(queries, groups, checks, a, b, reduced, centre, [], pilot=pilot)
            truth = set(records.filter(pl.col('reference') == str(pid))['segment_id'])
            for s in sorted(truth & extra.keys()):
                hidden.append(dict(match=m, segment_id=s, proposal=str(extra[s][0])))
    return [dict(match=m, **row) for row in audit.values()], changes, hidden


def compare(pairs, updates):
    ids = ['match', 'segment_id', 'key']
    if updates.n_unique(['match', 'key']) != len(updates) or pairs.n_unique(['match', 'key']) != len(pairs):
        raise ValueError('Duplicate crop')
    if updates.join(pairs, on=ids, how='anti').height:
        raise ValueError('Outside common population')
    df = pairs.join(updates.select(*ids, 'proposal'), on=ids, how='left', validate='1:1')
    if df.drop_nulls(['v5', 'proposal']).height:
        raise ValueError('Attempt to change a frozen suggestion')
    return df.with_columns(pl.coalesce('v5', 'proposal').alias('v6')).drop('proposal').sort('match', 'key')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stress', action='store_true')
    parser.add_argument('--pilot', action='store_true', help='Reproduce the initial trial without short-end support')
    args = parser.parse_args()
    base = args.data / 'evals/player-identity-v5/min12'
    v5 = read(base / 'summary.tsv')
    parts = read(base / 'parts.tsv').filter(pl.col('kept') > 0)
    preserved = parts.select('match', 'segment_id', pl.col('kept').alias('crops'), pl.col('player').alias('proposal'))
    if (
        v5['crops'].min() < 6
        or parts['kept'].min() < 12
        or v5.n_unique(['match', 'segment_id']) != len(v5)
        or preserved.join(v5, on=preserved.columns, how='anti').height
    ):
        raise ValueError('Invalid v5 inventory')
    records = read(args.data / 'evals/player-identity-v4/result/segments.tsv')
    cases = []
    updates = []
    hidden = []
    for m in sorted(set(records['match'])):
        subset = records.filter(pl.col('match') == m)
        if set(subset['status']) == {'no_gallery'}:
            print(m, 'no gallery', len(subset))
            continue
        audit, changes, errors = run_match(
            args.data, m, subset, v5.filter(pl.col('match') == m), args.stress, pilot=args.pilot
        )
        print(m, len(audit), sum(r['retry'] for r in audit), len(changes), len(errors), flush=True)
        cases.extend(audit)
        updates.extend(changes)
        hidden.extend(errors)
    schema = {
        'match': pl.String,
        'segment_id': pl.Int64,
        'key': pl.String,
        'frame_id': pl.Int64,
        'ts': pl.Float64,
        'proposal': pl.String,
    }
    delta = pl.DataFrame(updates, schema=schema)
    paired = compare(read(base / 'paired.tsv'), delta)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in [('cases', pl.DataFrame(cases)), ('added', delta), ('paired', paired)]:
        rows.write_csv(args.output / f'{name}.tsv', separator='\t')
    if args.stress:
        pl.DataFrame(hidden, schema={k: schema[k] for k in ['match', 'segment_id', 'proposal']}).write_csv(
            args.output / 'hidden.tsv', separator='\t'
        )
    print(len(paired), paired['v5'].count(), paired['v6'].count())


if __name__ == '__main__':
    main()
