"""Offline comparison of the same reviewed gallery on original fragments and split segments.

Run from the repository root. The output contains private IDs and is for manual review only.
"""

import argparse
from collections import Counter
from pathlib import Path
from uuid import UUID

import numpy as np
import polars as pl
from eval_player_candidates import TEAMS, load, unit, write

from aifootball.analytics.player_candidates import Fragment, matching_suggestions
from aifootball.analytics.segment_gallery import (
    BOX,
    Example,
    align_crops,
    choose_examples,
    review_crops,
    weakest_boundary,
)

PACKAGES = {
    'jwh': 'hse-jwh-2026-11-22/work-ball',
    'markhur': 'hse-markhur-2026-11-29/work2',
    'rehab': 'hse-2026-11-15/work',
}


def read(path):
    return pl.read_csv(path, separator='\t', infer_schema_length=None)


def tables(data, m, spans, decisions, roster):
    labels = pl.read_parquet(data / 'people-reid/clean-final' / f'{m}.parquet')
    original = pl.read_parquet(
        data / 'processing' / PACKAGES[m] / 'artifacts/tracks.parquet', columns=['track_id', 'ts', *BOX]
    )
    replay = pl.read_parquet(data / 'evals/player-identity-v1' / f'{m}.parquet', columns=['part', 'ts', *BOX])
    linked = align_crops(labels, original, replay, spans)
    overlay = review_crops(linked, decisions, roster)
    return overlay, labels.join(linked, on='key', how='anti')


def inputs(root, m, rows, times, old, excluded):
    with np.load(root / 'emb' / f'tuned-{m}.npz') as arrays:
        index = {key: i for i, key in enumerate(arrays['keys'])}
        vectors = arrays['backbone']
    # No player labels enter the match centre. These three archives use 1920x1080 source video.
    centre = unit(vectors[[i for k, i in index.items() if k.startswith(f'{m}/')]]).mean(0)
    risks = {}
    by_segment = {}
    fragments = []
    eligible = []
    states = {}
    sources = {}
    edited = set(rows.filter(pl.col('reason').is_not_null())['track_id'])
    for group in rows.partition_by('segment_id', maintain_order=True):
        r = group.row(0, named=True)
        s = r['segment_id']
        by_segment[s] = group
        if group['player'].null_count() or group['player'].n_unique() != 1 or group['team'].n_unique() != 1:
            states[s] = 'withheld'
            continue
        indices = [index[k] for key in group['key'] if (k := f'{m}/{key}.jpg') in index]
        start, stop, parent = times[s]
        f = Fragment(s, r['team'], start, stop, vectors[indices])
        if len(f.frames) >= 6:
            risks[s] = weakest_boundary(f.frames, centre)
        fragments.append(f)
        visible = sum(
            1
            for key, x, y, a, b in group.select('key', 'x1', 'y1', 'x2', 'y2').rows()
            if f'{m}/{key}.jpg' in index and min(x, y, 1920 - a, 1080 - b) > 1
        )
        tid = r['fragment']
        if (
            parent not in edited
            and parent not in excluded
            and r['origin'] == tid
            and group['origin'].n_unique() == group['fragment'].n_unique() == 1
            and visible >= 12
            and risks[s][0] > 0
            and np.array_equal(f.frames, old[tid].frames)
        ):
            sources[s] = tid
            eligible.append(Example(f, UUID(r['player']), tid))
    return fragments, eligible, by_segment, states, sources, risks


def hide_player(fs, first, last, roster):
    missing = {}
    for p in roster:
        a = {k: v for k, v in first.items() if v != p}
        b = {k: v for k, v in last.items() if v != p}
        pool = [f for f in fs if (first | last).get(f.track_id) != p]
        result = matching_suggestions(pool, a, b, {q: t for q, t in roster.items() if q != p})
        missing[p] = {s: v.candidate for s, v in result.items() if v.candidate}
    return missing


def run(args, m, decisions, holds):
    spans = read(args.replay / f'{m}-segments.tsv')
    if spans.group_by('segment_id').agg(pl.n_unique('track_id')).filter(pl.col('track_id') > 1).height:
        raise ValueError('Segment has multiple parents')
    times = {
        s: (start, stop, parent)
        for s, start, stop, parent in spans.group_by('segment_id')
        .agg(pl.min('start'), pl.max('stop'), pl.first('track_id'))
        .rows()
    }
    split = set(spans.group_by('track_id').agg(pl.n_unique('segment_id')).filter(pl.col('segment_id') > 1)['track_id'])
    states = {}
    groups = {}
    seeds = {}
    results = {}
    names = {}
    roster = {}
    unknown = {}
    risks = {}
    features = {}
    edited = set()
    paired = []
    people = []
    if m in TEAMS:
        root = args.data / 'people-reid'
        baseline, _, names, roster = load(root, m)
        rows, unlinked = tables(args.data, m, spans, decisions, roster)
        unlinked.write_parquet(args.output / f'{m}-unlinked.parquet')
        rows.write_parquet(args.output / f'{m}-audit.parquet')
        rows.drop_nulls('player').select(
            'segment_id', 'part', 'key', 'ts', 'frame_id', 'team', 'side', 'player', 'reason'
        ).write_parquet(args.output / f'{m}-overlay.parquet')
        old = {f.track_id: f for f in baseline}
        edited = set(rows.filter(pl.col('reason').is_not_null())['track_id'])
        fs, examples, groups, states, sources, risks = inputs(root, m, rows, times, old, split)
        first, last = choose_examples(examples, roster)
        seeds = first | last
        features = {f.track_id: len(f.frames) for f in fs}
        old_first = {sources[s]: p for s, p in first.items()}
        old_last = {sources[s]: p for s, p in last.items()}
        queries = rows.filter(~pl.col('segment_id').is_in(list(seeds)))
        if set(queries['origin']) & set(old_first | old_last):
            raise ValueError('Gallery source appears in queries')
        previous = matching_suggestions(baseline, old_first, old_last, roster)
        results = matching_suggestions(fs, first, last, roster)
        unknown = hide_player(fs, first, last, roster)
        for r in queries.filter(~pl.col('track_id').is_in(list(edited)) & pl.col('player').is_not_null()).to_dicts():
            s = r['segment_id']
            if s in states:
                continue
            old_pred = previous[r['fragment']].candidate
            new_pred = results[s].candidate
            guarded = new_pred if s not in risks or risks[s][0] > 0 else None
            paired.append(
                dict(
                    match=m,
                    side=r['side'],
                    key=r['key'],
                    fragment=r['fragment'],
                    segment_id=s,
                    player=r['player'],
                    original=old_pred,
                    split=new_pred,
                    guarded=guarded,
                )
            )
        print(m, 'matched', len(rows), 'unlinked', len(unlinked), 'examples', len(seeds), 'test', len(results))
    elif len(decisions):
        raise ValueError('No reviewed gallery')
    out = []
    for s, (start, end, parent) in sorted(times.items()):
        g = groups.get(s)
        result = results.get(s)
        pid = seeds.get(s) or (result.candidate if result else None)
        reason = states.get(s, 'no_features' if roster else 'no_gallery')
        if s in seeds:
            reason = 'early' if s in first else 'late'
        elif result:
            reason = result.reason if features[s] >= 6 else 'few_frames'
        # Apply after resolving time conflicts so withholding cannot promote a rival.
        unsafe = s in risks and risks[s][0] <= 0
        if unsafe:
            reason = 'check_boundary'
            pid = None
        # Manual exclusions do not feed back into ranking, paired evaluation or the hidden-player test.
        if s in holds:
            if reason != 'review' or holds[s] not in g['key']:
                raise ValueError(f'Stale manual hold for {m} segment {s}')
            reason = 'manual_hold'
            pid = None
        label = UUID(g['player'][0]) if g is not None and s not in states else None
        out.append(
            dict(
                match=m,
                segment_id=s,
                parent=parent,
                start=start,
                end=end,
                team=g['team'][0] if label else None,
                frames=features.get(s, 0),
                status=reason,
                player=pid,
                name=names.get(pid),
                reference=label,
                hidden=unknown[label].get(s) if label and not unsafe else None,
                boundary=risks[s][0] if s in risks else None,
                index=risks[s][1] if s in risks else None,
                unguarded=result.candidate if result else None,
                reviewed_parent=parent in edited if roster else False,
                similarity=result.similarity if result else None,
                margin=result.margin if result else None,
            )
        )
    if set(holds) - set(times):
        raise ValueError('Unknown manually held segment')
    if roster:
        keep = [r['segment_id'] for r in out if r['status'] in ('early', 'late', 'review')]
        # Export crop-level historical labels only. Suggested UUIDs stay separate.
        rows.filter(pl.col('segment_id').is_in(keep)).select(
            'segment_id', 'part', 'key', 'ts', 'frame_id', 'team', 'side', 'player', 'reason'
        ).write_parquet(args.output / f'{m}-screened.parquet')
    for p, team in sorted(roster.items()):
        claims = sorted((r for r in out if r['player'] == p), key=lambda r: r['start'])
        if any(a['end'] >= b['start'] for a, b in zip(claims, claims[1:])):
            raise ValueError('Simultaneous segments for the same person')
        test = [r for r in out if r['reference'] == p and r['status'] not in ('early', 'late')]
        claims_test = [r for r in claims if r['status'] == 'review']
        people.append(
            dict(
                match=m,
                team=team,
                player=p,
                name=names[p],
                queries=len(test),
                suggestions=len(claims_test),
                different=sum(r['reference'] != p for r in claims_test),
                hidden=sum(bool(r['hidden']) for r in test),
                examples=' '.join(str(r['segment_id']) for r in claims if r['status'] != 'review'),
                suggested=' '.join(str(r['segment_id']) for r in claims_test),
            )
        )
    print(m, dict(Counter(r['status'] for r in out)))
    return out, people, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--replay', type=Path, default=Path('data/evals/player-identity-v3/replay'))
    parser.add_argument('--decisions', type=Path, required=True)
    parser.add_argument('--holds', type=Path, help='Optional video exclusions after evaluating raw suggestions')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    decisions = read(args.decisions)
    if not set(decisions['match']) <= set(PACKAGES):
        raise ValueError('Unknown match')
    holds = {m: {} for m in [*PACKAGES, 'reservoir']}
    if args.holds:
        for m, s, k in read(args.holds).select('match', 'segment_id', 'key').rows():
            if m not in PACKAGES or s in holds[m]:
                raise ValueError('Unknown match or duplicate hold')
            holds[m][s] = k
    all_rows = []
    people = []
    paired = []
    for m in [*PACKAGES, 'reservoir']:
        audit, players, comp = run(args, m, decisions.filter(pl.col('match') == m), holds[m])
        all_rows.extend(audit)
        people.extend(players)
        paired.extend(comp)
    write(args.output / 'segments.tsv', all_rows)
    write(args.output / 'groups.tsv', people)
    write(args.output / 'paired.tsv', paired)


if __name__ == '__main__':
    main()
