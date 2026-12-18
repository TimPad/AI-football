"""Offline v5 replay. Never expand sparse identity suggestions into frames between crops."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import UUID

import numpy as np
import polars as pl

from aifootball.analytics.player_candidates import Fragment, matching_suggestions
from aifootball.analytics.segment_gallery import weakest_boundary


def read(path):
    return pl.read_csv(path, separator='\t', infer_schema_length=None)


def full_box():
    # The cached v4 packages use 1920 x 1080 frames.
    return pl.min_horizontal('x1', 'y1', 1920 - pl.col('x2'), 1080 - pl.col('y2')) > 1


def distinct_colour(observations, samples, cut):
    """Check local colour support on the short end, even when its single crop looks plausible."""
    left = cut < len(samples) - cut
    suspect = samples['ts'][cut - 1 if left else cut]
    times = observations['ts'].to_numpy()
    colours = observations.select('torso_a', 'torso_b').to_numpy()
    finite = np.isfinite(colours).all(1)
    interior = times >= samples['ts'][cut] if left else times <= samples['ts'][cut - 1]
    near = (np.abs(times - suspect) <= 0.24) & ~interior & finite
    visible = observations.select(full_box()).to_series().fill_null(False).to_numpy()
    main = colours[interior & finite]
    tip = colours[near & visible]
    if min(len(main), len(tip)) < 5:
        return False
    tip_centre = np.median(tip, axis=0)
    return bool(
        np.linalg.norm(tip_centre - np.median(main, axis=0)) >= 30
        and np.median(np.linalg.norm(tip - tip_centre, axis=1)) <= 8
    )


@dataclass(frozen=True)
class Trim:
    first: int
    stop: int
    cut: int
    cause: str
    status: str


def trim(frames, centre, samples, observations):
    """One conservative cut, plus any truncated endpoints. Withhold the entire crop gap."""
    if len(samples) != len(frames) or not samples['ts'].is_sorted() or samples['ts'].n_unique() != len(samples):
        raise ValueError('Expected one chronological crop per embedding')
    cosine, cut = weakest_boundary(frames, centre)
    if cosine <= 0:
        cause = 'embedding'
    elif cosine < 0.45 and distinct_colour(observations, samples, cut):
        cause = 'colour'
    else:
        return None
    if cut * 2 == len(samples):
        return Trim(0, 0, cut, cause, 'equal')
    start, stop = (cut, len(samples)) if 2 * cut < len(samples) else (0, cut)
    visible = samples.select(full_box()).to_series().fill_null(False).to_list()
    while start < stop and not visible[start]:
        start += 1
    while start < stop and not visible[stop - 1]:
        stop -= 1
    status = 'recheck'
    if stop - start < 6:
        status = 'short'
    elif weakest_boundary(frames[start:stop], centre)[0] <= 0:
        status = 'unstable'
    return Trim(start, stop, cut, cause, status)


def frozen_inputs(data, base, m, records):
    samples = pl.read_parquet(base / f'{m}-audit.parquet').sort('ts', 'key')
    groups = {key[0]: rows for key, rows in samples.partition_by('segment_id', as_dict=True).items()}
    team_map = read(base / 'groups.tsv').filter(pl.col('match') == m)
    roster = {UUID(p): team for p, team in team_map.select('player', 'team').rows()}
    with np.load(data / 'people-reid/emb' / f'tuned-{m}.npz') as ar:
        idx = {k.split('/', 1)[1][:-4]: i for i, k in enumerate(ar['keys']) if k.startswith(f'{m}/')}
        v = ar['backbone']
    match_vectors = v[list(idx.values())]
    centre = (match_vectors / np.linalg.norm(match_vectors, axis=1, keepdims=True).clip(min=1e-9)).mean(0)
    fragments = {}
    embedded = {}
    first, last = {}, {}
    for r in records.to_dicts():
        s = r['segment_id']
        if r['status'] in {'no_features', 'withheld'}:
            continue
        g = groups[s]
        ids = [i for i, k in enumerate(g['key']) if k in idx]
        if len(ids) != r['frames'] or (r['unguarded'] and len(ids) != len(g)):
            raise ValueError('Stale embedding archive')
        embedded[s] = g[ids] if ids else g.head(0)
        x = v[[idx[k] for k in embedded[s]['key']]]
        fragments[s] = Fragment(s, r['team'], r['start'], r['end'], x)
        if r['status'] in ('early', 'late'):
            (first if r['status'] == 'early' else last)[s] = UUID(r['player'])
    if len(first) != 3 * len(roster) or len(last) != 3 * len(roster):
        raise ValueError('Incomplete gallery')
    return fragments, embedded, first, last, roster, centre


def observations(data, m, active):
    spans = read(data / 'evals/player-identity-v3/replay' / f'{m}-segments.tsv').filter(
        pl.col('segment_id').is_in(active)
    )
    tracks = pl.read_parquet(data / 'evals/player-identity-v1' / f'{m}.parquet')
    linked = (
        tracks.join(spans.select('part', 'first', 'last', 'segment_id'), on='part')
        .filter(pl.col('frame_id').is_between(pl.col('first'), pl.col('last')))
        .sort('ts')
    )
    if linked.n_unique(['segment_id', 'frame_id']) != len(linked):
        raise ValueError('Ambiguous observation')
    return {k[0]: g for k, g in linked.partition_by('segment_id', as_dict=True).items()}


def kept_keys(keys, decision, old_vote, new_vote, minimum=6):
    if (
        decision.status != 'recheck'
        or not old_vote
        or old_vote != new_vote
        or not 0 <= decision.first < decision.stop <= len(keys)
        or decision.stop - decision.first < max(6, minimum)
    ):
        return []
    return keys[decision.first : decision.stop]


def replay(data, base, m, records, minimum=6):
    fs, groups, first, last, roster, centre = frozen_inputs(data, base, m, records)
    raw = matching_suggestions(list(fs.values()), first, last, roster)
    before = {s: str(r.candidate) for s, r in raw.items() if r.candidate}
    expected = {s: p for s, p in records.drop_nulls('unguarded').select('segment_id', 'unguarded').rows()}
    if before != expected:
        raise ValueError('Could not reproduce frozen v4 votes')
    # A missing crop would shift the change index. Refuse to infer across such a gap.
    seen = observations(data, m, list(before))
    cuts = {}
    modified = fs.copy()
    for s in before:
        f = fs[s]
        rows = groups[s]
        if rows.join(seen[s], on=['frame_id', 'part', 'ts'], how='anti').height:
            raise ValueError('Observation not in segment')
        decision = trim(f.frames, centre, rows, seen[s])
        if decision:
            cuts[s] = decision
            if decision.status == 'recheck':
                # Keep the entire occupied time interval for overlap vetoes.
                modified[s] = replace(f, frames=f.frames[decision.first : decision.stop])
    prior_risks = set(
        records.filter((pl.col('status') == 'check_boundary') & pl.col('unguarded').is_not_null())['segment_id']
    )
    if prior_risks != {s for s, c in cuts.items() if c.cause == 'embedding'}:
        raise ValueError('v4 vetoes changed')
    after = matching_suggestions(list(modified.values()), first, last, roster)
    details = []
    keys = []
    for s, c in sorted(cuts.items()):
        g = groups[s]
        new = after[s]
        labels = g['key'].to_list()
        good = set(kept_keys(labels, c, raw[s].candidate, new.candidate, minimum))
        status = 'retained' if good else ('disagreement' if c.status == 'recheck' else c.status)
        if not good and c.status == 'recheck' and c.stop - c.first < minimum:
            status = 'short'
        details.append(
            dict(
                match=m,
                segment_id=s,
                cause=c.cause,
                status=status,
                cut=c.cut,
                n=len(g),
                kept=len(good),
                first=c.first,
                stop=c.stop,
                first_ts=g['ts'][c.first] if good else None,
                last_ts=g['ts'][c.stop - 1] if good else None,
                player=before[s] if good else None,
                similarity=new.similarity if good else None,
                margin=new.margin if good else None,
            )
        )
        for r in g.select('key', 'ts', 'frame_id').to_dicts():
            keys.append(dict(match=m, segment_id=s, **r, suggestion=before[s] if r['key'] in good else None))
    return details, keys


def compare(paired, segments, changes, keys):
    ids = ['match', 'segment_id']
    if paired.n_unique(['match', 'key']) != len(paired) or keys.n_unique(['match', 'key']) != len(keys):
        raise ValueError('Duplicate crop')
    audit = paired.join(segments.select(*ids, 'status'), on=ids, validate='m:1', how='left')
    if audit['status'].null_count():
        raise ValueError('Missing v4 segment')
    held = pl.col('status') == 'manual_hold'
    # Keep both the pre-review and post-review v4 denominators fixed.
    audit = audit.with_columns(pl.when(~held).then(pl.col('guarded')).alias('v4'))
    audit = audit.join(changes.select(*ids, 'cause'), on=ids, validate='m:1', how='left').join(
        keys.select(*ids, 'key', 'suggestion'), on=[*ids, 'key'], validate='m:1', how='left'
    )
    # No new inference for unobserved frames, no propagation from the parent.
    return (
        audit.with_columns(
            pl.when(pl.col('cause').is_not_null()).then(pl.col('suggestion')).otherwise(pl.col('guarded')).alias('v5')
        )
        .drop('suggestion')
        .sort('match', 'key')
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--minimum',
        type=int,
        choices=(6, 12),
        default=6,
        help='Optional final veto on short recovered pieces. Leaves v4 matching unchanged.',
    )
    args = parser.parse_args()
    base = args.data / 'evals/player-identity-v4/result'
    segments = read(base / 'segments.tsv')
    details = []
    keys = []
    for m in segments['match'].unique().sort():
        sub = segments.filter(pl.col('match') == m)
        if set(sub['status']) == {'no_gallery'}:
            print(m, 'no gallery', len(sub))
            continue
        d, k = replay(args.data, base, m, sub, args.minimum)
        print(m, len(d), sum(r['kept'] for r in d))
        details.extend(d)
        keys.extend(k)
    output = args.output
    changes = pl.DataFrame(details)
    selections = pl.DataFrame(keys)
    paired = compare(read(base / 'paired.tsv'), segments, changes, selections)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in [('parts', changes), ('crops', selections), ('paired', paired)]:
        rows.write_csv(output / f'{name}.tsv', separator='\t')
    print(len(paired), [(k, paired[k].count()) for k in ('guarded', 'v4', 'v5')])


if __name__ == '__main__':
    main()
