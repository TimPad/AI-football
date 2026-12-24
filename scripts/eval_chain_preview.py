"""Offline evaluation of proposed examples and whole chains. No service connection or write-back."""

import argparse
import gzip
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from aifootball.service.analysis.chain_preview import ChainMatcher, frozen_chains
from aifootball.service.analysis.hybrid import plan, read_bank, review_folder, team_geometry


def counts(pred, truth, ids):
    good = sum(pred.get(i) == truth[i] for i in ids)
    taken = len(ids & pred.keys())
    return dict(correct=good, wrong=taken - good, missed=len(ids) - taken)


def prepare_review(snapshot, previous, team):
    run = snapshot['run']
    if (
        not run['side_map_verified']
        or not previous['side_map_verified']
        or run['match_id'] != previous['match_id']
        or run['side_map'] != previous['side_map']
        or run['manifest']['source_video']['sha256'] != previous['manifest']['source_video']['sha256']
        or datetime.fromisoformat(previous['created_at']) >= datetime.fromisoformat(run['created_at'])
    ):
        raise ValueError('Need an earlier, matching source from before identity review')
    tracks = team_tracks(run, team)
    if run['tracks'].get('manual_hybrid', {}).get(team, {}).get('auto'):
        raise ValueError('Automatic assignments cannot serve as reference labels')
    roster = snapshot['context']['rosters'] + run['tracks'].get('manual_roster', [])
    labels = {int(i): row['player_id'] for i, row in snapshot['ass'].items() if int(i) in tracks}
    truth = {i: o for i, o in labels.items() if o}
    groups = frozen_chains(previous['tracks'], tracks)
    public = SimpleNamespace(
        tracks={'tracks': list(tracks.values())},
        revision=run['revision'],
        side_map=run['side_map'],
        absent_players=run['absent_players'],
    )
    return public, roster, labels, truth, tracks, groups


def confirmed(matcher, reference, truth, anchors=None):
    if set(reference) != set(truth.values()) or any(
        len(v) != 3 or len(set(v)) != 3 or any(truth.get(i) != o for i in v) for o, v in reference.items()
    ):
        raise ValueError('Reference triples do not match the reviewed players')
    # First simulate one human example per player. No candidate can see the evaluation labels.
    anchors = matcher.first_examples(reference) if anchors is None else anchors
    proposals = matcher.suggest(anchors)
    # Simulate explicit confirmation. Report mistakes; no retries using the ground truth.
    bad = [i for o, ids in proposals.items() for i in ids[1:] if truth.get(i) != o]
    fallback = [o for o in reference if o not in proposals or set(proposals[o]).intersection(bad)]
    selected = {o: reference[o] if o in fallback else proposals[o] for o in reference}
    return selected, proposals, bad, fallback


def benchmark(snapshot, previous, team, reference, bank, space):
    run = snapshot['run']
    public, roster, labels, truth, tracks, groups = prepare_review(snapshot, previous, team)
    matcher = ChainMatcher(tracks, bank, space)
    selected, proposals, bad, fallback = confirmed(matcher, reference, truth)
    variants = {}

    def evaluate(name, examples):
        disclosed = {i: o for o, ids in examples.items() for i in ids}
        preview = plan(public, roster, disclosed, team, examples, bank, space=space)
        singles = {row['track_id']: row['player_id'] for row in preview['accepted']}
        joined, audit = matcher.resolve(preview, groups)
        automatic, _ = matcher.resolve(preview, [])
        test = truth.keys() - disclosed.keys()
        for suffix, pred in [('single', singles), ('chain', joined), ('no_prior', automatic)]:
            if not pred.keys() <= tracks.keys() - disclosed.keys():
                raise ValueError('Unexpected proposal')
            variants[name + '_' + suffix] = dict(
                predictions=pred,
                metrics=counts(pred, truth, test),
                excluded=sorted(pred.keys() & (labels.keys() - truth.keys())),
                unknown=sorted(pred.keys() - labels.keys()),
            )
        return test, audit

    before, _ = evaluate('original', reference)
    after, audit = evaluate('selected', selected)
    common = before & after
    for v in variants.values():
        v['common'] = counts(v['predictions'], truth, common)
    return dict(
        source=run['id'],
        revision=run['revision'],
        frozen=previous['id'],
        team=team,
        examples=selected,
        reference=reference,
        proposals=proposals,
        bad_examples=bad,
        fallback=fallback,
        tested=len(after),
        common=len(common),
        groups=len(groups),
        variants=variants,
        audit=audit,
    )


def team_tracks(run, team):
    return {
        t['track_id']: t for t in run['tracks']['tracks'] if t['team'] == team and t['role'] in ('player', 'goalkeeper')
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['snapshot', 'previous', 'reference', 'bank', 'attachments', 'output']:
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--trials', type=Path, help='Optional JSON list of additional verified triple maps')
    parser.add_argument('--team', choices=['A', 'B'], required=True)
    args = parser.parse_args()
    with gzip.open(args.snapshot, 'rt') as f:
        snapshot = json.load(f)
    with gzip.open(args.previous, 'rt') as f:
        previous = json.load(f)['run']
    run = snapshot['run']
    storage = run['storage_key']
    if not storage or Path(storage).name != storage or storage == '..':
        raise ValueError('Invalid storage key')
    reference = json.loads(args.reference.read_text())['examples']
    bank = read_bank(args.bank, SimpleNamespace(**run))
    space = team_geometry(review_folder(args.attachments, storage) / 'tracks.parquet', team_tracks(run, args.team), {})
    result = benchmark(snapshot, previous, args.team, reference, bank, space)
    if args.trials:
        result['trials'] = []
        for extra in json.loads(args.trials.read_text()):
            trial = benchmark(snapshot, previous, args.team, extra, bank, space)
            result['trials'].append(
                dict(
                    proposed=len(trial['proposals']),
                    bad=len(trial['bad_examples']),
                    fallback=len(trial['fallback']),
                    scores={
                        k: {
                            'metrics': v['metrics'],
                            'common': v['common'],
                            'excluded': len(v['excluded']),
                            'unknown': len(v['unknown']),
                        }
                        for k, v in trial['variants'].items()
                    },
                )
            )
    with args.output.open('x') as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
    for name, v in result['variants'].items():
        print(name, v['metrics'], 'common', v['common'], 'outside', len(v['excluded']), len(v['unknown']))
    print('Examples needing correction:', len(result['bad_examples']), 'fallback profiles:', len(result['fallback']))


if __name__ == '__main__':
    main()
