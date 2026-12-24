"""Paired V28 / V29 comparison with optional V30 on frozen organizer copies. Never writes to a service."""

import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.eval_chain_preview import confirmed, counts, prepare_review
from scripts.prepare_motion_links import geometry

from aifootball.service.analysis.chain_preview import ChainMatcher
from aifootball.service.analysis.consensus_preview import ConsensusMatcher
from aifootball.service.analysis.hybrid import plan, read_bank, review_folder, team_geometry
from aifootball.service.analysis.stable_preview import StableMatcher, clipped_fraction


class Comparison:
    def __init__(self, snapshot, previous, team, bank, parquet, *, include_consensus=False):
        self.public, self.roster, self.labels, self.truth, tracks, self.groups = prepare_review(
            snapshot, previous, team
        )
        self.bank = bank
        self.team = team
        self.space = team_geometry(parquet, tracks, {})
        video = snapshot['run']['manifest']['source_video']
        clipped = clipped_fraction(geometry(parquet, tracks), video['width'], video['height'])
        self.methods = {
            'v28': ChainMatcher(tracks, bank, self.space),
            'v29': StableMatcher(tracks, bank, self.space, clipped),
        }

        if include_consensus:
            self.methods['v30'] = ConsensusMatcher(tracks, bank, self.space, clipped)

    def predict(self, matcher, reference, anchors):
        selected, proposed, bad, fallback = confirmed(matcher, reference, self.truth, anchors)
        # Match the organizer's profile veto. Use only the original verified triple for
        # rejected profiles. Never query more hidden candidates or silently drop a trial.
        screened = []
        while True:
            visible = {i: o for o, ids in selected.items() for i in ids}
            preview = plan(self.public, self.roster, visible, self.team, None, self.bank, space=self.space)
            missing = selected.keys() - preview['examples'].keys()
            if not missing:
                break
            replace = missing - set(fallback)
            if not replace:
                replace = selected.keys() - set(fallback)
            if not replace:
                raise ValueError('Original triples failed the organizer checks')
            for owner in sorted(replace):
                selected[owner] = reference[owner]
                screened.append(owner)
                fallback.append(owner)
        pred, _ = matcher.resolve(preview, self.groups)
        if not pred.keys() <= matcher.tracks.keys() - visible.keys():
            raise ValueError('Proposal outside held-out tracks')
        test = self.truth.keys() - visible.keys()
        return dict(
            examples=selected,
            proposals=proposed,
            rejected=bad,
            screened=screened,
            fallback=fallback,
            predictions=pred,
            metrics=counts(pred, self.truth, test),
            excluded=sorted(pred.keys() & (self.labels.keys() - self.truth.keys())),
            unknown=sorted(pred.keys() - self.labels.keys()),
        ), test

    def compare(self, reference, swap=None):
        anchors = self.methods['v28'].first_examples(reference)
        common = set(self.truth)
        results = {}
        if swap is not None:
            alternatives = set(reference[swap]) - {anchors[swap]}
            changed = anchors | self.methods['v28'].first_examples({swap: alternatives})
        for name, method in self.methods.items():
            row, hidden = self.predict(method, reference, anchors)
            common.intersection_update(hidden)
            results[name] = row
            if swap is not None:
                alternate, hidden = self.predict(method, reference, changed)
                common.intersection_update(hidden)
                row['alternate'] = alternate['predictions']
                row['alternate_screened'] = alternate['screened']
                row['alternate_examples'] = alternate['examples']
        for row in results.values():
            pred = row['predictions']
            row['common'] = counts(pred, self.truth, common)
            if swap is not None:
                row['changes'] = sum(pred.get(i) != row['alternate'].get(i) for i in common)

        return dict(anchors=anchors, swap=swap, common=len(common), **results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['snapshot', 'previous', 'reference', 'bank', 'attachments', 'trials', 'output']:
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--team', choices=['A', 'B'], required=True)
    parser.add_argument('--swap', action='store_true', help='Also swap one starting example, rotating players by UUID')
    parser.add_argument('--v30', action='store_true', help='Include V30 on the same initial examples')
    args = parser.parse_args()
    with gzip.open(args.snapshot, 'rt') as f:
        snapshot = json.load(f)
    with gzip.open(args.previous, 'rt') as f:
        previous = json.load(f)['run']
    run = snapshot['run']
    key = run['storage_key']
    if not key or Path(key).name != key or key == '..':
        raise ValueError('Invalid storage key')
    comparison = Comparison(
        snapshot,
        previous,
        args.team,
        read_bank(args.bank, SimpleNamespace(**run)),
        review_folder(args.attachments, key) / 'tracks.parquet',
        include_consensus=args.v30,
    )
    reference = json.loads(args.reference.read_text())['examples']
    result = dict(
        source=run['id'],
        revision=run['revision'],
        previous=previous['id'],
        team=args.team,
        primary=comparison.compare(reference),
        trials=[],
    )
    players = sorted(reference)
    for k, trial in enumerate(json.loads(args.trials.read_text())):
        result['trials'].append(comparison.compare(trial, players[k % len(players)] if args.swap else None))
    with gzip.open(args.output, 'xt') as f:
        json.dump(result, f)
    for name in comparison.methods:
        trials = result['trials']
        print(
            name, len(trials), {k: sum(r[name]['metrics'][k] for r in trials) for k in ('correct', 'wrong', 'missed')}
        )


if __name__ == '__main__':
    main()
