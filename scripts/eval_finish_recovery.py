"""Score a private action ledger against a video review of the same run.

A goal is keyed by its scoreboard change, never by the prediction's shot time.
Only reviewed negatives count as false alarms. Surface every unreviewed output.
"""

import argparse
import json
from collections import Counter
from pathlib import Path


def _actor(ref, predicted, field, time, tolerance, status, *, valid_play=True):
    if status in ('uncertain', 'missing_video'):
        return 'uncertain'
    if status not in ('yes', 'no'):
        raise ValueError('Unknown review status')
    if predicted.get(field) is None:
        return 'miss' if status == 'yes' else 'none'
    if status == 'no' or not valid_play:
        return 'fp'
    if predicted[field] not in (ref[field], *ref.get(field + '_alt', ())):
        return 'fp'
    return 'tp' if abs(predicted[time] - ref[time]) <= tolerance else 'fp'


def compare(ledger, review):
    if not ledger.get('run_id') or review['run_id'] != ledger['run_id']:
        raise ValueError('Review belongs to another run')
    results = []
    goals = [
        dict(
            side=r['side'],
            board_ms=r['board_ms'],
            ms=r['at_ms'],
            scorer=r['track_id'],
            assist=r['assist_track_id'],
            assist_ms=r['assist_ms'],
        )
        for r in ledger['finish_review']
    ]
    saves = [
        dict(side=r['side'], ms=r['start_ms'], track=r['track_id'])
        for r in ledger['rows']
        if r['kind'] == 'save' and not r['skip']
    ]
    for ref in review['rows']:
        kind, side = ref['kind'], ref['side']
        if kind == 'goal':
            hits = [r for r in goals if r['side'] == side and r['board_ms'] == ref['board_ms']]
        elif kind == 'save':
            hits = [r for r in saves if r['side'] == side and abs(ref['ms'] - r['ms']) <= 350]
        else:
            raise ValueError('Unknown reference event')
        if len(hits) > 1:
            raise ValueError('Ambiguous review match')
        pred = hits[0] if hits else {}
        if pred:
            (goals if kind == 'goal' else saves).remove(pred)
        item = dict(kind=kind, side=side, ms=ref['ms'], predicted=pred)
        if kind == 'goal':
            item['scorer'] = _actor(ref, pred, 'scorer', 'ms', 1000, ref.get('scorer_status', 'yes'))
            item['assist'] = _actor(
                ref, pred, 'assist', 'assist_ms', 1500, ref['assist_status'], valid_play=item['scorer'] == 'tp'
            )
        else:
            status = ref['status']
            item['save'] = (
                ('tp' if pred else 'miss')
                if status == 'yes'
                else ('fp' if pred else 'none')
                if status == 'no'
                else 'uncertain'
            )
            item['keeper'] = _actor(ref, pred, 'track', 'ms', 350, status)
        results.append(item)
    return dict(
        rows=results,
        unreviewed=dict(goals=goals, saves=saves),
        sides={
            side: {
                k: dict(Counter(r[k] for r in results if r['side'] == side and k in r))
                for k in ('scorer', 'assist', 'save', 'keeper')
            }
            for side in ('home', 'away')
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('ledger', 'review', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.ledger.read_bytes()), json.loads(args.review.read_bytes()))
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    if any(result['unreviewed'].values()):
        raise SystemExit('Additional candidates need video review')


if __name__ == '__main__':
    main()
