"""Load private evaluation labels only for the historical comparison."""

import csv
import json
from pathlib import Path

from data18 import E, V

with (V / 'score.csv').open(encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))
previous = json.loads((V / 'preview.json').read_text())
baseline = {n: d['candidate'] for n, d in enumerate(previous, 1) if d['accept']}
labels = json.loads(Path('../contacts-v18/validation.json').read_text())
gold = {int(k): v for k, v in labels['gold'].items()}
unresolved = set(labels['unresolved'])
wrong_pairs = {tuple(pair) for pair in labels['wrong']}
if gold.keys() & unresolved or gold.keys() | unresolved != {
    n for n, row in enumerate(rows, 1) if row['video'] == 't' and row['status'] == 'review'
}:
    raise ValueError('Incomplete or conflicting labels')
if [a['id'] for a in rows] != [a['id'] for a in E] or [a['id'] for a in previous] != [a['id'] for a in E]:
    raise ValueError('Mismatched episode order')


def classify(n, j):
    if j < 0:
        return 'skip'
    if rows[n - 1]['status'] != 'review':
        return 'unknown'
    v = rows[n - 1]['video']
    if v == 't':
        if n in unresolved:
            return 'wrong' if (n, j) in wrong_pairs else 'unknown'
        return 'fixed' if gold[n] == j else 'wrong'
    return {'f': 'false', 'u': 'unknown', 'o': 'other', 'x': 'other'}[v]
