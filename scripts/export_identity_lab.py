"""Replay selected outer-fold candidates. Export anonymous intervals only. This never updates assignments."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scripts.eval_identity_lab import Evaluation, fit, key, load, predict, samples, teams, views
from scripts.identity_search import grouping_options, stitch_options


def settings(folder, game, kind):
    with (folder / f'selected-{kind}.csv').open() as stream:
        return [r for r in csv.DictReader(stream) if r['game'] == game]


def export(root, games, game):
    folder = root.parent / 'sweep'
    selection = {kind: settings(folder, game, kind) for kind in ('edges', 'groups')}
    out = {}
    train = games.replace(game, '')
    for seg in ('gap', 'raw'):
        chosen = [r for rows in selection.values() for r in rows if r['seg'] == seg]
        if not chosen:
            continue
        models = (
            fit(train, {g: samples(root, g, seg) for g in train})
            if any(r['holdout'] != 'fixed' for r in chosen)
            else {}
        )
        data = load(root, f'{game}-{seg}')
        for letter, side, counts in teams(root, game, seg):
            alias = game + letter
            rows = [r for r in chosen if r['side'] == alias]
            sim = views(side)
            masks = {'fixed': {}}
            if models:
                masks['*'] = predict(models, side, sim)
            ev = Evaluation(counts)
            fragments = [
                dict(track_id=int(data['tid'][i]), start=float(data['t0'][i]), end=float(data['t1'][i]))
                for i in side.ids
            ]
            bundle = {'fragments': fragments, 'edges': {}, 'groups': {}}
            for held, learned in masks.items():
                for kind in selection:
                    needed = {r['config'] for r in rows if r['holdout'] == held and r in selection[kind]}
                    if not needed:
                        continue
                    if kind == 'edges':
                        found = {'current': side.links_baseline()} if 'current' in needed else {}
                        found.update({key(k): v for k, v in stitch_options(side, sim, learned) if key(k) in needed})
                    else:
                        names = {s.split('/')[0] for s in needed}
                        found = {key(k): v for k, v in grouping_options(side, sim, learned, names) if key(k) in needed}
                    for row in rows:
                        if row not in selection[kind] or row['config'] not in needed:
                            continue
                        value = found[row['config']]
                        if kind == 'edges':
                            actual = ev.edges(value)
                            expected = tuple(int(row[k]) for k in ('pairs', 'tp', 'fp', 'unverified'))
                        else:
                            actual = ev.groups(value)[:4]
                            expected = tuple(int(row[k]) for k in ('groups', 'marked', 'mixed', 'wrong'))
                            if np.any(np.triu(side.blocked, 1) & (value[:, None] == value[None, :])):
                                raise ValueError('Simultaneous players in one group')
                        if expected != actual:
                            raise ValueError((alias, row, actual))
                        bundle[kind][row['mode']] = dict(config=row['config'], values=value.tolist())
            out[alias + '-' + seg] = bundle
    path = root.parent / 'proposals'
    path.mkdir(exist_ok=True)
    (path / f'{game}.json').write_text(json.dumps(out, separators=(',', ':')))


if __name__ == '__main__':
    export(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
