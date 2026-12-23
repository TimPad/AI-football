"""Offline simulation of a few verified exemplars per player. Never exports roster assignments."""

import csv
import sys
from pathlib import Path

import numpy as np
from scripts.eval_identity_lab import fit, predict, reliable, samples, teams, views


def exemplars(counts, length, k):
    """Simulated user action: supply up to k long, fully annotated pure clips per represented ID."""
    labels = reliable(counts)
    complete = counts.sum(1) == length
    chosen = {}
    for player in np.unique(labels[complete & (labels >= 0)]):
        ids = np.flatnonzero(complete & (labels == player))
        chosen[player] = ids[np.argsort(-length[ids], kind='stable')[:k]]
    return chosen


def assign(scores, banned, chosen, method):
    """Keep exemplars fixed, do not propagate an unconfirmed prediction as a new exemplar."""
    evidence = []
    for ids in chosen.values():
        sub = scores[:, ids]
        value = sub.max(1) if method == 'best' else sub.mean(1)
        evidence.append(np.where(banned[:, ids].any(1), -np.inf, value))
    table = np.stack(evidence, axis=1)
    table[np.concatenate(list(chosen.values()))] = -np.inf
    top = table.argmax(1)
    win = table.max(1)
    table[np.arange(len(top)), top] = -np.inf
    margin = win - np.maximum(table.max(1), 0)
    return np.array(list(chosen))[top], win, margin


def audit(side, counts, chosen, scores):
    seeds = np.concatenate(list(chosen.values()))
    total = counts.sum() - counts[seeds].sum()
    for name, matrix in scores.items():
        for method in ('best', 'mean') if max(map(len, chosen.values())) > 1 else ('best',):
            pid, win, margin = assign(matrix, side.blocked, chosen, method)
            order = np.argsort(-win, kind='stable')
            for delta in (0.0, 0.05, 0.15, 0.3):
                # Thresholds share the same descending pass. Accepted spans must not conflict.
                remaining = np.ones(len(win), bool)
                accepted = []
                for idx in order:
                    if win[idx] < 0.15:
                        break
                    if remaining[idx] and margin[idx] >= delta:
                        accepted.append(idx)
                        remaining[(pid == pid[idx]) & side.blocked[idx]] = False
                ids = np.asarray(accepted, int)
                for cut in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.9, 0.95, 0.98):
                    use = ids[win[ids] >= cut]
                    hit = counts[use, pid[use]].sum()
                    covered = counts[use].sum()
                    yield (name, method, delta, cut, len(seeds), len(use), total, covered, hit)


def run(root, games, game):
    others = games.replace(game, '')
    model = fit(others, {g: samples(root, g, 'raw') for g in others})
    with (root.parent / 'sweep' / f'seeds-{game}.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ['side', 'k', 'score', 'method', 'margin', 'cut', 'seeds', 'predicted', 'total', 'covered', 'correct']
        )
        both = list(teams(root, game, 'raw'))
        # A player can seed only one side. The longest verified example decides which.
        owners = {}
        for letter, side, counts in both:
            for pid, idx in exemplars(counts, side.length, 1).items():
                owners[pid] = max(owners.get(pid, (0, '')), (int(side.length[idx[0]]), letter))
        for letter, side, counts in both:
            if counts.sum() < 0.25 * side.length.sum():
                continue
            sim = views(side)
            scores = {key: sim[key] for key in ('siglip', 'dino', 'osnet', 'combined', 'reciprocal')}
            scores.update(predict(model, side, sim))
            scores['vote'] = 0.6 * scores['boost'] + 0.4 * scores['linear']
            for k in (1, 2, 3, 5):
                chosen = {p: ix for p, ix in exemplars(counts, side.length, k).items() if owners[p][1] == letter}
                for row in audit(side, counts, chosen, scores):
                    writer.writerow([game + letter, k, *row])


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
