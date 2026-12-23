"""Cross-fit neural reassociation on anonymous match packs. One calibration model for future games."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from aifootball.perception.neural_crossings import (
    IdentityMetric,
    change_head,
    crossing_inputs,
    fit_change_head,
    fit_metric,
    predict_changes,
    trajectory_scores,
)


def pack(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def fold(training, target, device):
    if target is not None and target in training:
        raise ValueError('The test recording must not be a training example')
    raw = {n: pack(Path('inputs') / (n + '-raw.npz')) for n in training}
    examples = {n: pack(Path('inputs') / (n + '-train.npz')) for n in training}
    vectors = {n: np.load(n + '.emb.npy') for n in training}
    model = fit_metric([(vectors[n], examples[n]['labels'], raw[n]['quality']) for n in training], device)
    parts = []
    for n in training:
        scores = trajectory_scores(model, vectors[n], raw[n], device)
        x, _ = crossing_inputs(raw[n], scores)
        parts.append((x, examples[n]['y'], raw[n]['ids'], raw[n]['ts']))
    heads = [fit_change_head(parts, device, seed=seed) for seed in [91, 147, 226]]
    weights = dict(
        metric=model.state_dict(),
        heads=[(net.state_dict(), mean, std) for net, mean, std in heads],
        training=training,
        steps=520,
        seed=91,
    )
    return weights


def run(weights, test, device):
    if test in weights['training']:
        raise ValueError('Refusing to evaluate on training data')
    model = IdentityMetric().to(device)
    model.load_state_dict(weights['metric'])
    source = pack(Path('inputs') / (test + '-raw.npz'))
    signal = trajectory_scores(model.eval(), np.load(test + '.emb.npy'), source, device)
    x, details = crossing_inputs(source, signal)
    result = []
    for params, mean, std in weights['heads']:
        net = change_head(x.shape[1]).to(device)
        net.load_state_dict(params)
        result.append(predict_changes((net.eval(), mean, std), x))
    return dict(**details, score=np.mean(result, axis=0), spread=np.std(result, axis=0), row=source['ix'])


def digest(n):
    with Path(n + '.emb.npy').open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('games', nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--predict', type=Path, help='Apply a previously fitted model')
    parser.add_argument('--only', nargs='+', help='Fit these held-out games or the final model')
    args = parser.parse_args()
    if any(not n.isidentifier() or n == 'final' for n in args.games):
        parser.error('Invalid game key')
    if args.only and not set(args.only) <= set(args.games + ([] if args.predict else ['final'])):
        parser.error('Unknown target')
    args.output.mkdir(exist_ok=True)
    sources = {}
    for n in args.games:
        with np.load(Path('inputs') / (n + '-raw.npz'), allow_pickle=False) as archive:
            if 'source_sha256' in archive:
                sources[n] = str(archive['source_sha256'].item())
    if len(set(sources.values())) != len(sources):
        raise ValueError('Duplicate video input')
    hashes = {n: digest(n) for n in args.games}
    if len(set(hashes.values())) != len(args.games):
        raise ValueError('Duplicate recording')
    device = torch.device('cuda')
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    for test in args.only or (args.games if args.predict else [*args.games, 'final']):
        if args.predict:
            w = torch.load(args.predict, map_location=device, weights_only=True)
        else:
            training = [n for n in args.games if n != test]
            print('training', training, 'held out', test, flush=True)
            w = fold(training, test, device)
            w['hashes'] = [hashes[n] for n in training]
            w['sources'] = [sources[n] for n in training if n in sources]
            with (args.output / (test + '.pt')).open('xb') as f:
                torch.save(w, f)
            if test == 'final':
                continue
        if hashes[test] in w['hashes'] or sources.get(test) in w.get('sources', []):
            raise ValueError('Recording reused in evaluation')
        out = run(w, test, device)
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ValueError('Unstable predictions')
        report = dict(
            training=w['training'],
            test=test,
            observations=len(out['row']),
            peak=int(torch.cuda.max_memory_allocated() // 1000000),
            pairs=int((out['paired'] > 0).sum()),
        )
        with (args.output / (test + '.npz')).open('xb') as f:
            np.savez_compressed(f, **out)
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
