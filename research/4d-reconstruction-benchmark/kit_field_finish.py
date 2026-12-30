"""Second pass. Condition on actual mocap clips and on the pretrained HuMoR transition."""

from functools import lru_cache

import numpy as np
from kit_balance import assets
from kit_direction import optimize, tensor
from kit_field_fit import blocks, scene
from kit_humor import ORDER, Humor, predict
from kit_motion import norm, segments, smooth, unit
from motion_graph import describe, intent, walk


@lru_cache(maxsize=2)
def library(local, fps):
    with np.load(local / f'mocap/graph/bank{fps}.npz') as bank:
        return dict(bank)


@lru_cache(maxsize=1)
def network(path):
    return Humor(path)


def analogs(track, model, bank, ball, fps):
    p = track[:, :, :, 3]
    coords = p[:, [14, 10, 18, 9, 17, 8, 16, 3, 7, 2, 6, 1, 5, 1, 5, 0, 4]].copy()
    coords[:, 0] = 0.5 * (p[:, 12] + p[:, 14])
    for side, j in enumerate([1, 5]):
        skin = track[:, j] @ model.inv[model.bones.index(j)]
        sign = 1 - side * 2
        for n, x, z in [(13, 0.166, -0.084), (15, 0.19, 0.123)]:
            coords[:, n + side] = skin @ np.array([sign * x, 0.014, z, 1.0])
    x, _, basis, _, swing, speed, turn = describe(coords, fps)
    cues = intent(coords, ball, fps, swing, speed, turn, p[:, 23, 1] < 0.69)
    # Limit the influence of a diverged path. Match each short window using
    # only valid edges. Smooth the soft targets at the re-entry points.
    indices = np.concatenate(
        [walk(bank, x[idx], cues[idx]) for idx in np.array_split(np.arange(len(x)), max(1, round(len(x) / fps)))]
    )
    rot = bank['bone'][indices] @ basis.transpose(0, 2, 1)
    target = unit(smooth(rot[:, 3:11], fps * 0.065))
    error = norm(x - bank['x'][indices])
    affinity = np.clip(1.45 - 0.43 * error, 0.09, 1.0)
    return target, affinity, bank['x'][indices, 63:65], bank['clip'][indices], indices


class Prior:
    def __init__(self, model, bank, net, ball, fps):
        self.model = model
        self.bank = bank
        self.net = net
        self.ball = ball
        self.fps = fps

    def __call__(self, trial, phase):
        delta, c = predict(self.net, trial, self.model, self.fps)
        target, confidence, plant, clips, nodes = analogs(trial, self.model, self.bank, self.ball, self.fps)
        self.log = (clips, nodes, c, delta, confidence)
        near = np.maximum(c[:, 3:5], c[:, 5:7])
        # Do not let a network overrule a clear support, or attach a flying leg.
        prior = 0.7 * near[:-1] + 0.3 * plant[1:]
        phase[0].mul_(tensor(0.81 + 0.37 * prior))
        chain = [9, 17, 8, 16, 2, 6, 1, 5]
        start = [10, 18, 9, 17, 3, 7, 2, 6]
        p = trial[:, :, :, 3]
        lengths = norm(p[:, chain] - p[:, start])
        goal = tensor(target * lengths[..., None])
        factor = tensor((0.4 + 0.6 * confidence)[:, None, None])
        # Penalize inconsistent relative movement, preserving the actual root path.
        take = [4, 5, 7, 8, 15, 18, 19, 20, 21]
        joints = ORDER[take].tolist()
        mean = delta[:-1, take] - delta[:-1, :1]
        dv = np.diff(p[:, joints] - p[:, 23:24], axis=0)
        expected = tensor(dv + np.clip(mean - dv, -0.056, 0.056))
        activity = tensor((0.65 * near + 0.35 * plant).clip(0, 1))

        def loss(points, height):
            parts = points[:, chain] - points[:, start]
            relative = points[:, joints] - points[:, 23:24]
            velocity = relative.diff(dim=0)
            return (
                ((parts - goal) * factor / 0.265).square().sum()
                + ((velocity - expected) / 0.052).square().sum()
                + ((activity * height) / 0.06).square().sum()
            )

        return loss


def finish(local, base, work, mesh, k):
    folder = work / 'prior'
    path = folder / f'{k}.npz'
    if path.exists():
        return
    model, pair, _ = assets(local, mesh)
    m, w, cam, samples, ball, fps = scene(local, base, work, k)
    bank = library(local, fps)
    net = network(work / 'best.pth')
    with np.load(work / 'work' / f'{k}.npz') as init:
        seed, groups = init['state'], init['groups']
    plans = list(blocks(m, w, cam, samples, fps))
    src = w.copy()
    valid = np.zeros(len(w), bool)
    node = np.full(len(w), -1)
    clips = node.copy()
    contact = np.zeros((len(w), 9))
    forecast = np.zeros((len(w), 22, 3))
    quality = np.zeros(len(w))
    for (ids, count), (first, size, bad, n) in zip(plans, groups, strict=True):
        assert ids[0] == first and len(ids) == size and count == bad
        prior = Prior(model, bank, net, ball[ids], fps)
        result, _, _, cost = optimize(
            src[ids],
            model,
            pair,
            cam[ids],
            samples[:, ids],
            ball[ids],
            fps,
            iterations=int(n),
            seed=seed[ids].ravel(),
            prior=prior,
        )
        if not np.isfinite(result).all() or not np.isfinite(cost):
            raise ValueError(k)
        w[ids] = result
        valid[ids] = True
        clips[ids], node[ids], contact[ids], forecast[ids], quality[ids] = prior.log
    # Estimate transition and support for short tracks and falls too.
    # No upright joint limits imposed on ground recoveries.
    for track in segments(m, src):
        if valid[track].all():
            continue
        miss = track[~valid[track]]
        delta, prob = predict(net, src[track], model, fps)
        forecast[miss] = delta[~valid[track]]
        contact[miss] = prob[~valid[track]]
        if len(track) > 1:
            _, aff, _, clip, nd = analogs(src[track], model, bank, ball[track], fps)
            clips[miss], node[miss], quality[miss] = [v[~valid[track]] for v in [clip, nd, aff]]
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez(
            f,
            w=w.astype('<f4'),
            valid=valid,
            clip=clips,
            node=node,
            confidence=quality.astype('f'),
            forecast=forecast.astype('f'),
            contact=contact.astype('f'),
        )
    path.with_suffix('.tmp').replace(path)
    print(k, len(groups), len(w), sum(valid), sum(clips >= 52), flush=True)
