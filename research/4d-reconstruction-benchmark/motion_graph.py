"""Directed motion graph from checksum-verified CMU and Eyes, JAPAN captures.

Each node retains a full pose. The search walks only recorded successors,
holds or phase-compatible bridges. All positions are in metres, Y up.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

ACTIONS = ('step', 'run', 'control', 'feint', 'pass', 'shot', 'volley', 'catch', 'rise')
WEIGHT = np.array([0.48, 1.0, 0.88, 0.5, 0.5, 0.4, 0.4, 0.88, 0.88, 0.81, 0.81, 0.51, 0.51])
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
OUT = Path('private/mocap/graph')


def length(a):
    return np.linalg.norm(a, axis=-1)


def unit(a):
    return a / np.maximum(length(a), 1e-8)[..., None]


def recordings(library, scripts):
    # Reuse the local FK readers. Deliberately exclude all animation FBXs.
    sys.path.insert(0, str(scripts.resolve()))
    import football_bank as eyes
    import mocap_bank as cmu

    for mod, folder, ext, reader in [(cmu, 'cmu', '.glb', cmu.read_motion), (eyes, 'football', '.bvh', eyes.read_eyes)]:
        for row in json.loads(mod.MANIFEST.read_text())['files']:
            if folder == 'football' and 'offset' not in row:
                continue
            data = (library / folder / (row['id'] + ext)).read_bytes()
            if mod is cmu:
                cmu.check(data, row['sha256'])
            else:
                eyes.verify(data, row)
            hz, p = reader(data)
            yield (
                dict(source=folder, id=row['id'], kind=row['kind'], sha256=row['sha256'], hz=hz, frames=len(p)),
                p[:, :, [0, 2, 1]],
            )


def mirror(p):
    return p[:, MIRROR] * [-1, 1, 1]


def resample(p, hz, fps):
    t = np.arange(int((len(p) - 1) * fps / hz) + 1) * hz / fps
    lo = t.astype(int)
    return p[lo] + (p[np.minimum(lo + 1, len(p) - 1)] - p[lo]) * (t - lo)[:, None, None]


def describe(p, fps):
    hip = p[:, 7:9].mean(1)
    shoulder = p[:, 1:3].mean(1)
    left = unit((p[:, 7] - p[:, 8]) * [1, 0, 1])
    up = np.broadcast_to([0, 1.0, 0], left.shape)
    axes = np.stack([left, up, np.cross(left, up)], axis=2)
    bone = (
        unit(
            np.concatenate(
                [
                    (p[:, 0] - shoulder)[:, None],
                    (shoulder - hip)[:, None],
                    (p[:, 1] - p[:, 2])[:, None],
                    p[:, 3:7] - p[:, 1:5],
                    p[:, 9:13] - p[:, 7:11],
                    p[:, 15:17] - p[:, 13:15],
                ],
                axis=1,
            )
        )
        @ axes
    )
    velocity = gaussian_filter1d(p, 0.055 * fps, axis=0, order=1, mode='nearest') * fps
    sole_speed = length(velocity[:, 13:17]).reshape(len(p), 2, 2).min(1)
    height = p[:, 13:17, 1].reshape(len(p), 2, 2).min(1)
    contact = np.exp(-np.maximum(0, height - 0.063) * 12 - np.maximum(0, sole_speed - 0.25) * 0.66)
    centre = (velocity[:, 7:9].mean(1)[:, None] @ axes)[:, 0]
    swing = length(velocity[:, 11:13] - velocity[:, 7:9])
    twist = gaussian_filter1d(left, 0.06 * fps, axis=0, order=1, mode='nearest') * fps
    turn = (twist * axes[:, :, 2]).sum(1)
    delta = gaussian_filter1d(bone, 0.045 * fps, axis=0, order=1, mode='nearest') * fps
    feat = np.column_stack(
        [
            (bone * WEIGHT[None, :, None]).reshape(len(p), -1),
            0.043 * np.clip(delta[:, 3:11].reshape(len(p), -1), -10, 10),
            0.68 * contact,
            0.28 * np.clip(centre, -6, 6),
            0.105 * np.clip(turn, -6, 6),
            0.115 * np.clip(swing, 0, 9),
            1.6 * hip[:, 1],
        ]
    )
    return feat.astype('f'), bone.astype('f'), axes, contact, swing, length(centre), abs(turn)


def action_features(contact, swing, speed, turn, kind):
    # A kick clip may also contain a long return to rest. Condition the
    # action prior on its instantaneous phase and which foot is swinging.
    active = np.clip((swing - 0.55) / 4.0, 0, 1) * (1 - 0.68 * contact)
    weights = np.zeros((len(speed), len(ACTIONS)))
    k = ACTIONS.index('shot' if kind == 'kick' else kind)
    weights[:, k] = 0.22 + 0.78 * np.maximum(active.max(1), np.clip(speed / 3, 0, 1))
    if kind in ('rise', 'catch'):
        weights[:, k] = 0.8
    weights[:, 0] = np.maximum(weights[:, 0], np.clip(1 - speed / 3, 0, 1) * 0.84)
    weights[:, 1] = np.maximum(weights[:, 1], np.clip((speed - 1) / 2.8, 0, 1))
    weights[:, 3] = np.maximum(weights[:, 3], np.clip(turn / 4, 0, 1) * 0.65)
    return np.column_stack([weights, active]).astype('f')


def transitions(x, bone, contact, clip, k=8):
    n = len(x)
    if n < 2:
        raise ValueError('Need a sequence of poses')
    k = min(k, n)
    node = np.arange(n)
    successor = np.minimum(node + 1, n - 1)
    end = clip[successor] != clip
    successor[end] = node[end]
    # Compress only the candidate index. Validate each bridge against the
    # original full pose, derivatives, support and current clip phase.
    _, axes = np.linalg.eigh(np.cov(x.T))
    index = x @ axes[:, -10:]
    tree = cKDTree(index)
    edges = np.broadcast_to(node[:, None], (n, 2 + k)).copy()
    cost = np.full(edges.shape, np.inf, dtype='f')
    edges[:, 0] = successor
    cost[:, 0] = np.where(successor == node, 0.65, 0.0)
    cost[:, 1] = 0.19 + 0.45 * np.minimum(1, length(x[successor] - x))
    for start in range(0, n, 512):
        src = node[start : start + 512, None]
        nxt = successor[src]
        near = tree.query(index[nxt[:, 0]], k=min(90, n), workers=2)[1]
        dist = length(x[nxt] - x[near])
        mask = ((clip[near] != clip[src]) | (abs(near - src) > 10)) & (dist < 1.38)
        mask &= abs(contact[nxt] - contact[near]).max(-1) < 0.43
        mask &= length(bone[nxt] - bone[near]).max(-1) < 0.59
        mask &= length(bone[src] - bone[near]).max(-1) < 0.66
        dist[~mask] = np.inf
        take = np.argsort(dist, axis=1)[:, :k]
        edges[src[:, 0], 2:] = np.take_along_axis(near, take, axis=1)
        cost[src[:, 0], 2:] = 0.48 + 1.25 * np.take_along_axis(dist, take, axis=1) ** 2
    return edges.astype('i'), cost


def build(rows, fps):
    values = []
    for i, (meta, raw) in enumerate(rows):
        p = resample(raw, meta['hz'], fps)
        for flip, track in enumerate((p, mirror(p))):
            x, b, _, c, w, s, t = describe(track, fps)
            values.append(
                (
                    x,
                    b,
                    c,
                    action_features(c, w, s, t, meta['kind']),
                    np.full(len(x), 2 * i + flip, 'i'),
                    np.arange(len(x), dtype='i'),
                )
            )
    x, b, c, a, clip, tick = [np.concatenate(parts) for parts in zip(*values, strict=True)]
    edge, penalty = transitions(x, b, c, clip)
    return dict(x=x, bone=b, action=a, clip=clip, tick=tick, edge=edge, penalty=penalty)


def tracks(info, hip):
    frame, _, actor, team, _ = info.T
    order = np.lexsort((frame, actor))
    a, b = order[:-1], order[1:]
    ok = (actor[a] == actor[b]) & (team[a] == team[b]) & (frame[b] == frame[a] + 1) & (length(hip[b] - hip[a]) < 0.7)
    return np.split(order, np.flatnonzero(~ok) + 1)


def intent(p, ball, fps, swing, speed, turn, ground):
    # All labels are soft evidence, never assumed manual event annotations.
    # A pass, shot and trap have different outgoing ball speeds.
    feet = p[:, 13:17].reshape(len(p), 2, 2, 3)
    gap = length(feet - ball[:, None, None]).min(1)
    near = np.clip((0.78 - gap) / 0.56, 0, 1)
    later = np.minimum(np.arange(len(p)) + max(1, round(0.16 * fps)), len(p) - 1)
    away = length(ball[later] - ball) / 0.16
    away = np.where(away > 45, 0, away)
    kick = np.clip((away - 3) / 6.0, 0, 1)
    shot = np.clip((away - 9) / 6.0, 0, 1)
    high = np.clip((ball[:, 1] - 0.3) / 0.55, 0, 1)
    hands = length(p[:, 5:7] - ball[:, None]).min(1)
    catch = np.clip((1.0 - hands) / 0.7, 0, 1) * np.clip(ball[:, 1] * 2, 0, 1)
    touch = near.max(1)
    feat = np.column_stack(
        [
            np.zeros((len(p), 2)),
            touch * (1.0 - kick),
            touch * np.clip(turn / 3, 0, 1),
            touch * kick * (1 - shot),
            touch * shot,
            touch * high,
            catch,
            ground,
            near,
        ]
    )
    feat = gaussian_filter1d(feat, 0.105 * fps, axis=0, mode='nearest')
    free = 1 - np.maximum.reduce([feat[:, 2:9].max(1), feat[:, 9:].max(1)])
    feat[:, 0] = np.clip(1 - speed / 2.5, 0, 1) * free * 0.45
    feat[:, 1] = np.clip((speed - 1) / 2.5, 0, 1) * free
    feat[:, 3] += np.clip(turn / 4, 0, 1) * free * 0.45
    feat[:, 9:] *= 0.42 + 0.58 * np.clip(swing / 3, 0, 1)
    return feat.astype('f')


def walk(bank, x, w, width=48):
    """Beam Viterbi with one backpointer per destination and explicit edges."""
    edge, penalty, ref, action = (bank[k] for k in ('edge', 'penalty', 'x', 'action'))
    states = np.arange(len(ref))
    score = np.zeros(len(ref))
    prev = np.zeros(len(ref), int)
    path = []
    for j in range(len(x)):
        if j:
            costs = (score[:, None] + penalty[states]).ravel()
            target = edge[states].ravel()
            # Stable cheapest incoming edge per node.
            idx = costs.argsort(kind='stable')
            idx = idx[np.isfinite(costs[idx])]
            states, first = np.unique(target[idx], return_index=True)
            keep = idx[first]
            prev = keep // edge.shape[1]
            score = costs[keep]
        residual = ref[states] - x[j]
        score += np.einsum('ij,ij->i', residual, residual) - 1.75 * (action[states] @ w[j])
        cut = min(width, len(score))
        top = np.argpartition(score, cut - 1)[:cut]
        states = states[top]
        score = score[top]
        path.append((states, prev[top]))
    i = score.argmin()
    out = []
    for nodes, parent in reversed(path):
        out.append(nodes[i])
        i = parent[i]
    return np.asarray(out[::-1], dtype='i')


def match(bank, p, info, ball, fps):
    target = np.empty_like(p[:, :13])
    intent_rows = np.zeros((len(p), len(ACTIONS) + 2), 'f')
    path = np.full(len(p), -1, 'i')
    transition = np.full(len(p), -1, 'i')
    for ix in tracks(info, p[:, 7:9].mean(1)):
        x, _, basis, _, swing, speed, turn = describe(p[ix], fps)
        w = intent(p[ix], ball[info[ix, 0]], fps, swing, speed, turn, info[ix, 4])
        states = walk(bank, x, w)
        path[ix] = states
        intent_rows[ix] = w
        target[ix] = bank['bone'][states] @ basis.transpose(0, 2, 1)
        links = (bank['edge'][states[:-1]] == states[1:, None]) & np.isfinite(bank['penalty'][states[:-1]])
        if not links.any(1).all():
            raise ValueError('Unreachable transition')
        transition[ix[1:]] = links.argmax(1)
    return target, dict(node=path, transition=transition, weights=intent_rows)


if __name__ == '__main__':
    os.umask(0o077)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = list(recordings(Path(sys.argv[1]) / 'mocap-library', Path(sys.argv[2])))
    if len(rows) != 46:
        raise ValueError('Different source library')
    (OUT / 'sources.json').write_text(json.dumps([m for m, _ in rows], indent=2))
    for fps in (25, 30):
        result = build(rows, fps)
        np.savez(OUT / f'bank{fps}.npz', **result)
        print(fps, len(result['x']), np.isfinite(result['penalty'][:, 2:]).sum(), flush=True)
