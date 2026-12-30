"""Sample the same linked actor across frames. No face or identity matching."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

# Names are internal review codes. Only RGB and geometric parameters are exported.
COLORS = {
    'k': '151923',
    'n': '162751',
    'b': '224fa5',
    'c': '30bbcc',
    'v': 'acbb32',
    'g': '066852',
    'l': '22d74a',
    'w': 'f2f1e9',
    's': 'a9b5bf',
    'r': 'd71932',
    'd': '841e36',
    'o': 'ff6015',
    'a': 'ff9409',
    'y': 'fbe82d',
    'p': '723b83',
    'z': '727984',
}


def color(rgb):
    rgb = np.round(rgb).astype('uint8')
    h, s, v = cv.cvtColor(rgb.reshape(-1, 1, 3), cv.COLOR_RGB2HSV).reshape(-1, 3).astype(float).T
    # Hue is stable in the dim hall, except in very dark fabric.
    codes = np.select(
        [
            v < 41,
            (v < 82) & (s < 67),
            (v < 95) & (h > 91) & (h < 132) & (s > 75),
            (s < 62) & (v > 140),
            (s < 60) & (v > 90),
            s < 64,
            (h < 8) | (h >= 169),
            h < 18,
            h < 24,
            h < 37,
            h < 85,
            h < 102,
            h <= 131,
        ],
        ['k', 'k', 'n', 'w', 's', 'k', 'r', 'o', 'a', 'y', 'g', 'c', 'b'],
        default='p',
    )
    codes[(codes == 'g') & (v > 125)] = 'l'
    codes[(codes == 'r') & (v < 86)] = 'd'
    return codes


def track_groups(meta, frames):
    """Split only at a change between different confirmed roster assignments."""
    out = np.empty(len(meta), int)
    cursor = 0
    for actor in np.unique(meta[:, 2]):
        ix = np.flatnonzero(meta[:, 2] == actor)
        tag = None
        last = 0
        out[ix] = cursor
        for j, i in enumerate(ix):
            f, slot = meta[i, :2]
            label = frames[f].get('tags', {}).get(str(slot))
            if label is None:
                continue
            if tag is not None and tag != label:
                cursor += 1
                out[ix[(j + last + 1) // 2 :]] = cursor
            tag = label
            last = j
        cursor += 1
    return out


def samples(images, uv, valid):
    n = len(uv)

    def region(start, end, ts, width, good):
        axis = end - start
        side = axis[:, ::-1] * [-1, 1] / np.maximum(np.linalg.norm(axis, axis=1)[:, None], 1)
        pts = (
            start[:, None, None]
            + np.array(ts)[None, :, None, None] * axis[:, None, None]
            + np.linspace(-width, width, 5)[None, None, :, None] * side[:, None, None]
        ).reshape(n, -1, 2)
        ix = np.clip(np.rint(pts).astype(int), 0, [159, 239])
        c = images[np.arange(n)[:, None], ix[:, :, 1], ix[:, :, 0]]
        c = np.median(c, 1)
        return c, good & (c.max(1) > 4)

    sh = (uv[:, 1] + uv[:, 2]) * 0.5
    hip = (uv[:, 7] + uv[:, 8]) * 0.5
    main = region(sh, hip, [0.26, 0.38, 0.55, 0.69], 7, valid[:, [1, 2, 7, 8]].sum(1) >= 3)
    areas = {'body': [main], 'arm': [], 'shorts': [], 'calf': [], 'sock': []}
    for l in [1, 2]:

        def segment(i, start, end, w, l=l):
            return region(
                uv[:, l + i], uv[:, l + i + 2], np.linspace(start, end, 5), w, valid[:, l + i] & valid[:, l + i + 2]
            )

        areas['arm'].append(segment(0, 0.14, 0.42, 2.4))
        areas['shorts'].append(segment(6, 0.08, 0.42, 3.8))
        areas['calf'].append(segment(8, 0.36, 0.62, 2.2))
        areas['sock'].append(segment(8, 0.81, 0.97, 2.1))
    return areas


def vote(areas, rows, scores):
    colors = np.concatenate([a[0][rows] for a in areas])
    valid = np.concatenate([a[1][rows] for a in areas])
    quality = np.tile(scores[rows], len(areas)) * valid
    codes = color(colors)
    votes = Counter()
    for c, w in zip(codes, quality, strict=True):
        votes[str(c)] += float(w)
    code, count = votes.most_common(1)[0]
    return code, round(count / max(0.001, sum(votes.values())), 2)


def hair(crops, uv, rows, scores):
    # Use crown vs temples and silhouette below the ears, with a fallback
    # to the neutral short cut if the head has little resolved detail.
    signals = []
    for i in rows:
        center = uv[i, 0] * 0.63 + 0.37 * ((uv[i, 1] + uv[i, 2]) * 0.5 - [0, 19])
        x, y = np.rint(center).astype(int)
        if scores[i] < 0.24 or not (21 < x < 139 and 22 < y < 215):
            continue
        region = crops[i, y - 22 : y + 18, x - 20 : x + 20].astype(float)
        darkness = region.mean(2) < np.clip(np.percentile(region.mean(2), 85) * 0.52, 40, 86)
        crown = darkness[8:17, 14:26].mean()
        temples = darkness[14:24, [*range(9, 15), *range(25, 31)]].mean()
        nape = darkness[25:33, 8:32].mean()
        skin = region[8:17, 14:26]
        scalp = ((skin[:, :, 0] > skin[:, :, 2] * 1.18) & (skin.mean(2) > 68)).mean()
        signals.append([crown, temples, nape, scalp])
    if len(signals) < 3:
        return 'S', 0
    top, sides, bottom, skin = np.median(signals, 0)
    if top < 0.32 and skin > 0.41:
        return ('R' if sides > 0.29 else 'B'), len(signals)
    if top > 0.83 and bottom > 0.62 and sides > 0.7:
        return 'L', len(signals)
    return 'S', len(signals)


def infer(s, assign):
    uv = s['uv']
    scores = s['score']
    crops = s['crops']
    areas = samples(crops, uv, s['valid'])
    out = []
    for group in range(int(assign.max()) + 1):
        ids = np.flatnonzero(assign == group)
        if not len(ids):
            out.append(dict(style='S', body='s', arm='s', shorts='k', sock='w', high=False, conf={}, evidence=0))
            continue
        pick = ids[scores[ids] >= max(0.12, 0.21 * max(scores[ids]))]
        if not len(pick):
            pick = ids
        quality = np.maximum(0.01, scores) ** 1.35
        result = {k: vote(area, pick, quality) for k, area in areas.items()}
        style, evidence = hair(crops, uv, pick, scores)
        body, arm, shorts, calf, sock = [a[0] for a in result.values()]
        high = calf == sock or (calf in 'kn' and sock in 'kn')
        if not high and calf in 'wknrb' and result['calf'][1] > 0.58 and result['sock'][1] < 0.5:
            high = True
            sock = calf
        if arm != body and result['arm'][1] < 0.5:
            arm = body
        if body in 'ws' and arm in 'rd':
            arm = 'r'
        out.append(
            dict(
                style=style,
                body=body,
                arm=arm,
                shorts=shorts,
                sock=sock,
                high=high,
                conf={k: u[1] for k, u in result.items()},
                evidence=evidence,
            )
        )
    return out


def prepare(local, previous, key):
    poses = np.array(json.loads((local / f'shadow57/meta/{key}.json').read_text()))
    (match,) = previous.glob(key[:2] + '*/' + key[2:] + '.json')
    frames = json.loads(match.read_text())['frames']
    group = track_groups(poses, frames)
    mapping = {(i, slot): a for (i, slot, _, _), a in zip(poses, group, strict=True)}
    return group, mapping


def code(look):
    return ''.join(
        [
            look['style'],
            look['body'],
            look['arm'],
            look['shorts'],
            look['sock'].upper() if look['high'] else look['sock'],
        ]
    )


def unpack(text):
    style, body, arm, shorts, sock = text[:5]
    return [
        'BRSL'.index(style),
        *[int(COLORS[c], 16) for c in [body, arm, shorts, sock.lower()]],
        int(sock.isupper()),
        int(COLORS[text[5]], 16) if len(text) > 5 else 0,
    ]


def draft(local, previous, samples_dir):
    """Create reviewable track profiles. Keep confidence and sample counts local."""
    profiles = {}
    for key in json.loads((local / 'shadow57/index.json').read_text()):
        group, mapping = prepare(local, previous, key)
        with np.load(samples_dir / f'{key}.npz') as source:
            data = {field: source[field] for field in ('meta', 'uv', 'valid', 'score', 'crops')}
        assigned = np.array([mapping[f, slot] for f, slot, *_ in data['meta']], dtype=int)
        rows = infer(data, assigned) if assigned.size else []
        if len(rows) != int(group.max()) + 1 or len(np.unique(assigned)) != len(rows):
            raise ValueError(f'{key}: missing track samples. Review the crop selection.')
        profiles[key] = [
            dict(base=code(row), hair=0x291E1A, evidence=row['evidence'], confidence=row['conf']) for row in rows
        ]
    return profiles


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('local', 'previous', 'samples_dir', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    profiles = draft(args.local, args.previous, args.samples_dir)
    with args.out.open('x') as output:
        json.dump(profiles, output, indent=2, allow_nan=False)
