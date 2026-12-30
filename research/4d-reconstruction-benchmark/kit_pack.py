"""Compile fitted scenes with compact poses. Never include observation pixels or file paths."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from native_rig import Model
from track_kit import prepare, unpack


def read(path):
    return json.loads(path.read_bytes())


def encode(a):
    return base64.b64encode(a.tobytes()).decode()


def compress(affine, origin):
    # Translations use each pose's pelvis as the origin. Store coefficients
    # by channel to keep similar high bytes together in the compressed stream.
    local = affine.astype(float).copy()
    local[:, :, :, 3] -= origin[:, None, :]
    fixed = np.rint(local * 8192)
    if np.max(abs(fixed)) > 32767:
        raise ValueError('Pose out of range')
    return encode(fixed.reshape(len(affine), -1).astype('<i2').view('u1').T.copy())


def kinematic_rows(world, model):
    """Keep the contact shadows, camera anchors and clickable joints on the new pose."""
    xyz = world[:, :, :, 3][:, [14, 10, 18, 9, 17, 8, 16, 3, 7, 2, 6, 1, 5, 1, 5, 0, 4]].copy()
    xyz[:, 0] = (world[:, 12, :, 3] + world[:, 14, :, 3]) * 0.5
    for side, ankle in enumerate((1, 5)):
        boot = world[:, ankle] @ model.inv[model.bones.index(ankle)]
        for joint, z in [(13, -0.084), (15, 0.123)]:
            x = (0.166 if joint == 13 else 0.19) * (1 - 2 * side)
            xyz[:, joint + side] = boot @ np.array([x, 0.014, z, 1.0])
    return np.rint(xyz[:, :, [0, 2, 1]] * 1000).astype(int).reshape(-1, 51)


def appearance(style, part):
    """Keep the original ten fields for old clips and unconfirmed faces."""
    values = unpack(style[part]) + [style['hair'], int(style.get('cap', 0)), int(style.get('panel', 0))]
    features = style.get('facial', {}).get(part, [0, 0])
    if not isinstance(features, list) or len(features) != 2 or any(type(v) is not int for v in features):
        raise ValueError('Expected a beard and a moustache code')
    beard, moustache = features
    if beard not in range(4) or moustache not in range(3):
        raise ValueError('Invalid facial hair')
    return values + features if beard or moustache else values


def pack(local, confirmed, key, model, review, motion=None):
    src = local / 'shadow57'
    meta = np.array(read(src / f'meta/{key}.json'))
    data = json.loads((src / f'data/{key}.js').read_bytes()[15:-2])
    (old,) = confirmed.glob(key[:2] + '*/' + key[2:] + '.json')
    scene = read(old)
    groups, _ = prepare(local, confirmed, key)
    assert scene['fps'] == data['fps'] and len(meta) == len(groups)
    styles = review[key]
    if len(styles) != int(groups.max()) + 1:
        raise ValueError(key)
    looks = []
    muted = []
    mapped = {}
    for ix, style in enumerate(styles):
        for part in ('base', 'tagged'):
            if part not in style:
                continue
            at = len(looks)
            looks.append(appearance(style, part))
            if style.get('hide', False):
                muted.append(at)
            mapped[ix, part] = at
    # A linked track can include a reconstructed gap absent from the older
    # viewer rows. Keep this actor anonymous throughout that interval.
    posed = np.fromfile(src / f'palm/{key}.bin', '<f4').reshape(-1, 26, 3, 4)
    if motion is not None:
        posed = np.fromfile(motion / f'{key}.bin', '<f4').reshape(posed.shape)
        proxy = kinematic_rows(posed, model)
    ball_path = motion / f'{key}.ball.json' if motion is not None else None
    changes = read(ball_path) if ball_path is not None and ball_path.exists() else {}
    for frame, point in changes.items():
        i = int(frame)
        if str(i) != frame or not 0 <= i < len(data['frames']) or data['frames'][i]['b'] is None:
            raise ValueError(f'Invalid ball frame {frame}')
        if np.shape(point) != (3,) or not np.isfinite(point).all() or point[2] < 0.1:
            raise ValueError(f'Invalid ball coordinates at {frame}')
    origins = []
    order = []
    look = []
    by_key = {(int(i), int(slot)): j for j, (i, slot, _, _) in enumerate(meta)}
    if len(by_key) != len(meta):
        raise ValueError('Non-unique slot')
    for i, (before, after) in enumerate(zip(scene['frames'], data['frames'], strict=True)):
        if before['people'] != after['people'] or before['st'] != after['st']:
            raise ValueError((key, i))
        before['b'] = changes.get(str(i), after['b'])
        present = {r[0] for r in before['people']}
        for missing in np.flatnonzero(meta[:, 0] == i):
            slot = int(meta[missing, 1])
            if slot in present:
                continue
            if (i - 1, slot) not in by_key and (i + 1, slot) not in by_key:
                raise ValueError('Isolated pose')
            points = posed[missing, [14, 10, 18, 9, 17, 8, 16, 3, 7, 2, 6, 1, 5, 1, 5, 0, 4], :, 3].copy()
            points[0] = (points[0] + posed[missing, 12, :, 3]) * 0.5
            before['people'].append(
                [slot, int(meta[missing, 3]), 0, *np.rint(points[:, [0, 2, 1]] * 1000).astype(int).ravel().tolist()]
            )
        for row in before['people']:
            slot = row[0]
            idx = by_key[i, slot]
            if motion is not None:
                row[3:] = proxy[idx].tolist()
            order.append(idx)
            group = int(groups[idx])
            special = 'tagged' in styles[group] and str(slot) in before.get('tags', {})
            look.append(mapped[group, 'tagged' if special else 'base'])
            origin = (np.array(row[24:27]) + row[27:30]) * 0.0005
            origins.append(origin[[0, 2, 1]])
    assert sorted(order) == list(range(len(meta)))
    matrices = posed[order][:, model.bones] @ model.inv
    weights = np.fromfile(src / f'palm/{key}.weights', '<f4').reshape(-1, 4)[order]
    assert len(looks) < 256 and np.all((weights >= 0) & (weights <= 1))
    scene.update(
        looks=looks,
        muted=muted,
        apparel=encode(np.array(look, 'u1')),
        motion=compress(matrices, np.array(origins)),
        flex=encode(np.rint(weights * 255).astype('u1')),
    )
    return scene, old.parent.name


def run(local, previous, review, out, motion=None):
    model = Model(local / 'shadow57/short.glb')
    styles = read(review)
    for k in read(local / 'shadow57/index.json'):
        scene, mid = pack(local, previous, k, model, styles, motion)
        folder = out / mid
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'{int(k[2:])}.json').write_text(
            json.dumps(scene, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        )
        print(k, len(scene['frames']), len(scene['looks']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['local', 'previous', 'review', 'out']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--motion', type=Path)
    args = parser.parse_args()
    run(args.local, args.previous, args.review, args.out, args.motion)
