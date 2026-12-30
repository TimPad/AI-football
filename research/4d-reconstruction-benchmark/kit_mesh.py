"""Build the light, locally rendered Man Base mesh from the fitted rest pose."""

import argparse
import base64
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from kit_face_mesh import refine
from native_rig import Model
from PIL import Image


def texture(g):
    h = g.header
    v = h['bufferViews'][h['images'][h['textures'][0]['source']]['bufferView']]
    i = v.get('byteOffset', 0)
    tex = np.asarray(Image.open(io.BytesIO(g.buffer[i : i + v['byteLength']])).convert('RGB'))
    x, y = np.clip((g.attrs['TEXCOORD_0'] * tex.shape[0]).astype(int), 0, tex.shape[0] - 1).T
    return tex[y, x].astype(float) / 255


def b64(a):
    return base64.b64encode(a.tobytes()).decode()


def mesh(src, tool, out, budget, *, base_face=False):
    g = Model(src / 'short.glb')
    raw = g.attrs['POSITION']
    n = g.attrs['NORMAL']
    rgb = texture(g)
    features = np.column_stack([n, rgb, np.sum(g.j * g.w, 1)])
    weights = [0.006] * 3 + [0.019] * 3 + [0.004]
    job = dict(
        positions=b64(raw.astype('<f4')),
        faces=b64(g.faces.astype('<u4')),
        attr=b64(features.astype('<f4')),
        weights=weights,
        goals=[budget],
    )
    result = subprocess.check_output(
        ['node', Path(__file__).with_name('kitlite_reduce.mjs'), tool.resolve()], input=json.dumps([job]).encode()
    )
    tri = np.frombuffer(base64.b64decode(json.loads(result)[0][0]), '<u4')
    ids, faces = np.unique(tri, return_inverse=True)
    pos = raw[ids].copy()
    x, y, z = pos.T
    normal = n[ids]
    shade = rgb[ids]
    # The source mesh has a bare forefoot. Round the toes into a low
    # boot with a level outsole and leave the rest of the leg untouched.
    shoe = np.clip((0.126 - y) / 0.098, 0, 1)
    pos[:, 0] += (x - np.sign(x) * 0.159) * 0.078 * shoe
    pos[:, 2] += (z + 0.04) * 0.044 * shoe
    pos[:, 1] += (
        np.clip((z + 0.07) * 12, 0, 1) * np.clip((0.112 - y) * 23, 0, 1) * np.clip((y - 0.012) * 32, 0, 1) * 0.025
    )
    # Reduce the overhang of the baked-in hairstyle and round the crest.
    crown = np.clip((pos[:, 1] - 1.71) / 0.085, 0, 1)
    pos[:, 2] -= crown * np.clip((z - 0.018) * 0.19, 0, 0.014)
    pos[:, 1] -= 0.006 * crown
    # The original four palm deformations use separate left and right hands.
    shapes = [np.fromfile(src / f'palm/morph{i}.bin', '<f4').reshape(-1, 3)[ids] for i in range(4)]
    v = np.column_stack([pos, normal, shade, g.j[ids], g.w[ids], *shapes])
    assert len(ids) < 65536 and v.shape[1] == 29
    v = v.astype('<f4')
    faces = faces.astype('<u2').reshape(-1, 3)
    if not base_face:
        v, faces = refine(v, faces)
    out.mkdir(exist_ok=True, parents=True)
    v.tofile(out / 'surface.bin')
    faces.tofile(out / 'faces.bin')
    print(len(v), len(faces))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['src', 'tool', 'out']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--budget', type=int, default=18200, help='Triangle target before face refinement')
    parser.add_argument('--base-face', action='store_true', help='Export the unrefined mesh for reference')
    args = parser.parse_args()
    mesh(args.src, args.tool, args.out, args.budget, base_face=args.base_face)
