"""Rotation-only Man Base pilot. Original glTF weights and inverse binds are read-only."""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

DIGEST = '3038f56e1225d0ef9692189ed19ff688f1424e669281148a4cc6995fed568496'


def tr(node):
    m = np.eye(4)
    m[:3, :3] = R.from_quat(node.get('rotation', [0, 0, 0, 1])).as_matrix() * node.get('scale', [1, 1, 1])
    m[:3, 3] = node.get('translation', [0, 0, 0])
    return m


class Model:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        self.sha = hashlib.sha256(raw).hexdigest()
        self.size = len(raw)
        magic, version, total, length, kind = struct.unpack_from('<4sIII4s', raw)
        assert magic == b'glTF' and total == len(raw) and version == 2 and kind == b'JSON'
        self.header = g = json.loads(raw[20 : 20 + length])
        self.buffer = memoryview(raw)[28 + length :]
        self.nodes = g['nodes']
        self.name = [n['name'] for n in self.nodes]
        self.parent = {child: i for i, n in enumerate(self.nodes) for child in n.get('children', [])}
        self.local = np.array([tr(n) for n in self.nodes])

        def global_matrix(i):
            return global_matrix(self.parent[i]) @ self.local[i] if i in self.parent else self.local[i]

        self.world = np.stack([global_matrix(i) for i in range(len(self.nodes))])
        self.mesh = next(i for i, node in enumerate(self.nodes) if 'mesh' in node)
        self.prim = g['meshes'][0]['primitives'][0]
        self.attrs = {k: self.access(i) for k, i in self.prim['attributes'].items()}
        self.faces = self.access(self.prim['indices']).reshape(-1, 3)
        m = self.world[self.mesh]
        self.rest = self.attrs['POSITION'] @ m[:3, :3].T + m[:3, 3]
        if g.get('skins'):
            skin = g['skins'][0]
            self.bones = skin['joints']
            self.inv = self.access(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)
            self.w = self.attrs['WEIGHTS_0'].astype(float)
            self.j = self.attrs['JOINTS_0']

    def access(self, k):
        a = self.header['accessors'][k]
        view = self.header['bufferViews'][a['bufferView']]
        cols = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a['type']]
        t = np.dtype({5121: 'u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[a['componentType']])
        offset = view.get('byteOffset', 0) + a.get('byteOffset', 0)
        return np.ndarray(
            (a['count'], cols), t, self.buffer, offset, (view.get('byteStride', cols * t.itemsize), t.itemsize)
        )

    def skin(self, world, selection=None):
        sel = slice(None) if selection is None else selection
        mats = world[self.bones] @ self.inv
        verts = self.attrs['POSITION'][sel]
        out = np.zeros_like(verts, dtype=float)
        for k in range(4):
            mat = mats[self.j[sel, k]]
            out += self.w[sel, k : k + 1] * (np.einsum('nij,nj->ni', mat[:, :3, :3], verts) + mat[:, :3, 3])
        return out


UP = np.array([0.0, 1.0, 0.0])
FWD = np.array([0.0, 0.0, 1.0])
LEFT = np.array([1.0, 0.0, 0.0])


def unit(v):
    return v / max(np.linalg.norm(v), 1e-10)


def rot(m):
    u, _, v = np.linalg.svd(m)
    return u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v


def frame(side, up):
    y = unit(up)
    z = unit(np.cross(side, y))
    return np.column_stack((np.cross(y, z), y, z))


def turn(v, w):
    a = unit(v)
    b = unit(w)
    axis = np.cross(a, b)
    if np.linalg.norm(axis) < 1e-9:
        if a @ b > 0:
            return np.eye(3)
        axis = np.cross(a, LEFT if abs(a[0]) < 0.9 else UP)
    return R.from_rotvec(unit(axis) * np.arccos(np.clip(a @ b, -1, 1))).as_matrix()


def between(a, b, t):
    return R.from_rotvec(t * R.from_matrix(b @ a.T).as_rotvec()).as_matrix() @ a


def bound(m, limit):
    v = R.from_matrix(m).as_rotvec()
    return R.from_rotvec(v * min(1, np.radians(limit) / max(1e-8, np.linalg.norm(v)))).as_matrix()


def ik(base, goal, pole, a, b, reference, minbend=3.0):
    """Two spheres. The pole is a vector, not a second positional constraint."""
    axis = unit(goal - base)
    distance = np.linalg.norm(goal - base)
    if distance < 1e-7:
        axis = -UP
    length = np.clip(distance, abs(a - b) + 1e-6, np.sqrt(a * a + b * b + 2 * a * b * np.cos(np.radians(minbend))))
    delta = (a * a + length * length - b * b) / (2 * length)
    bend = pole - (axis @ pole) * axis
    pref = unit(reference - (reference @ axis) * axis)
    if np.linalg.norm(pref) < 1e-6:
        pref = unit(np.cross(axis, LEFT if abs(axis[0]) < 0.9 else FWD))
    if np.linalg.norm(bend) < 1e-7:
        bend = pref
    return base + axis * delta + unit(bend) * np.sqrt(max(0, a * a - delta * delta)), base + axis * length


def relative(p, q, r):
    axis = unit(r - p)
    return q - p - axis * ((q - p) @ axis)


def swing(orient, rest, desired, twist_from=None, twist_to=None, fraction=0.35):
    """Swing a bone about its original axis, then share a bounded axial roll."""
    axis = unit(desired)
    result = turn(orient @ rest, axis) @ orient
    if twist_from is None:
        return result
    u = result @ twist_from
    a = unit(u - axis * (u @ axis))
    b = unit(twist_to - axis * (twist_to @ axis))
    angle = np.arctan2(np.cross(a, b) @ axis, a @ b)
    return R.from_rotvec(axis * np.clip(angle * fraction, -0.38, 0.38)).as_matrix() @ result


def continuous(qq):
    out = qq.copy()
    for i in range(1, len(out)):
        flip = np.sum(out[i - 1] * out[i], axis=-1) < 0
        out[i, flip] *= -1
    return out


class Retarget:
    def __init__(self, g, scale, root_bias):
        expected = (
            'LeftToeBase LeftFoot LeftLeg LeftUpLeg RightToeBase RightFoot RightLeg RightUpLeg '
            'LeftHand LeftForeArm LeftArm LeftShoulder head_end headfront Head neck '
            'RightHand RightForeArm RightArm RightShoulder Spine Spine01 Spine02 Hips char1 Armature'
        )
        if g.name != expected.split() or g.sha != DIGEST or len(g.bones) != 24:
            raise ValueError('This solver only targets the verified Man Base rig')
        self.g = g
        self.scale = scale
        self.root_bias = root_bias
        self.p = g.world[:, :3, 3]
        self.rest = [rot(m[:3, :3]) for m in g.world]
        self.feet = []
        x = g.skin(g.world)
        for sign in [1, -1]:
            self.feet.append(x[(sign * x[:, 0] > 0) & (x[:, 1] < 0.10)])
        self.prev = {}

    def length(self, a, b):
        return np.linalg.norm(self.p[b] - self.p[a]) * self.scale

    def pose(self, obs, old, sole):
        # World-space target rotations are converted through the real parent frame.
        g = self.g
        p = self.p
        root = obs[7:9].mean(0)
        torso = obs[1:3].mean(0) - root
        hip = frame(obs[7] - obs[8], torso)
        chest = frame(obs[1] - obs[2], torso)
        m = g.local.copy()
        w = g.world.copy()

        def setrot(k, d):
            par = g.parent[k]
            q = rot(w[par, :3, :3]).T @ d @ self.rest[k]
            m[k, :3, :3] = q * np.linalg.norm(g.local[k, :3, :3], axis=0)
            w[k] = w[par] @ m[k]

        def pt(i):
            return w[i, :3, 3]

        def setroot(r):
            w[25][:3, :3] = g.local[25, :3, :3] * self.scale
            w[25][:3, 3] = r - self.scale * (hip @ (p[[3, 7]].mean(0) - p[23]) + p[23])
            w[24] = w[25] @ m[24]
            setrot(23, hip)

        def child(i):
            return (w[g.parent[i]] @ m[i])[:3, 3]

        def filt(i, d, t=0.2):
            # Previous orientations only influence axial roll; swing still meets the IK target.
            a = between(d, self.prev.get(i, d), t)
            self.prev[i] = a
            return a

        target = root + self.root_bias * UP
        setroot(target)
        aims = []
        dip = 0.0
        for side, (a, b, c, t) in enumerate([(3, 2, 1, 0), (7, 6, 5, 4)]):
            # The toe heading at bind is different on the two feet.
            front = unit(p[t] - p[c])
            basis = frame(np.cross(UP, front), UP)
            boot = rot(old[13 + side * 3, :3, :3])
            foot = boot @ basis.T
            end = obs[11 + side].copy()
            cloud = self.feet[side] - p[c]
            end[1] = max(0.0, sole[side]) - self.scale * (cloud @ foot[1]).min()
            l1 = self.length(a, b)
            l2 = self.length(b, c)
            vec = end - child(a)
            dy = np.sqrt(max(0, (l1 + l2 - 0.001) ** 2 - vec[0] ** 2 - vec[2] ** 2))
            reach_error = -vec[1] - dy
            dip = max(dip, reach_error - np.clip(sole[side] * 1.8, 0, 0.068))
            aims.append((a, b, c, t, end, foot, l1, l2))
        # Vertical compensation is limited to the tallest airborne reach.
        setroot(target - UP * min(0.077, dip))
        for k, r in [(22, 0.22), (21, 0.6), (20, 1.0)]:
            setrot(k, between(hip, chest, r))
        head = rot(old[4, :3, :3])
        setrot(15, between(chest, head, 0.35))
        setrot(14, head)
        for k in (12, 13):
            w[k] = w[g.parent[k]] @ m[k]
        # Test both shins in the same frame before solving the final rotations.
        shins = []
        toes = []
        for s, (a, b, c, t, end, foot, l1, l2) in enumerate(aims):
            raw = relative(obs[7 + s], obs[9 + s], obs[11 + s])
            ref = hip @ FWD
            knee, ankle = ik(child(a), end, raw + 0.046 * ref, l1, l2, ref, 4.0)
            shins.append(np.linspace(ankle, knee, 12))
            toes.append(ankle + foot @ (p[t] - p[c]) * self.scale)
        delta = shins[0][:, None] - shins[1][None]
        dist = np.linalg.norm(delta, axis=2).min()
        gap = np.clip(0.137 - dist, 0, 0.066)
        toe = np.clip(0.147 - np.linalg.norm(toes[0] - toes[1]), 0, 0.045)
        outward = unit(hip[:, 0] - UP * hip[1, 0])
        for s, (a, b, c, t, end, foot, l1, l2) in enumerate(aims):
            end = end + (0.5 - s) * outward * max(gap, toe)
            start = child(a)
            raw = relative(obs[7 + s], obs[9 + s], obs[11 + s])
            ref = hip @ FWD
            # Weight ground contact higher than exact horizontal ankle position.
            ray = end - start
            projected = unit(ray) * min(np.linalg.norm(ray), l1 + l2 - 0.001)
            diff = max(0, projected[1] - ray[1])
            down = min(diff, 0.015) * np.clip(1 - sole[s] / 0.035, 0, 1)
            if down > 0:
                target_y = max(-l1 - l2 + 0.001, projected[1] - down)
                horizontal = unit(ray - ray[1] * UP)
                end = start + target_y * UP + horizontal * np.sqrt(max(0, (l1 + l2 - 0.001) ** 2 - target_y**2))
            pole_target = raw + 0.046 * ref + (0.5 - s) * gap * outward
            knee, ankle = ik(start, end, pole_target, l1, l2, ref, 4.0)
            pole = unit(relative(start, knee, ankle))
            thigh = swing(hip, p[b] - p[a], knee - start, FWD, pole, 0.48)
            thigh = swing(filt(a, thigh, 0.32), p[b] - p[a], knee - start)
            setrot(a, thigh)
            shin = swing(thigh, p[c] - p[b], ankle - knee)
            setrot(b, shin)
            setrot(c, foot)
            w[t] = w[c] @ m[t]
        for s, (cl, a, b, c) in enumerate([(11, 10, 9, 8), (19, 18, 17, 16)]):
            clav = turn(chest @ (p[a] - p[cl]), obs[1 + s] - child(cl))
            setrot(cl, bound(clav, 9) @ chest)
            start = child(a)
            sign = 1 if s == 0 else -1
            aim = obs[5 + s]
            raw = relative(obs[1 + s], obs[3 + s], aim)
            ref = chest @ (sign * 0.35 * LEFT - FWD)
            elbow, wrist = ik(start, aim, raw + 0.024 * ref, self.length(a, b), self.length(b, c), ref, 6.0)
            lateral = chest[:, 0] * sign
            center = pt(20)

            # The rig has a broad shirt. Resolve near-arm contact with the torso
            # in its own frame, then reproject both links onto their bind spheres.
            def clear(x, width, sleeve=False, center=center, lateral=lateral):
                v = x - center
                depth = abs(v @ chest[:, 2])
                # The sleeve runs from deltoid to elbow. The backswing needs
                # lateral clearance even as the forearm passes behind the hips.
                if sleeve:
                    radius = width - 0.077 * np.clip((depth - 0.12) / 0.12, 0.0, 1.0) ** 2
                elif v @ chest[:, 2] < 0:
                    radius = width + 0.021 - 0.075 * np.clip((depth - 0.115) / 0.12, 0.0, 1.0) ** 2
                else:
                    radius = width * (1 - np.clip((depth - 0.060) / 0.20, 0.0, 1.0) ** 2)
                return lateral * min(0.12, max(0.0, radius - v @ lateral)) * np.clip((0.30 - depth) / 0.07, 0.0, 1.0)

            delta = clear(elbow, 0.272, sleeve=True)
            elbow = start + self.length(a, b) * unit(elbow + delta - start)
            wrist = elbow + self.length(b, c) * unit(wrist + 0.32 * delta - elbow)
            for _ in range(3):
                push = clear(wrist, 0.268)
                push += 0.6 * clear(0.5 * (elbow + wrist), 0.26)
                wrist = elbow + self.length(b, c) * unit(wrist + push - elbow)
            bend = unit(relative(start, elbow, wrist))
            upper = swing(chest, p[b] - p[a], elbow - start, -FWD, bend, 0.3)
            upper = swing(filt(a, upper), p[b] - p[a], elbow - start)
            setrot(a, upper)
            lower = swing(upper, p[c] - p[b], wrist - elbow)
            setrot(b, lower)
            # Preserve the built-in palm orientation with a small relaxed wrist bend.
            wrist_rot = bound(turn(lower @ self.rest[c][:, 1], wrist - elbow), 14) @ lower
            setrot(c, wrist_rot)
        qq = R.from_matrix(np.stack([rot(x[:3, :3]) for x in m])).as_quat()
        return w, qq
