"""Grounded Man Base hands. Local bind-space finger shapes and a fixed-length arm solve.

Run in private/palm57. Rig, bind pose, levels of detail and bone weights are read only.
The short Man Base has one hand bone per side. Morph offsets are in glTF mesh units.
"""

import json
from pathlib import Path

import numpy as np
from native_arm_contact import UP, hand_cloud, length, lowest, unit
from native_armspan import ARMS
from native_fit import measure_data, project
from native_hand_floor import clipped, lift_chain
from native_lean import ramp
from native_reach_fit import dot, matrix_vec, turn_links
from native_rig import Model
from native_series import groups, save_matrices
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

MODEL_SHA = 'cd61dac6616f5776a7e0a8a4456104abcb959262a0531f05ecf5b25b2fb88772'
FLOOR = 0.001
TOUCH = 0.010


def axes(sign):
    """Palm side, wrist-to-fingers and thumb side in each authored hand frame."""
    return np.diag([sign, 1, 1]) @ Rotation.from_euler('y', 33, degrees=True).as_matrix()


def hinge(p, pivot, axis, angle, t):
    mat = Rotation.from_euler(axis, angle, degrees=True).as_matrix()
    q = (p - pivot) @ mat.T + pivot
    return p + t[:, None] * (q - p)


def fingers(p, rolled=False):
    """Uncurl from the knuckles out. Coordinates in the mirrored palm frame, mm."""
    x, y, z = p.T
    # Thumb has a separate web and must not follow the four-finger arc.
    thumb = ramp(x, 1, 29) * ramp(z, 10, 38) * (1 - ramp(y, 131, 144))
    digits = 1 - thumb
    # Distal folds first so each succeeding rotation carries its children.
    arc = y + 0.65 * x
    q = hinge(p, [7, 151, 0], 'z', 6 if rolled else 25, ramp(arc, 143, 166) * digits)
    q = hinge(q, [-10, 129, 0], 'z', 14 if rolled else 31, ramp(y + 0.32 * x, 105, 141) * digits)
    q = hinge(q, [-13, 97, 0], 'z', 6 if rolled else 4, ramp(y, 75, 119) * digits)
    # Open the first web and bring the thumb pad into the same support plane.
    q = hinge(q, [6, 37, 18], 'y', -17 if rolled else -27, ramp(y, 30, 87) * thumb)
    q = hinge(q, [11, 43, 36], 'z', 9 if rolled else 15, ramp(y, 44, 91) * thumb)
    q[:, 2] += (z - 3) * ramp(y, 93, 176) * (0.055 if rolled else 0.12) * digits
    return q


class Hand:
    def __init__(self, g, side):
        self.ids = ARMS[side]
        self.sign = 1 - 2 * side
        self.basis = axes(self.sign)
        s, e, h = self.ids
        bone = g.bones.index(h)
        self.sel = sel = np.flatnonzero(((g.j == bone) & (g.w > 0)).any(1))
        inv = g.inv[bone].astype(float)
        self.inv = inv
        self.relative = g.inv[g.bones.index(e)][:3, :3] @ np.linalg.inv(inv[:3, :3]) @ self.basis
        self.points = g.attrs['POSITION'][sel].astype(float)
        self.rest = ((self.points @ inv[:3, :3].T + inv[:3, 3]) @ self.basis) * 10
        x, y, z = self.rest.T
        self.palm = (y > 14) & (y < 85) & (x > 0) & (z < 24) & (z > -32)
        self.pads = (y > 130) & (x > 0)
        self.cloud = hand_cloud(g, sel, h)
        self.morph = []
        self.vectors = []
        for rolled in (False, True):
            delta = (fingers(self.rest, rolled) - self.rest) @ self.basis.T @ np.linalg.inv(inv[:3, :3].T) / 10
            # Sparse shapes have zero displacement across the wrist seam.
            self.morph.append(delta.astype('<f4'))
            vectors = []
            for j in (h, e):
                b = g.bones.index(j)
                weight = (g.w[sel] * (g.j[sel] == b)).sum(1)
                vectors.append((delta @ g.inv[b][:3, :3].T) * weight[:, None])
            self.vectors.append(np.hstack(vectors).T.copy())

    def vertices(self, w, weight):
        """Vertical coordinates of the same morphed and skinned surface as in WebGL."""
        h = self.ids[2]
        mat = w[:, [h, h + 1]][:, :, 1, :]
        points, correction = self.cloud
        y = mat.reshape(len(w), 8) @ points + w[:, 24, 1, 3, None] * correction
        rot = mat[:, :, :3].reshape(len(w), 6)
        for i, v in enumerate(self.vectors):
            y += (rot * weight[:, i : i + 1]) @ v
        return y


def smooth(x, width=1.65):
    return gaussian_filter1d(x, width, axis=0, mode='nearest')


def episodes(meta, active, margin):
    """Support runs and their anticipation/release, clipped at track breaks."""
    for track in groups(meta):
        if not active[track].any():
            continue
        for seq in np.split(track, np.flatnonzero(np.diff(meta[track, 0]) != 1) + 1):
            hits = np.flatnonzero(active[seq])
            if not len(hits):
                continue
            distance = np.min(abs(np.arange(len(seq))[:, None] - hits), axis=1)
            part = np.flatnonzero(distance <= margin)
            for block in np.split(part, np.flatnonzero(np.diff(part) > 1) + 1):
                yield seq[block], distance[block, None]


def swing(a, b, t):
    rot = Rotation.from_matrix(b @ a.transpose(0, 2, 1)).as_rotvec()
    return Rotation.from_rotvec(t * rot).as_matrix() @ a


def place_elbow(q, ids, goal, old_pole):
    """Two-link IK keeping the elbow on the original side of the reach axis."""
    s, e, h = ids
    shoulder, elbow, hand = [q[:, j, :3, 3].copy() for j in ids]
    a, b = length(elbow - shoulder), length(hand - elbow)
    direction = unit(goal - shoulder)
    if np.any(length(direction) < 1e-8):
        direction = np.where(length(direction) < 1e-8, unit(elbow - shoulder), direction)
    d = np.clip(length(goal - shoulder), abs(a - b) + 1e-5, a + b - 1e-5)
    pole = unit(old_pole - direction * dot(old_pole, direction))
    # A fully extended input arm does not define a bend plane.
    singular = length(pole)[:, 0] < 1e-6
    if singular.any():
        ray = direction[singular]
        ref = np.eye(3)[np.argmin(np.abs(ray), axis=1)]
        pole[singular] = unit(np.cross(ray, ref))
    along = (a * a - b * b + d * d) / (2 * d)
    mid = shoulder + direction * along + pole * np.sqrt(np.maximum(0, a * a - along * along))
    end = shoulder + direction * d
    q[:, s, :3, :3] = turn_links(elbow - shoulder, mid - shoulder) @ q[:, s, :3, :3]
    q[:, e, :3, :3] = turn_links(hand - elbow, end - mid) @ q[:, e, :3, :3]
    q[:, e, :3, 3] = mid
    q[:, h, :3, 3] = end


def forward_direction(hand, w):
    """Compute an axial forearm rotation and the resulting finger direction."""
    s, e, h = hand.ids
    arm = unit(w[:, h, :3, 3] - w[:, e, :3, 3])
    palm = (w[:, e, :3, :3] @ hand.relative)[:, :, 0]
    palm = unit(palm - arm * dot(arm, palm))
    axis = unit(-UP - arm * dot(arm, -UP))
    side = np.cross(palm, axis)
    turn = np.arctan2(dot(side, arm), dot(palm, axis))
    # Near vertical the downward projection becomes ambiguous. Prefer modest
    # pronation there and let the wrist account for the rest of the extension.
    amount = np.clip(turn, -0.9, 0.9) * ramp(length(arm * [1, 0, 1]), 0.06, 0.65)
    amount = smooth(amount + hand.sign * 0.22, 2.4)
    aimed = matrix_vec(Rotation.from_rotvec(arm * amount).as_matrix(), palm)
    raw = 0.42 * arm - aimed
    yaw = np.unwrap(np.arctan2(raw[:, 2], raw[:, 0]))
    yaw = smooth(yaw, 3.8)
    forward = np.stack([np.cos(yaw), np.zeros_like(yaw), np.sin(yaw)], axis=1)
    return forward, amount


def hints(w, hand, view, contact):
    """Bounded image-plane evidence projected onto the court and elbow pole."""
    _, e, h = hand.ids
    camera, uv, good = view
    x = w[:, :, :3, 3][:, [e, h]]
    image = project(camera, x)
    depth = x @ camera[:, 2, :3, None] + camera[:, None, 2, 3:]
    jac = (camera[:, None, :2, :3] - image[..., None] * camera[:, None, 2:3, :3]) / depth[..., None]
    scale = np.linalg.norm(jac, axis=(2, 3), keepdims=True) / np.sqrt(2)
    jac = jac / scale
    error = np.where(good[..., None], uv - image, 0) / scale[..., 0]
    # Estimate the horizontal correction accounting for the coming change
    # in wrist height. Limit depth sensitivity in a single camera view.
    fall = np.maximum(0, x[:, 1, 1:2] - 0.064)
    error += jac[:, :, :, 1] * fall[:, None] * np.array([0.50, 0.90])[:, None]
    error *= good[:, :, None]
    flat_jac = jac[:, :, :, [0, 2]]
    jt = flat_jac.transpose(0, 1, 3, 2)
    dx = np.linalg.solve(jt @ flat_jac + 0.36**2 * np.eye(2), jt @ error[..., None])[..., 0]
    grad = np.stack([dx[:, :, 0], error[:, :, 1] * -0.65, dx[:, :, 1]], axis=-1)
    # Do not let one noisy detection drag a planted hand across the court.
    weighted = smooth(clipped(grad, 0.24), 3.7) / np.maximum(0.38, smooth(good.astype(float), 3.7)[..., None])
    upper = smooth(np.maximum(0, -error[:, 1, 1:2]) * good[:, 1, None] * contact, 3)
    # If the observed wrist sits above the projected wrist, favour finger
    # contact. This is a geometric prior, not a measured force.
    confidence = smooth(good[:, 1:2].astype(float) * contact, 3)
    height = smooth(x[:, 1, 1:2] * contact, 3) / np.maximum(0.001, smooth(contact, 3))
    lift = ramp(upper / np.maximum(confidence, 0.23), 0.087, 0.167) * ramp(height, 0.117, 0.144)
    lift = smooth(lift * ramp(confidence, 0.10, 0.41), 1.85)
    return clipped((0.85 * weighted[:, 1] + 0.44 * weighted[:, 0]) * [1, 0, 1], 0.092), weighted[:, 0], lift


def pressure_pose(w, hand, distance, gap, view=None):
    """Couple wrist pitch, finger flexion and elbow reach during one support."""
    s, e, h = hand.ids
    shoulder, elbow, wrist = [w[:, j, :3, 3] for j in hand.ids]
    a, b = length(shoulder - elbow), length(wrist - elbow)
    c = shoulder - w[:, s + 1, :3, 3]
    axis = unit(np.cross(c, UP))
    direction = unit(wrist - shoulder)
    pole = elbow - shoulder
    pole = unit(pole - direction * dot(pole, direction))
    strength = 1 - ramp(distance, 0, 11)
    contact = (distance == 0).astype(float)
    load = ramp(gaussian_filter1d(contact, 2.0, axis=0, mode='constant'), 0.16, 0.94)
    # When fingers are supporting a distant wrist only, retain some curl.
    forward, roll = forward_direction(hand, w)
    original = w[:, h, :3, :3]
    scale = length(original[:, :, 0])[:, :, None]
    normal = original / scale
    # Retain sharp impacts but soften an abrupt twist in flight before landing.
    if len(w) > 1:
        angular = Rotation.from_matrix(normal[1:] @ normal[:-1].transpose(0, 2, 1)).magnitude()
        fast = ramp(np.maximum(np.r_[0, angular], np.r_[angular, 0]), 0.24, 0.79)
        normal = swing(
            normal,
            Rotation.from_matrix(smooth(normal, 1.22)).as_matrix(),
            (smooth(fast, 1.1) * 1.5).clip(0, 1)[:, None] * ramp(strength, 0, 0.1),
        )
    flat = 0.308 if hand.sign == 1 else 0.329
    basis = hand.basis @ Rotation.from_euler('z', flat).as_matrix()
    # Stabilize the wrist horizontally within the stance.
    xz = np.array([1.0, 0.0, 1.0])
    step = smooth(wrist * contact, 6.0) / np.maximum(smooth(contact, 6.0), 1e-8)
    anchor = wrist + clipped(step - wrist, 0.065) * load * xz
    lift = 0.0
    if view is not None:
        offset, aim, lift = hints(w, hand, view, contact)
        anchor += offset * strength
        tangent = unit(np.cross(direction, pole))
        change = np.clip(dot(tangent, aim) * 4, -0.33, 0.33) * strength
        pole = unit(pole + change * tangent)
    # Lock short stretches where only the wrist is shifting under a steady shoulder.
    mid = smooth(anchor * contact, 7.0) / np.maximum(smooth(contact, 7.0), 1e-8)
    anchor += clipped(mid - anchor, 0.036) * xz * strength
    anchor += clipped(smooth(anchor, 1.5) - anchor, 0.03) * xz * strength
    projected = length((shoulder - anchor) * xz)
    reach = (a + b) * 0.99
    min_height = shoulder[:, 1:2] - np.sqrt(np.maximum(0, reach**2 - projected**2))
    down = length(c * xz)
    elevation = np.arctan2(c[:, 1:2], down)
    capacity = np.minimum(np.deg2rad(16), np.maximum(elevation + 1.24, 0))
    depression = np.maximum(0, min_height - 0.047 - gap - 0.077 * lift)
    angle = np.minimum(capacity, smooth((depression + 0.006 * load) / np.maximum(0.05, down), 1.25)) * strength
    q = w.copy()
    lift_chain(q, hand.ids, -angle * axis)
    pivot = q[:, s, :3, 3]
    dx = (anchor - pivot) * xz
    # Preserve the reach cone for the short rig. A small inward slide is
    # preferable to a stretched or locked elbow when the body is rising.
    required = pivot[:, 1:2] - np.sqrt(np.maximum(0, reach**2 - length(dx) ** 2))
    inward = np.minimum(0.047, np.maximum(required - 0.054 - gap, 0) * 0.84) * strength
    max_dx = np.sqrt(np.maximum(0, reach**2 - np.maximum(pivot[:, 1:2] - 0.154 - gap, 0) ** 2))
    inward = np.maximum(inward, np.maximum(0, length(dx) - max_dx) * strength)
    anchor = anchor - unit(dx) * np.minimum(inward, length(dx) * 0.65)
    dx = (anchor - pivot) * xz
    required = pivot[:, 1:2] - np.sqrt(np.maximum(0, reach**2 - length(dx) ** 2))
    need = required - gap
    pitch = np.arcsin(np.clip((need - 0.047) / 0.145, 0, 0.98))
    pitch = np.maximum(pitch, smooth(pitch, 1.5))
    pitch = np.maximum(pitch, lift * 0.71)
    compression = load * (1 - ramp(need, 0.067, 0.17))
    weights = np.hstack([strength * compression, strength * (1 - compression)])
    neutral = (1 - strength) * wrist[:, 1:2]
    base = q.copy()
    turn = np.zeros_like(pitch)
    initial = forward
    correction = np.zeros_like(pitch)
    for i in range(14):
        q = base.copy()
        p = -UP * np.cos(pitch) - forward * np.sin(pitch)
        f = forward * np.cos(pitch) - UP * np.sin(pitch)
        goal = np.stack([p, f, np.cross(p, f) * hand.sign], axis=-1) @ basis.T
        q[:, h, :3, :3] = swing(normal, goal, strength) * scale
        heights = hand.vertices(q, weights)
        target = wrist[:, 1:2] + gap - heights.min(1, keepdims=True)
        target = target * strength + neutral
        target += correction
        desired = anchor * xz + target * UP
        place_elbow(q, hand.ids, desired, pole)
        new_arm = unit(q[:, h, :3, 3] - q[:, e, :3, 3])
        twist = Rotation.from_rotvec(new_arm * ((roll - turn) * strength)).as_matrix()
        q[:, e, :3, :3] = twist @ q[:, e, :3, :3]
        achieved = hand.vertices(q, weights).min(1, keepdims=True)
        residual = gap - achieved
        extra = target - q[:, h, 1, 3:4]
        need_reach = (extra < -0.00001) & (residual < 0)
        pitch += np.where(need_reach, np.minimum(-residual / 0.105, 0.21), 0)
        # Trade palm coverage for rolling over the finger pads if the
        # hand would otherwise fold too far back relative to the forearm.
        extension = np.arccos(np.clip(dot(new_arm, unit(q[:, h, :3, 1])), -1, 1))
        if i < 4:
            # Turning the fingers into the fall brings the forearm and wrist
            # closer to alignment without breaking a flat hand contact.
            tangent = np.cross(UP, forward)
            deriv = dot(new_arm, tangent)
            excess = np.maximum(0, extension - np.deg2rad(83))
            step = excess * deriv / (deriv**2 + 0.055)
            turn = np.clip(turn + smooth(step, 2.4), -0.45, 0.45)
            forward = matrix_vec(Rotation.from_rotvec(UP * turn).as_matrix(), initial)
        elif i < 9:
            excess = np.maximum(0, extension - np.deg2rad(86))
            pitch += strength * np.maximum(0.75 * excess, smooth(excess, 1.35))
        pitch = np.minimum(pitch, 1.30)
        correction += np.where(
            need_reach, 0, np.where(contact > 0, residual, np.maximum(np.minimum(0.013, gap) - achieved, 0))
        )
    # Ease the final wrist path. Keep the attained support height and avoid
    # pulling a distant wrist past the reach cone when it leaves the court.
    proposed = q[:, h, :3, 3].copy()
    for _ in range(6):
        acc = proposed[2:] + proposed[:-2] - 2 * proposed[1:-1]
        proposed[1:-1] += strength[1:-1] * clipped(0.20 * acc, 0.012)
        proposed[:, 1:2] = np.where(contact > 0, q[:, h, 1, 3:4], proposed[:, 1:2])
    desired = q[:, h, :3, 3] + clipped(proposed - q[:, h, :3, 3], 0.043)
    before = q.copy()
    place_elbow(q, hand.ids, desired, pole)
    y = hand.vertices(q, weights).min(1, keepdims=True)
    miss = ((contact > 0) & (abs(y - gap) > 0.001)) | ((contact == 0) & (y <= TOUCH))
    miss |= length(q[:, h, :3, 3] - desired) > 0.001
    q[miss.ravel()] = before[miss.ravel()]
    untouched = strength[:, 0] < 1.0e-10
    q[untouched] = w[untouched]
    return q, weights


def solve(w, meta, hands, observations=None):
    q = w.copy()
    flex = np.zeros((len(w), 4))
    for side, hand in enumerate(hands):
        h = hand.ids[-1]
        low = w[:, h, 1, 3] < 0.29
        if not low.any():
            continue
        y = np.full(len(w), np.inf)
        y[low] = lowest(w[low], hand.cloud, h)[:, 1]
        for ix, d in episodes(meta, y <= TOUCH, 11):
            old = w[ix]
            gap = lowest(old, hand.cloud, h)[:, 1:2]
            view = None
            if observations is not None:
                camera, uv, good = observations
                cols = [3 + side, 5 + side]
                valid = good[ix][:, cols] & (meta[ix, 0, None] % 5 != 0)
                view = camera[ix], uv[ix][:, cols], valid
            moved, weights = pressure_pose(old, hand, d, np.maximum(gap, FLOOR), view)
            # For an infeasible new track, keep the previous motion over the
            # entire interval. Never splice a lone fallback frame into a roll.
            surface = hand.vertices(moved, weights).min(axis=1)
            if (
                not np.isfinite(surface).all()
                or np.any(surface < 0)
                or not np.array_equal(surface <= TOUCH, gap[:, 0] <= TOUCH)
            ):
                continue
            for j in (*hand.ids, hand.ids[0] + 1):
                q[ix, j] = moved[:, j]
            flex[ix, 2 * side : 2 * side + 2] = weights
    return q, flex


def render_shapes(g, hands):
    """Export position and normal deltas, preserving the original seam vertices."""
    for side, hand in enumerate(hands):
        for j, delta in enumerate(hand.morph):
            offsets = np.zeros_like(g.attrs['POSITION'])
            offsets[hand.sel] = delta
            offsets.astype('<f4').tofile(f'palm/morph{2 * side + j}.bin')
            pos = g.attrs['POSITION'] + offsets
            tris = pos[g.faces]
            faces = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            norms = np.zeros_like(pos)
            for corner in g.faces.T:
                np.add.at(norms, corner, faces)
            norm_delta = np.zeros_like(pos)
            norm_delta[hand.sel] = (unit(norms)[hand.sel] - g.attrs['NORMAL'][hand.sel]) * ramp(length(delta), 0, 0.005)
            norm_delta.astype('<f4').tofile(f'palm/normal{2 * side + j}.bin')


def main():
    g = Model('short.glb')
    if g.sha != MODEL_SHA:
        raise ValueError('Different Man Base asset')
    hands = [Hand(g, i) for i in range(2)]
    render_shapes(g, hands)
    for k in json.loads(Path('../kitlite/list.json').read_text()):
        meta = np.array(json.loads(Path(f'meta/{k}.json').read_text()))
        observations = measure_data(k, meta, None)[:3]
        q, flex = solve(np.load(f'final/{k}.npy'), meta, hands, observations)
        save_matrices('palm', k, q)
        flex.astype('<f4').tofile(f'palm/{k}.weights')
        if np.any(flex):
            print(k, np.count_nonzero(flex.max(1)), flush=True)


if __name__ == '__main__':
    main()
