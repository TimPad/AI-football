"""Estimate head direction from the same five face landmarks as the tracked body."""

from pathlib import Path

import numpy as np
from kit_motion import apply, dot, norm, polar, ramp, smooth, spin, unit

UP = np.array([0.0, 1.0, 0.0])
XZ = 1 - UP


def landmarks(local, archive, key, meta):
    path = Path(archive[key][0])
    with np.load(path.with_name(path.name[3:])) as raw:
        table = {p[[0, 5, 6], :2].astype('<f4').tobytes(): p[:5] for p in raw['kp'] if p[0, 2] > 0}
    with np.load(local / f'restore/candidate/{key}.npz') as det:
        idx = det['idx']
    face = np.zeros((len(meta), 5, 3))
    with np.load(local / f'worldfit/observed/{key}.npz') as det:
        if not np.array_equal(det['ids'][:, :2], meta[idx, :2]):
            raise ValueError('Observation order mismatch')
        camera = det['P'][meta[:, 0]]
        for i, p, reject in zip(idx, det['uv'], det['rejected'], strict=True):
            if reject or p[0, 2] <= 0:
                continue
            # Use exact original landmark triples. Never join on jersey, actor
            # index or a nearest face belonging to a different player.
            hit = table.get(p[:3, :2].astype('<f4').tobytes())
            if hit is not None:
                face[i] = hit
    return camera, face


def image_basis(camera, head):
    p = apply(camera[:, :, :3], head) + camera[:, :, 3]
    uv = p[:, :2] / p[:, 2:]
    jac = (camera[:, :2, :3] - uv[:, :, None] * camera[:, 2:, :3]) / p[:, 2:, None]
    return uv, jac


def direction(camera, face, head):
    uv, jac = image_basis(camera, head)
    scale = norm(jac[:, 0] * XZ).clip(1)
    right = unit(jac[:, 0] * XZ)
    front = np.cross(right, UP)
    ears = face[:, 3:5, :2]
    nose = face[:, 0, :2]
    eyes = face[:, 1:3, :2]
    # Spread with sign disambiguates the front and back hemispheres.
    across = (0.72 * nose + 0.28 * eyes.mean(1) - ears.mean(1)) / scale[:, None]
    width = (0.85 * (ears[:, 0, 0] - ears[:, 1, 0]) + 0.15 * 2.35 * (eyes[:, 0, 0] - eyes[:, 1, 0])) / scale
    axis = across[:, 0, None] / 0.107 * right + width[:, None] / 0.165 * front
    length = norm(axis)
    offset = norm((uv - nose) / scale[:, None])
    conf = (
        ramp(0.38, 0.78, face[:, [0, 3, 4], 2].min(1))
        * ramp(0.25, 0.68, length)
        * ramp(1.7, 1.22, length)
        * ramp(0.42, 0.23, offset)
        * ramp(24, 56, scale)
    )
    planar = unit(axis)
    drop = (across[:, 1] - 0.11 * dot(jac[:, 1], planar) / scale + 0.008) / 0.11
    return planar, np.arcsin(np.clip(drop, -0.26, 0.68)), conf


def align(w, model, camera, face, fps):
    p = w[:, :, :, 3]
    guess, dip, c = direction(camera, face, p[:, 14])
    c *= ramp(0.23, 0.48, p[:, 14, 1] - p[:, 23, 1])
    if not np.any(c):
        return
    old = polar((w[:, 14] @ model.inv[model.bones.index(14)])[:, :, :3])
    sigma = 0.104 * fps
    avg = smooth(guess * c[:, None], sigma)
    amount = norm(avg)
    base = unit(old[:, :, 2] * XZ)
    shoulder = unit(np.cross(p[:, 10] - p[:, 18], UP))
    side = np.cross(UP, shoulder)
    heading = unit(avg)
    yaw = np.arctan2(dot(heading, side), dot(heading, shoulder))
    weight = ramp(0.015, 0.54, amount) * ramp(2.76, 1.72, np.abs(yaw))
    yaw = np.clip(yaw, -1.43, 1.43)
    dec = np.clip(smooth(c * dip, sigma) / np.maximum(0.05, smooth(c, sigma)), -0.19, 0.67)
    target = shoulder * np.cos(yaw[:, None]) + side * np.sin(yaw[:, None])
    az = np.arctan2(dot(np.cross(base, target), UP), dot(base, target))
    pitch = np.arcsin(np.clip(-old[:, 1, 2], -1, 1))
    # Smooth corrections on the circle so a seam never becomes a head spin.
    corr = smooth(weight[:, None] * np.column_stack((np.sin(az), np.cos(az) - 1)), 0.065 * fps)
    turn = np.arctan2(corr[:, 0], 1 + corr[:, 1])
    turn = np.clip(turn, -1.86, 1.86)
    rotation = spin(turn[:, None] * UP)
    axis = np.cross(UP, apply(rotation, base))
    delta = spin(axis * smooth(weight * (dec - pitch) * 0.62, 0.08 * fps)[:, None]) @ rotation
    # Filter in world space before distributing cervical rotation.
    corrected = polar(smooth(delta @ old, 0.062 * fps))
    delta = corrected @ old.swapaxes(1, 2)
    neck = unit(p[:, 14] - p[:, 15])
    twist = spin(neck * (0.38 * turn)[:, None])
    w[:, 15, :, :3] = twist @ w[:, 15, :, :3]
    w[:, [14, 12, 13], :, :3] = delta[:, None] @ w[:, [14, 12, 13], :, :3]
    for j in (12, 13):
        p[:, j] = p[:, 14] + apply(delta, p[:, j] - p[:, 14])
