"""Reduce contradictory turns when face and both leg bends agree in the image."""

import numpy as np
from kit_dive import falls
from kit_glide import proximity
from kit_look import image_basis
from kit_motion import UP, XZ, apply, dot, norm, protect, ramp, smooth, spin, unit
from kit_relay import compatible
from native_palm import place_elbow
from scipy.ndimage import maximum_filter1d


def yaw_track(w, cam, fit, fps):
    p = w[:, :, :, 3]
    screen = image_basis(cam, p[:, 23])[1][:, 0] * XZ
    right = unit(screen)
    scale = norm(screen).clip(10)
    nose = (fit[:, 0, 0] - fit[:, 3:5, 0].mean(1)) / scale
    trust = fit[:, [0, 3, 4], 2].min(1)
    bend = (fit[:, 13:15, 0] - 0.5 * (fit[:, 11:13, 0] + fit[:, 15:17, 0])) / scale[:, None]
    visible = fit[:, 11:17, 2].min(1)
    sign = np.sign(nose)
    confidence = ramp(0.31, 0.60, trust) * ramp(0.17, 0.48, visible) * ramp(0.023, 0.055, abs(nose))
    confidence *= ramp(0.007, 0.050, (bend * sign[:, None]).min(1))
    hip = unit(np.cross(p[:, 3] - p[:, 7], UP))
    torso = unit(np.cross(p[:, 10] - p[:, 18], UP))
    d = dot(hip, right) * sign
    e = dot(torso, right) * sign
    # Gate near a reversal. Side-stepping or looking over a shoulder alone
    # provides too little evidence to reorient the trunk.
    conflict = ramp(-0.055, -0.26, np.maximum(d, e))
    confidence *= conflict * ramp(0.68, 0.81, p[:, 23, 1]) * ramp(0.23, 0.36, p[:, 14, 1] - p[:, 23, 1])
    if confidence.max() < 0.12:
        return np.zeros(len(w))
    facing = unit(hip + torso)
    sense = np.sign(dot(facing, np.cross(right, UP))) * sign
    target = sense * np.clip(0.305 - 0.5 * (d + e), 0.0, 0.73)
    # Spread the shift over the preparation and follow-through. A local
    # quadratic penalty on angular velocity and acceleration avoids steps.
    eye = np.eye(len(w))
    v = np.diff(eye, axis=0)
    a = np.diff(v, axis=0)
    power = fps / 25
    mat = eye + 14 * power**2 * (v.T @ v) + 75 * power**4 * (a.T @ a)
    weight = 17 * confidence
    angle = np.linalg.solve(mat + np.diag(weight), weight * target)
    return angle


def realign(w, theta, share=0.77, reserve=0.0):
    # Turn at the waist and thorax. Preserve the face direction, wrist
    # articulation and foot contacts. Allow the shoulder sockets to move.
    p = w[:, :, :, 3]
    out = w.copy()
    q = out[:, :, :, 3]
    turn = spin(theta[:, None] * UP)
    hip = spin(share * theta[:, None] * UP)
    for j in (3, 7):
        q[:, j] = p[:, 23] + apply(hip, p[:, j] - p[:, 23])
    out[:, 23, :, :3] = hip @ w[:, 23, :, :3]
    chain = [22, 21, 20, 11, 19, 15]
    for j, weight in zip(chain, [share, 0.87, 1.0, 1.0, 1.0, 1.0], strict=True):
        out[:, j, :, :3] = spin(weight * theta[:, None] * UP) @ w[:, j, :, :3]
    q[:, 22] = p[:, 23] + apply(hip, p[:, 22] - p[:, 23])
    q[:, 21] = q[:, 22] + apply(hip, p[:, 21] - p[:, 22])
    q[:, 20] = q[:, 21] + apply(spin(0.87 * theta[:, None] * UP), p[:, 20] - p[:, 21])
    for j in (10, 11, 18, 19, 14, 15):
        q[:, j] = q[:, 20] + apply(turn, p[:, j] - p[:, 20])
    q[:, 12:14] += (q[:, 14] - p[:, 14])[:, None]
    for j in (10, 18):
        shift = q[:, j] - p[:, j]
        q[:, j - 2 : j] += shift[:, None]
        place_elbow(out, (j, j - 1, j - 2), p[:, j - 2] + 0.32 * shift, p[:, j - 1] - p[:, j])
    # Lower both hips together just enough for the less extensible leg.
    drop = np.zeros(len(w))
    for j in (1, 5):
        d = q[:, j + 2] - p[:, j]
        length = norm(p[:, j + 2] - p[:, j + 1]) + norm(p[:, j + 1] - p[:, j])
        slack = reserve * ramp(0.0, 0.25, abs(theta))
        ymax = np.sqrt(np.maximum(0, (length - slack - 0.00005) ** 2 - dot(d * XZ, d)))
        drop = np.maximum(drop, d[:, 1] - ymax)
    drop = np.maximum(drop, smooth(maximum_filter1d(drop, 5), 1.25))
    q[:, :24, 1] -= drop[:, None]
    for j in (1, 5):
        # Seed the whole leg in the new hip frame so IK reads both original lengths.
        q[:, j : j + 2] = p[:, j : j + 2] + (q[:, j + 2] - p[:, j + 2])[:, None]
        # Transport the bend plane instead of projecting the entire thigh
        # on the new reach axis. A near-straight knee can otherwise flip.
        axis = unit(p[:, j] - p[:, j + 2])
        thigh = p[:, j + 1] - p[:, j + 2]
        pole = thigh - axis * dot(thigh, axis)[:, None]
        place_elbow(out, (j + 2, j + 1, j), p[:, j], pole)
        q[:, j - 1] = q[:, j] + p[:, j - 1] - p[:, j]
    out[abs(theta) < 0.00001] = w[abs(theta) < 0.00001]
    return out


def steer(w, m, cam, fit, ball, fps, model, mesh):
    angle = yaw_track(w, cam, fit, fps)
    if not angle.any():
        return w
    p = w[:, :, :, 3]
    guard = protect(
        np.minimum.reduce([p[:, 23, 1] - 0.65, p[:, [8, 16], 1].min(1) - 0.25, 1.0e-12 - falls(m, w, fps)]), fps
    )
    dist = proximity(w, ball, model, mesh)
    # Retry a fast turn with a little knee flexion before reducing its extent.
    for alpha, share, reserve in [
        (1.0, 0.77, 0.0),
        (1.0, 0.64, 0.0),
        (1.0, 0.64, 0.008),
        (0.91, 0.67, 0.0),
        (0.83, 0.63, 0.0),
        (0.68, 0.75, 0.0),
        (0.45, 0.7, 0.0),
        (0.26, 0.65, 0.0),
    ]:
        trial = realign(w, alpha * guard * angle, share, reserve)
        if norm(trial[:, 23, :, 3] - p[:, 23]).max() > 0.041:
            continue
        if norm(trial[:, :8:4, :, 3] - p[:, :8:4]).max() > 0.0001:
            continue
        if compatible(trial, w, dist, ball, model, mesh):
            return trial
    return w
