"""Choose a complete motion for each continuous track, keeping validation points out of the decision."""

import numpy as np
from kit_balance import shoe
from kit_brace_fall import seated
from kit_motion import XZ, dot, norm
from kit_pose_solver import NODES, projection
from kit_stride import patch_data


def choose(w, candidates, model, pair, cam, fit, fps):
    if len(w) < 8:
        return w
    from kit_brace import centre, contacts, course, transfer

    p = w[:, :, :, 3]
    fast = norm(np.diff(p[:, 23], axis=0)) * fps >= 3.0
    turn = course(p, fps)[2][:-1] >= 0.50
    keep = turn | fast
    _, height, step, point = contacts(w, model, pair)
    lateral, offset, load, _ = transfer(p, step, height, point, fps)
    support = turn & (load > 0.24)
    com = centre(p)
    falls = list(seated(p, fps))
    indices = np.arange(len(w) - 1)
    orig = [patch_data(shoe(w[:, model.bones] @ model.inv, ps)) for ps in pair]
    obs = fit[:, :, 2] > 0.5

    def score(q):
        xyz = q[:, :, :, 3]
        screen, deriv = projection(xyz[:, NODES], cam)
        error = norm(screen - fit[:, :, :2]) / norm(deriv[:, :, 1]).clip(10)
        penalty = 0.40 * np.minimum(0.22, error[obs]).sum()
        change = dot((centre(xyz) - com)[:-1], lateral[:-1])
        penalty += 4.5 * np.sum(abs(offset[support] - change[support]))
        acceleration = norm(np.diff(xyz[:, [2, 6]], 2, axis=0)) * fps**2
        penalty += 0.055 * np.percentile(acceleration, 95) + 0.003 * acceleration.max()
        for ps, (v, h, dx) in zip(pair, orig, strict=True):
            sole = shoe(q[:, model.bones] @ model.inv, ps)
            old = h <= 0.02
            was = old & (norm(dx) * fps > 0.7)
            _, level, step = patch_data(sole)
            new = level <= 0.02
            speed = norm((sole[indices + 1, :, v] - sole[indices, :, v]) * XZ) * fps
            now = new & (norm(step) * fps > 0.7)
            for mask, importance in [(turn, 1.3), (fast, 1.0)]:
                low = old & mask
                penalty += importance * (
                    2.5 * (now & mask).sum() + 2.45 * (low & (speed > 0.7)).sum() + 0.51 * speed[low].sum()
                )
                penalty += importance * (3.25 * (low & ~was & ~new).sum() + 2.8 * (mask & now & ~was).sum())
            penalty += 0.55 * (keep & was & ~new).sum()
        return penalty

    # A missing plant is expected while one leg is airborne. Rank these
    # candidates by the observed swing, including only fitting frames.
    if falls:

        def swing_error(q):
            xy = projection(q[:, :, :, 3][:, NODES], cam)[0]
            vals = []
            for onset, side in falls:
                ids = (abs(np.arange(len(p)) - onset) <= round(0.3 * fps)) & obs[:, 10 + side]
                vals.extend(norm(xy[ids, 10 + side] - fit[ids, 10 + side, :2]))
            return np.mean(vals) if vals else score(q)

        return min(candidates, key=swing_error)
    options = [w, *candidates]
    return min(options, key=score)
