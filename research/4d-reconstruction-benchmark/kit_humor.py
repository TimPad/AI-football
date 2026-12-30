"""One-step HuMoR motion prior on Man Base. No mesh/shape regression.

Reference architecture, transition convention and joint order
https://github.com/davrempe/humor (Rempe et al., ICCV 2021).
Inputs are an approximation of SMPL+H motion from a different rest pose.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from kit_motion import UP, XZ, norm, polar, swing, unit
from scipy.spatial.transform import Rotation

CHECKSUM = '3da80ea8d5911f2b665d4ca650ddad97f55430eb99a071d91af3370bcc45c740'
ORDER = np.array([23, 3, 7, 22, 2, 6, 21, 1, 5, 20, 0, 4, 15, 11, 19, 14, 10, 18, 9, 17, 8, 16])
# SMPL collar nodes are children of spine3.
PARENT = np.array([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])


class Humor:
    """Conditional prior and residual decoder. Evaluate the conditional mean, no sampling."""

    def __init__(self, path):
        path = Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUM:
            raise ValueError('Expected official HuMoR checkpoint')
        weights = torch.load(path, map_location='cpu', weights_only=True)['model']
        self.params = {k: t for k, t in weights.items() if k.startswith(('prior_net.', 'decoder.'))}
        if self.params['decoder.net.9.weight'].shape != (216, 560):
            raise ValueError('Wrong HuMoR decoder')

    def network(self, state, name, last, z=None):
        for j in range(0, last + 1, 3):

            def pair(i, name=name):
                key = f'{name}.net.{i}.'
                return self.params[key + 'weight'], self.params[key + 'bias']

            if z is not None:
                state = torch.cat([state, z], 1)
            state = F.linear(state, *pair(j))
            if j < last:
                state = F.relu(F.group_norm(state, 16, *pair(j + 1)))
        return state

    @torch.inference_mode()
    def predict(self, state):
        x = torch.as_tensor(state, dtype=torch.float32)
        z = self.network(x, 'prior_net', 12)[:, :48]
        out = self.network(x, 'decoder', 9, z)
        if not torch.isfinite(out).all():
            raise ValueError('Invalid prediction')
        # 3+3+3+3+21*3 = 75. Positions are increments, contacts are logits.
        return out[:, 75:141].reshape(-1, 22, 3).numpy(), out[:, 207:].sigmoid().numpy()


def smpl_rotations(w, model):
    skin = w[:, ORDER] @ model.inv[np.argsort(model.bones)[ORDER]]
    absolute = polar(skin[:, :, :, :3])
    # T-pose to Man Base relaxed arms, including the neutral elbow bend.
    bind = model.world[:, :3, 3]
    for s, shoulder in [(1.0, 10), (-1.0, 18)]:
        for j in (shoulder, shoulder - 1):
            delta = swing(np.array([s, 0.0, 0.0]), unit(bind[j - 1] - bind[j]))
            absolute[:, np.where(ORDER == j)[0][0]] = absolute[:, np.where(ORDER == j)[0][0]] @ delta
            if j == shoulder - 1:
                absolute[:, np.where(ORDER == j - 1)[0][0]] = absolute[:, np.where(ORDER == j - 1)[0][0]] @ delta
    return absolute


def canonical(rot):
    right = unit(-rot[:, :, 0] * XZ)
    # Fallback for a horizontal player with a vertical pelvis axis.
    bad = norm(right) < 0.5
    right[bad] = unit(np.cross(rot[bad, :, 2], UP))
    return np.stack([right, np.cross(UP, right), np.broadcast_to(UP, right.shape)], axis=1)


def state_vector(w, model, fps):
    p = w[:, :, :, 3][:, ORDER].copy()
    a = smpl_rotations(w, model)
    root = a[:, 0]
    c = canonical(root)
    pose = a[:, PARENT].swapaxes(-1, -2) @ a[:, 1:]
    # A single isolated pose has zero motion. Never difference across a cut.
    vel = np.zeros_like(p)
    angular = np.zeros_like(p[:, 0])
    if len(w) > 1:
        vel = np.gradient(p, axis=0) * fps
        dv = Rotation.from_matrix(root[1:] @ root[:-1].swapaxes(-1, -2)).as_rotvec() * fps
        angular = (np.vstack([dv[:1], dv]) + np.vstack([dv, dv[-1:]])) * 0.5
    t = c.swapaxes(-1, -2)
    joints = (p - p[:, :1] * XZ) @ t
    jvel = vel @ t
    v = np.concatenate(
        [
            joints[:, 0],
            jvel[:, 0],
            (c @ root).reshape(len(w), 9),
            (angular[:, None] @ t)[:, 0],
            pose.reshape(len(w), 189),
            joints.reshape(len(w), 66),
            jvel.reshape(len(w), 66),
        ],
        axis=1,
    )
    return v, c


def predict(net, w, model, fps):
    state, c = state_vector(w, model, fps)
    dp, contacts = net.predict(state)
    # Convert the 30 Hz displacement to mean velocity, then to the replay clock.
    return (dp @ c) * (30 / fps), contacts
