"""Small synthetic fixtures. No checkpoint, participant data or local scene assets."""

from types import SimpleNamespace

import numpy as np
import pytest
from kit_field_join import combine, compose, feather, follow_arms
from kit_field_obs import bridge
from kit_humor import ORDER, Humor, canonical, predict, state_vector
from kit_motion import norm, segments
from scipy.spatial.transform import Rotation


def rig(n):
    source = np.tile(np.eye(4), (26, 1, 1))
    source[:, 1, 3] = np.arange(26) * 0.05
    source[:, 2, 3] = 0.1 * np.sin(np.arange(26))
    bones = [23, *range(23)]
    model = SimpleNamespace(
        bones=bones, parent={i: 23 for i in range(23)}, world=source, inv=np.linalg.inv(source[bones])
    )
    return np.tile(source[:, :3], (n, 1, 1, 1)), model


def test_local_coordinates_are_invariant_to_pan_and_yaw():
    w, model = rig(11)
    w[:, :, :, 3] += np.linspace(0, 1, len(w))[:, None, None] * np.array([0.7, 0, 0.2])
    s, c = state_vector(w, model, 25)
    r = Rotation.from_euler('y', 1.23).as_matrix()
    q = r @ w
    q[:, :, :, 3] += [8, 0, -15]
    v, _ = state_vector(q, model, 25)
    assert s.shape == (len(w), 339)
    assert len(set(ORDER)) == 22
    np.testing.assert_allclose(s, v, atol=1.0e-10)
    np.testing.assert_allclose(np.linalg.det(c), 1, atol=1.0e-10)
    np.testing.assert_allclose(np.linalg.det(canonical(Rotation.from_euler('z', [[np.pi / 2]]).as_matrix())), 1)
    assert (state_vector(w[:1], model, 25)[0][:, -66:] == 0).all()


def test_prediction_scale_and_contact_order():
    w, model = rig(2)
    net = SimpleNamespace(
        predict=lambda x: (np.tile([1.0, 0.0, 0.0], (len(x), 22, 1)), np.tile(np.arange(9), (len(x), 1)))
    )
    delta, contact = predict(net, w, model, 25)
    np.testing.assert_allclose(delta[:, 0, 0], -1.2)
    assert contact[:, 4].tolist() == [4, 4]


def test_reject_foreign_checkpoint_before_deserialization(tmp_path):
    p = tmp_path / 'wrong.pth'
    p.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='official'):
        Humor(p)


def test_short_gaps_only_and_no_input_overwrite():
    obs = np.zeros((14, 23, 3))
    xy = np.column_stack([np.arange(14), np.zeros(14)])
    obs[[1, 4, 13], 2] = [[4, 1, 1], [7, 1, 1], [16, 1, 1]]
    out = bridge(obs, xy, np.ones(14) * 30, 25)
    np.testing.assert_allclose(out[2, 2], [5, 1, 0.79])
    assert not out[5:13].any() and not out[0].any() and not obs[2].any()


def test_no_tracking_across_time_or_space_gaps():
    w, _ = rig(5)
    meta = np.zeros((5, 4), int)
    meta[:, 0] = [0, 1, 3, 4, 5]
    w[4, 23, 0, 3] += 1.0
    assert [g.tolist() for g in segments(meta, w)] == [[0, 1], [2, 3], [4]]
    np.testing.assert_array_equal(feather(np.ones(6, bool), 4), np.ones(6))
    assert feather(np.array([1, 0, 1, 1], bool), 3)[1] == 0


def test_antipodal_blend_preserves_lengths_and_fixed_endpoints():
    w, model = rig(11)
    turn = Rotation.from_euler('y', np.linspace(3.04, 3.24, len(w))[:, None]).as_matrix()
    goal = turn[:, None] @ w
    gain = np.linspace(0, 1, len(w))
    q = combine(w, goal, gain, model)
    np.testing.assert_allclose(q[0], w[0])
    np.testing.assert_allclose(q[-1], goal[-1])
    np.testing.assert_allclose(
        norm(q[:, :23, :, 3] - q[:, 23:24, :, 3]), norm(w[:, :23, :, 3] - w[:, 23:24, :, 3]), atol=1.0e-8
    )
    assert norm(np.diff(q[:, 23, :, 0], axis=0)).max() < 0.4


def test_guarded_arms_and_no_evidence_fallback():
    w, model = rig(12)
    w[3, 8, 2, 3] += 0.08
    q = w.copy()
    follow_arms(q, np.arange(len(q)) > 1, 25)
    np.testing.assert_allclose(q[:2], w[:2], atol=1.0e-10)
    for j in [9, 10, 17, 18]:
        np.testing.assert_allclose(norm(q[:, j, :, 3] - q[:, j - 1, :, 3]), norm(w[:, j, :, 3] - w[:, j - 1, :, 3]))
    out = compose(w, q, None, np.zeros(12, bool), None, 25, model, None, None, None, None, None)
    np.testing.assert_array_equal(out, w)
