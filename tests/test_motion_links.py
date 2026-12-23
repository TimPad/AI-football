"""Synthetic motion, association, control folds and non-duplicated time."""

import numpy as np
import pytest
from scripts.eval_motion_links import evaluate
from scripts.report_motion_links import covered_seconds, summarize, time_credits

from aifootball.analytics.motion_links import METHODS, motion_features, mutual, predict, score, variants


def walk(t):
    return np.c_[t, t * 1.25, 3 - 0.8 * t]


@pytest.mark.parametrize('imm', [True, False])
def test_velocity_and_uncertainty(imm):
    a = walk(np.linspace(0, 0.64, 17))
    x, p = predict(a, 0.74, imm=imm)
    np.testing.assert_allclose(x[:2], walk(np.array([0.74]))[0, 1:], atol=0.06)
    assert np.min(np.linalg.eigvalsh(p)) > 0
    assert np.trace(predict(a, 1.5, imm=imm)[1]) > np.trace(p)
    with pytest.raises(ValueError):
        predict(a[::-1], 0.75, imm=imm)


def test_motion_before_and_after_the_contact():
    a = walk(np.linspace(0, 0.64, 17))
    b = walk(np.linspace(0.84, 1.48, 17))
    obs = dict(cam=1, left=a, right=b, fwd=[0.01, 0.01, 0.01], rev=[0.01, 0.01, 0.01])
    true = motion_features(obs)
    wrong = motion_features(dict(obs, right=b + [0, 2, 0]))
    assert all(true[k] > wrong[k] for k in ('CV', 'KF', 'BiKF', 'IMM', 'Hybrid'))
    turn = motion_features(dict(obs, right=b * [1, -1, 1] + [0, 2 * b[0, 1], 0]))
    assert true['BiKF'] > turn['BiKF'] and true['KF'] == turn['KF']
    with pytest.raises(ValueError):
        motion_features(dict(obs, right=a))


def test_no_visual_support_without_correspondences():
    obs = dict(
        cam=1,
        left=walk(np.linspace(0, 0.64, 17)),
        right=walk(np.linspace(0.84, 1.48, 17)),
        fwd=[None] * 3,
        rev=[None] * 3,
    )
    vals = motion_features(obs)
    assert vals['KCF'] == vals['CSRT'] == vals['flow'] == 0
    assert motion_features(dict(obs, cam=0))['Hybrid'] < vals['Hybrid']
    assert score([dict(sim=1, **vals)], ('CSRT',))[0] < 0.64


def test_mutual_margin_per_game():
    rows = [dict(g=g, a=a, b=b) for g, a, b in [('s', 1, 2), ('s', 1, 3), ('s', 5, 3), ('j', 1, 2)]]
    assert mutual(rows, [0.91, 0.89, 0.98, 0.85]).tolist() == [False, False, True, True]
    assert mutual(rows, [0.90, 0.90, 0.90, 0.90]).tolist() == [False, False, False, True]


def test_controls_do_not_train_on_held_out_match():
    assert len(set(variants())) == 127

    def row(g, method, label):
        return dict(key=g + '-1-2', g=g, a=1, b=2, label=label, sim=0.45, **{k: float(k == method) for k in METHODS})

    rows = [
        row('j', 'KF', 'yes'),
        row('r', 'CV', 'yes'),
        row('s', 'CV', 'no'),
        row('m', 'CSRT', 'anchor'),
        row('h', 'KF', 'veto'),
    ]
    out = evaluate(rows)
    assert (
        out['LOMO']['selected']['s']
        == evaluate([*rows[:2], dict(rows[2], label='yes'), *rows[3:]])['LOMO']['selected']['s']
    )
    assert out['CSRT']['keys'] == ['m-1-2']
    assert all('h-1-2' not in x['keys'] for x in out.values())


def test_covered_seconds_excludes_gaps_and_unions_possessions():
    assert covered_seconds([0, 0.04, 0.08, 0.52, 0.56], [(0.02, 0.08), (0.04, 0.55)], 0.04) == pytest.approx(
        (0.12, 0.09)
    )
    with pytest.raises(ValueError):
        covered_seconds([0.2, 0.1], [], 0.04)


def test_conflicting_owners_duplicate_edges_and_overlapping_assignments():
    item = dict(g='s', track=7, owner='u', full=1.0, live=0.4, intervals=[[1, 2]])
    links = {'a': item, 'b': item}
    grades = {'a': ['ok'], 'b': ['ok'], 'c': ['ok'], 'd': ['unclear']}
    assert summarize(['a', 'b', 'd'], grades, time_credits(links, grades))['seconds'] == 1
    assert not time_credits(dict(links, c=dict(item, owner='v')), grades)
    assert not time_credits(dict(links, c=dict(item, track=8, intervals=[[1.99, 2.1]])), grades)
    assert len(time_credits(dict(links, c=dict(item, track=8, intervals=[[2, 2.1]])), grades)) == 3


def test_stabilization_recovers_camera_pan():
    import cv2
    from scripts.motion_video import measure_camera

    image = np.random.default_rng(42).integers(0, 255, (270, 480), dtype=np.uint8)
    moved = cv2.warpAffine(image, np.float32([[1, 0, 4], [0, 1, 2]]), (480, 270))
    warp, valid = measure_camera(image, moved)
    assert valid
    np.testing.assert_allclose(warp[:2, 2], [4, 2], atol=0.4)
    blank = np.zeros_like(image)
    assert not measure_camera(blank, blank)[1]


def test_visual_trackers_on_synthetic_target():
    import cv2

    if not hasattr(cv2, 'TrackerCSRT_create'):
        pytest.skip('Use the isolated contrib wheel for the visual test')
    from scripts.motion_video import follow

    texture = np.random.default_rng(2026).integers(50, 255, (54, 30, 3), dtype=np.uint8)
    frames = []
    for dx in range(0, 9, 2):
        f = np.zeros((150, 240, 3), dtype=np.uint8)
        f[50:104, 80 + dx : 110 + dx] = texture
        frames.append(f)
    errors = follow(frames, np.array([80, 50, 110, 104]), np.array([88, 50, 118, 104]))
    assert len(errors) == 3
    assert all(v is not None and v < 0.15 for v in errors)
