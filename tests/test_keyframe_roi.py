"""Small synthetic clips with known motion. No models, service or participant data."""

import json
import sys

import cv2
import numpy as np
import polars as pl
import pytest
from scripts.track_roi import main

from aifootball.perception.keyframe_roi import PlayerROI
from aifootball.perception.roi_review import _match, review


def _frame(dx=0, dy=0):
    frame = np.zeros((180, 320, 3), np.uint8)
    frame[40 + dy : 120 + dy, 64 + dx : 104 + dx] = np.random.default_rng(42).integers(
        20, 250, (80, 40, 3), dtype=np.uint8
    )
    return frame


BOX = (64, 40, 104, 120)


def test_motion_is_summed_once_across_keyframes():
    tracker = PlayerROI(_frame(), BOX, interval=4)
    for i in range(1, 13):
        step = tracker.update(_frame(3 * i, i))
        assert step.committed == (i % 4 == 0)
        assert step.reason == ('period' if i % 4 == 0 else None)
        assert step.motion == pytest.approx((3 * i, i), abs=0.5)
        assert step.box == pytest.approx((64 + 3 * i, 40 + i, 104 + 3 * i, 120 + i), abs=0.5)
        if step.committed:
            np.testing.assert_array_equal(tracker.pending, [0, 0])


def test_weak_torso_triggers_early_refresh_with_visible_hips():
    tracker = PlayerROI(_frame(), BOX, interval=20)
    frame = _frame(2)
    frame[:54] = 0
    step = tracker.update(frame)
    assert step.reason == 'weak'
    assert step.support[0] < step.support[1]
    assert step.box is not None


def test_uncertain_contact_cannot_change_anchor_or_reset_accumulated_flow():
    tracker = PlayerROI(_frame(), BOX)
    anchor = tracker.anchor
    step = tracker.update(_frame(3), [(67, 40, 107, 120), (68, 40, 108, 120)])
    assert step.reason == 'contact' and not step.committed
    assert tracker.anchor is anchor
    assert tracker.pending[0] == pytest.approx(3, abs=0.2)
    tracker.update(_frame(6))
    next_step = tracker.update(_frame(9), [(73, 40, 113, 120)])
    assert next_step.reason == 'retry' and next_step.committed
    assert next_step.motion == pytest.approx((9, 0), abs=0.3)


def test_lost_roi_does_not_jump_to_a_new_player():
    blank = np.zeros_like(_frame())
    tracker = PlayerROI(_frame(), BOX, interval=10)
    for _ in range(5):
        step = tracker.update(blank)
        assert not step.committed and step.box is None
    assert tracker.lost
    assert tracker.update(_frame(), [BOX]).motion is None


def test_uniform_region_never_matches_an_arbitrary_template():
    flat = np.full_like(_frame(), 100)
    tracker = PlayerROI(flat, BOX)
    step = tracker.update(flat)
    assert step.reason == 'weak' and step.box is None and not step.committed


def test_bad_input_does_not_advance_the_track():
    with pytest.raises(ValueError):
        PlayerROI(_frame(), BOX, interval=0)
    with pytest.raises(ValueError):
        PlayerROI(_frame(), (-1, 40, 104, 120))
    tracker = PlayerROI(_frame(), BOX)
    with pytest.raises(ValueError):
        tracker.update(_frame()[:-1])
    with pytest.raises(ValueError):
        tracker.update(_frame(), [(0, 0, 10, np.nan)])
    assert tracker.age == 0


def test_no_vote_for_close_or_distant_detections():
    boxes = np.array([[0, 1, 7, *BOX], [0, 1, 8, 66, 40, 106, 120]])
    assert _match(BOX, boxes) is None
    assert _match(BOX, boxes[::-1]) is None
    assert _match((0, 0, 10, 20), boxes) is None
    assert _match(BOX, boxes[:1]) == 7


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / 'synthetic.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, (320, 180))
    assert writer.isOpened()
    rows = []
    try:
        for i in range(70):
            writer.write(_frame(2 * i))
            if i % 2 == 0 and i not in (28, 32):
                # Discontinuous frame IDs and sparse observations. Follow the moving pixels.
                rows.append(
                    dict(
                        ts=i / 30,
                        frame_id=500 + i,
                        track_id=7 if i < 30 else 9,
                        x1=64 + 2 * i,
                        y1=40,
                        x2=104 + 2 * i,
                        y2=120,
                    )
                )
    finally:
        writer.release()
    return path, pl.DataFrame(rows)


def test_review_follows_native_frames_and_keeps_source_intact(clip):
    video, tracks = clip
    before = tracks.clone()
    result, missing = review(video, tracks, [(530, 7), (530, 40)])
    assert tracks.equals(before)
    assert result['continuation'] == 9 and result['status'] == 'review'
    assert result['frames'] > 2 * result['observations']
    assert result['keyframes'][-1]['displacement_px'][0] > 60
    assert missing['status'] == 'missing_window'
    with pytest.raises(ValueError, match='match the video'):
        review(video, tracks.with_columns(ts=pl.col('ts') + 0.01), [(530, 7)])


def test_cli_skips_protected_contacts_and_refuses_overwrite(clip, tmp_path, monkeypatch):
    video, tracks = clip
    file = tmp_path / 'tracks.parquet'
    tracks.write_parquet(file)
    seed = dict(frame=530, source=7, status='review', role='player', previous=None)
    requests = tmp_path / 'contacts.json'
    requests.write_text(
        json.dumps(
            [
                seed,
                dict(seed, source=13, status='manual'),
                dict(seed, source=14, status='link'),
                dict(seed, source=15, previous=16),
                dict(seed, role='referee'),
            ]
        )
    )
    output = tmp_path / 'result.json'
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'track_roi',
            '--video',
            str(video),
            '--tracks',
            str(file),
            '--contacts',
            str(requests),
            '--output',
            str(output),
        ],
    )
    main()
    saved = output.read_bytes()
    (result,) = json.loads(saved)['tracks']
    assert result['continuation'] == 9
    with pytest.raises(SystemExit):
        main()
    assert output.read_bytes() == saved and pl.read_parquet(file).equals(tracks)


def test_parallel_windows_share_decoding_and_preserve_input_order(clip, monkeypatch):
    from aifootball.perception import roi_review

    video, tracks = clip
    calls = []
    frames = roi_review._frames

    def decode(*args):
        calls.append(args[1:])
        yield from frames(*args)

    expected = [review(video, tracks, [request])[0] for request in [(534, 7), (530, 7)]]
    monkeypatch.setattr(roi_review, '_frames', decode)
    actual = review(video, tracks, [(534, 7), (530, 7)])
    assert len(calls) == 1
    assert actual == expected


@pytest.mark.parametrize('track', [7, 9])
def test_neighbouring_manual_decision_protects_both_ends(clip, track):
    video, tracks = clip
    (result,) = review(video, tracks, [(530, 7)], protected=((534, track),))
    assert result['status'] == 'protected' and result['continuation'] is None


def test_drift_rechecks_position_before_next_period():
    tracker = PlayerROI(_frame(), BOX, interval=12)
    step = tracker.update(_frame(3), [(220, 40, 260, 120)])
    assert step.reason == 'drift'
    assert step.motion == pytest.approx((3, 0), abs=0.5)


def test_same_crossing_different_players_do_not_share_motion(tmp_path):
    path = tmp_path / 'pair.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 30, (320, 180))
    assert writer.isOpened()
    rows = []
    try:
        for i in range(60):
            frame = _frame(i, -30)
            frame[90:] = _frame(125 - i, 50)[90:]
            writer.write(frame)
            for track, x, y in [(1, 64 + i, 10), (2, 189 - i, 90)]:
                rows.append(dict(ts=i / 30, frame_id=i, track_id=track, x1=x, y1=y, x2=x + 40, y2=y + 80))
    finally:
        writer.release()
    left, right = review(path, pl.DataFrame(rows), [(25, 2), (25, 1)])
    assert [left['continuation'], right['continuation']] == [2, 1]
    assert left['keyframes'][-1]['displacement_px'][0] < -35
    assert right['keyframes'][-1]['displacement_px'][0] > 35
