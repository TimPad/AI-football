"""Synthetic tests only. No organizer DB or real match media."""

import cv2
import numpy as np
import polars as pl
import pytest

from aifootball.perception.contact_flow import scan, single_part, verified
from aifootball.perception.contacts_v20 import Suggestion
from aifootball.perception.contacts_v21 import bound, refine, return_run, separated


def test_cut_keeps_only_the_matching_fragment():
    item = dict(candidate=2, start=0.0, end=0.12, support=[10, 11, 12, 13])
    parts = {2: [[0, 1.08, 20, 'B'], [1.08, 2, 21, 'A']]}
    times = [1, 1.04, 1.08, 1.12]
    assert bound(item, (1, 'A'), times, parts) == dict(item, start=0.08, support=[12, 13])
    assert item['support'] == [10, 11, 12, 13]
    parts[2][0][-1] = 'A'
    assert bound(item, (1, 'A'), times, parts) is None
    parts[2][0][1] = 1.10
    assert single_part(parts, 2, [1.08]) is None
    assert bound(item, (1, 'A'), times, parts) is None


def test_return_requires_a_gap_and_a_change_of_kit_on_the_other_track():
    samples = []
    colours = []
    for frame in range(-65, 30):
        t = frame / 25
        for k in (1, 2):
            if k == 1 and -2 < t < -0.2 or k == 2 and t < -1.5:
                continue
            samples.append([t, frame + 65, k, 1, 1, 20, 50, 0.9])
            colours.append([200 if k == 2 and t >= 0 else 20, 100, 100])
    obs, lab = np.array(samples), np.array(colours)
    mask = dict(track_id=2, sam=0.8, sam_gap=0.2, leader=True, rev=0.8)
    assert return_run(obs, lab, 1, mask) == Suggestion('before_return', -1.48, -0.24)
    assert return_run(obs, lab, 1, dict(mask, rev=0)) is None
    interrupted = ~((obs[:, 0] < -0.6) & (obs[:, 0] > -0.9))
    assert return_run(obs[interrupted], lab[interrupted], 1, mask) is None
    assert return_run(obs, np.zeros_like(lab), 1, mask) is None


def test_late_requires_contiguous_separation():
    rows = []
    for i in range(8):
        for k in [1, 2]:
            left = 20 if k == 2 and i >= 3 else 0
            rows.append([1.2 + i * 0.04, i, k, left, 1, left + 17, 70, 0.8])
    obs = np.array(rows)
    late = Suggestion('after', 1.2, 1.48)
    cue = separated(obs, 1, 2, late)
    assert cue.kind == 'late' and cue.start == pytest.approx(1.32)
    assert separated(obs[obs[:, 1] != 7], 1, 2, late) is None
    obs[-3, 3] = 0
    assert separated(obs, 1, 2, late) is None


@pytest.mark.parametrize('flow', [None, dict(forward=62, backward=0, stay=0), dict(forward=62, backward=61, stay=40)])
def test_one_way_and_ambiguous_evidence_is_insufficient(flow):
    assert not verified(dict(torso=flow, hips=flow) if flow else None)


def test_partial_occlusion_needs_cross_check():
    partial = dict(forward=0, backward=45, stay=0)
    full = dict(forward=60, backward=42, stay=0)
    assert verified(dict(torso=partial, hips=full))
    assert not verified(dict(torso=dict(partial, backward=0), hips=full))
    assert not verified(dict(torso=partial, hips=dict(full, stay=35)))


@pytest.fixture
def outage(tmp_path):
    """The textured player moves during the blackout. The original ID resumes on the distractor."""
    file = tmp_path / 'gap.mp4'
    writer = cv2.VideoWriter(str(file), cv2.VideoWriter.fourcc(*'mp4v'), 25, (480, 240))
    assert writer.isOpened()
    a = np.random.default_rng(42).integers(0, 160, (132, 72, 3), dtype=np.uint8)
    rows = []
    try:
        for i in range(48):
            img = np.zeros((240, 480, 3), np.uint8)
            x = 40 + 3 * i
            img[44:176, x : x + 72] = a
            img[44:176, 340:412] = 210
            writer.write(img)
            if 15 < i < 30:
                continue
            for key, lo, lum in [(1, x, 80)] if i <= 15 else [(1, 340, 210), (2, x, 80)]:
                rows.append(
                    dict(
                        ts=i / 25,
                        frame_id=i,
                        track_id=key,
                        conf=0.9,
                        x1=lo,
                        y1=44,
                        x2=lo + 72,
                        y2=176,
                        torso_l=lum,
                        torso_a=128,
                        torso_b=128,
                        role='player',
                    )
                )
    finally:
        writer.release()
    return file, pl.DataFrame(rows), {1: [[0, 2, 1, 'A']], 2: [[1.2, 2, 2, 'A']]}


def test_motion_uses_video_without_fabricated_frames(outage):
    video, tracks, parts = outage
    report = refine(video, tracks, [], parts)
    assert report['decisions'] == [] and report['outages']['count'] == 1
    (cue,) = report['outages']['checks']
    assert cue['status'] == 'review' and cue['source'] == 1 and cue['candidate'] == 2
    assert cue['support'] == list(range(30, 40))


def test_outage_blocked_by_either_lock_and_by_manual_cut(outage):
    _, tracks, parts = outage
    for key in [1, 2]:
        assert scan(None, tracks, parts, [(key, 1)])['checks'][0]['status'] == 'protected'
    parts[1] = [[0, 0.95, 11, 'A'], [0.95, 2, 12, 'A']]
    assert scan(None, tracks, parts, [])['checks'][0]['status'] == 'boundary'
