"""Small reproducibility and rejection cases. No videos, accelerators or external weights."""

import json
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import polars as pl
import pytest
from scripts import eval_opponent_ids
from scripts.eval_opponent_ids import Samples, keysets

from aifootball.analytics.kit_identity import _co_visible_split


def test_uniform_sampling_and_extra_frames_only_for_nearby_actions():
    keys = [(k, i * 200) for i in range(23) for k in range(1, 8)]
    view = dict(
        rows=[dict(track_id=1, start_ms=0, recipient_track_id=2, end_ms=1000)],
        finish_review=[dict(track_id=3, at_ms=2000, assist_track_id=4, assist_ms=1300)],
    )
    base, extra = keysets(keys, view, [dict(track_id=5, at_ms=1500)], [dict(track_id=6, ms=200)])
    assert base == [k for k in keys if k[1] % 600 == 0]
    assert not set(base) & set(extra)
    assert (1, 2000) in extra and (1, 2200) not in extra
    assert {k for k, _ in extra} == set(range(1, 7))


def test_co_visible_only_if_modes_overlap_repeatedly():
    parent = np.array([[0.7, 0.7], [0.0, -1.0]])
    refined = np.eye(2)
    samples = np.vstack([np.repeat([r], 30, axis=0) for r in refined])
    clips = np.asarray([(tid, i * 600) for tid in (4, 5) for i in range(30)])
    assert _co_visible_split(parent, refined, samples, clips)
    clips[30:, 1] += 50000
    assert not _co_visible_split(parent, refined, samples, clips)


def test_crop_keys_and_duplicate_detection(tmp_path):
    with ZipFile(tmp_path / 'sample.zip', 'w') as archive:
        data = cv2.imencode('.jpg', np.zeros((20, 20, 3), np.uint8))[1].tobytes()
        archive.writestr('1_2.jpg', data)
        assert Samples(archive)[1, 2].shape == (20, 20, 3)
        archive.writestr('01_2.jpg', data)
        with pytest.raises(ValueError, match='Duplicate'):
            Samples(archive)


def test_never_identify_from_a_permanently_clipped_track():
    boxes = pl.DataFrame({'track_id': [1, 1, 2, 2], 'y2': [1079.9, 1078.0, 1080.0, 710.0]})
    windows = [{'track_id': i} for i in [1, 2, 3]]
    assert eval_opponent_ids.visible_tracks(windows, boxes, 1080) == [windows[1]]
    with pytest.raises(ValueError):
        eval_opponent_ids.visible_tracks(windows, boxes, 0)


def test_cli_creates_one_private_result_and_refuses_to_replace_it(tmp_path, monkeypatch):
    cfg = tmp_path / 'inputs.json'
    out = tmp_path / 'results.json'
    cfg.write_text('{"side":"home"}')
    calls = []
    monkeypatch.setattr(sys, 'argv', ['opponents', '--config', str(cfg), '--out', str(out)])
    monkeypatch.setattr(eval_opponent_ids, 'process', lambda c: calls.append(c) or {'team': 'Команда А'})
    eval_opponent_ids.main()
    assert json.loads(out.read_bytes()) == {'team': 'Команда А'}
    assert out.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        eval_opponent_ids.main()
    assert calls == [{'side': 'home'}]
