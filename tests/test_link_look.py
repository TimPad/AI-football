"""Проверка связок склейки по внешности на концах фрагментов."""

from types import SimpleNamespace

import cv2
import numpy as np
import polars as pl

from aifootball.analytics.track_groups import MAX_GAP_S, track_groups
from aifootball.perception.link_look import (
    LINK_MIN_LOOK,
    LINK_MIN_LOOK_PTZ,
    PER_END,
    WINDOW_S,
    end_crops,
    end_picks,
    link_checker,
    link_score,
)
from test_track_groups import piece, state


def box_row(frame_id, track_id, box, fps=10):
    x1, y1, x2, y2 = box
    return {'frame_id': frame_id, 'ts': frame_id / fps, 'track_id': track_id, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}


def test_end_frames_are_nearest_to_the_joint_tall_and_not_covered():
    # Трек 1: 0–10 с, рамка 100 px; в 9,5–9,9 с торс закрыт рамкой трека 3; трек 2 — мелкий (50 px).
    rows = [box_row(k, 1, (100, 50, 140, 150)) for k in range(101)]
    rows += [box_row(k, 3, (95, 60, 145, 160)) for k in range(95, 100)]
    rows += [box_row(k, 2, (200, 100, 220, 150)) for k in range(101)]
    picks = end_picks(pl.DataFrame(rows), {(1, 'tail'), (1, 'head'), (2, 'head')})
    assert set(picks) == {(1, 'head'), (1, 'tail')}
    tail = [p['ts'] for p in picks[(1, 'tail')]]
    head = [p['ts'] for p in picks[(1, 'head')]]
    assert len(tail) == len(head) == PER_END
    assert all(10 - WINDOW_S <= t <= 10 for t in tail) and not any(9.45 < t < 9.95 for t in tail)
    assert max(tail) == 10.0 and min(head) == 0.0 and max(head) < 1.2  # ближайшие к стыку годные кадры


def test_crops_get_a_margin_around_the_box(tmp_path):
    from conftest import write_video

    video = write_video(tmp_path / 'clip.mp4', n_frames=40, fps=10, size=(400, 300))
    crops = end_crops(video, {(1, 'tail'): [{'ts': 1.0, 'box': [100, 50, 150, 150]}]})
    assert crops[(1, 'tail')][0].shape == (108, 58, 3)  # +4% высоты и +8% ширины с каждой стороны


def test_link_score_is_the_sum_of_two_cosines():
    a = (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert link_score(a, a) == 2.0
    assert link_score(a, (np.array([0.0, 1.0]), np.array([0.0, 1.0]))) == 1.0


def chains(rows, look):
    return [g['track_ids'] for g in track_groups(state(*rows), 20.0, look=look)]


def test_a_link_between_different_looking_people_is_dropped():
    rows = [piece(1, 'A', 0, 10, (5, 5), (10, 5)), piece(2, 'A', 12, 20, (11, 5), (15, 8))]
    asked = []

    def look(score):
        def check(pairs):
            asked.extend(pairs)
            return {p: score for p in pairs}

        return check

    assert chains(rows, look(LINK_MIN_LOOK - 0.1)) == []
    assert asked == [(1, 2)]
    assert chains(rows, look(LINK_MIN_LOOK + 0.1)) == [[1, 2]]
    # Нет годных кадров у одной из сторон — проверки нет, связка по движению остаётся.
    assert chains(rows, look(None)) == [[1, 2]]


def test_a_stricter_floor_drops_a_middling_link():
    rows = [piece(1, 'A', 0, 10, (5, 5), (10, 5)), piece(2, 'A', 12, 20, (11, 5), (15, 8))]

    def middling(pairs):
        return {p: (LINK_MIN_LOOK + LINK_MIN_LOOK_PTZ) / 2 for p in pairs}

    assert chains(rows, middling) == [[1, 2]]
    assert track_groups(state(*rows), 20.0, look=middling, min_look=LINK_MIN_LOOK_PTZ) == []


def test_broadcast_chains_bridge_long_gaps_but_check_looks_more_strictly():
    from aifootball.processor.job import chain_settings

    assert chain_settings(SimpleNamespace(is_ptz=True)) == {'max_gap_s': MAX_GAP_S, 'min_look': LINK_MIN_LOOK_PTZ}
    assert chain_settings(SimpleNamespace(is_ptz=False)) == {'max_gap_s': MAX_GAP_S, 'min_look': LINK_MIN_LOOK}
    # Пауза 8 с на трансляции склеивается, если человек на концах похож.
    rows = [piece(1, 'A', 0, 10, (5, 5), (10, 5)), piece(2, 'A', 18, 25, (11, 5), (15, 8))]
    settings = chain_settings(SimpleNamespace(is_ptz=True))
    groups = track_groups(state(*rows), 20.0, look=lambda pairs: {p: 1.9 for p in pairs}, **settings)
    assert [g['track_ids'] for g in groups] == [[1, 2]]


def test_link_checker_compares_tail_with_head_in_the_video(tmp_path):
    # Видео: до 5 с в рамке красный человек, после — синий. Треки 1 (0–4,8 с), 2 (5–7,3 с), 3 (7,5–9,8 с).
    path = tmp_path / 'clip.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*'mp4v'), 10, (400, 300))
    for k in range(100):
        frame = np.full((300, 400, 3), 200, np.uint8)
        frame[50:150, 100:140] = (0, 0, 255) if k < 50 else (255, 0, 0)
        writer.write(frame)
    writer.release()
    rows = [box_row(k, 1, (100, 50, 140, 150)) for k in range(49)] + [
        box_row(k, 2, (100, 50, 140, 150)) for k in range(50, 74)
    ]
    rows += [box_row(k, 3, (100, 50, 140, 150)) for k in range(75, 99)]  # трек 3 — тот же синий после трека 2
    unit = np.eye(4)[0]
    check = link_checker(path, pl.DataFrame(rows), lambda images: [unit for _ in images])
    scores = check([(1, 2), (2, 3)])
    assert scores[(1, 2)] < LINK_MIN_LOOK <= scores[(2, 3)]
