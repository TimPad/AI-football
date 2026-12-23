import numpy as np
import pytest
from scripts.prepare_link_review_v26 import render, select_links


def test_only_selected_links_including_recovered_not_controls():
    row = dict(key='s-1-2', g='s', a=1, b=2, start=1.0, end=1.4, team='A')
    tracks = [dict(track_id=i, team='A', role='player') for i in [1, 2, 3]]
    snap = {'run': {'tracks': {'tracks': tracks}}, 'ass': {}, 'protected': []}
    boxes = {i: np.array([[t, 10, 20, 30, 40]]) for i, t in enumerate([1.0, 1.4, 1.9], 1)}
    control = {**row, 'key': 's-3-4'}
    batch = {'base': {'s-1-2'}, 'recovered': {'s-2-3': 'short'}, 'controls': set(), 'extra_controls': {'s-3-4'}}
    other = dict(row, key='s-2-3', a=2, b=3, start=1.4, end=1.9)
    rows = [row, other, control]
    assert list(select_links(rows, batch, snap, boxes)) == [(row, 'motion'), (other, 'occlusion')]
    with pytest.raises(ValueError):
        list(select_links(rows + [other], batch, snap, boxes))
    with pytest.raises(ValueError):
        list(select_links(rows, batch, {**snap, 'protected': [3]}, boxes))
    with pytest.raises(ValueError):
        list(select_links(rows, batch, {**snap, 'ass': {'2': {'player_id': None}}}, boxes))
    tracks[1]['team'] = 'B'
    with pytest.raises(ValueError):
        list(select_links(rows, batch, snap, boxes))


def test_two_focus_frames_and_no_interpolated_box(tmp_path):
    import av

    src = tmp_path / 'source.mp4'
    dst = tmp_path / 'review.mp4'
    with av.open(str(src), 'w') as f:
        stream = f.add_stream('libx264', rate=50)
        stream.width, stream.height = 320, 180
        for _ in range(200):
            frame = av.VideoFrame.from_ndarray(np.zeros((180, 320, 3), np.uint8), format='bgr24')
            for packet in stream.encode(frame):
                f.mux(packet)
        for packet in stream.encode():
            f.mux(packet)
    with av.open(str(src)) as f:
        focus, resume = render(
            f, f.streams.video[0], np.array([[1.8, 10, 20, 30, 90]]), np.array([[2.2, 80, 40, 120, 110]]), 25, dst
        )
    assert (focus, resume) == (1.6, 2.0)
    with av.open(str(dst)) as f:
        for i, frame in enumerate(f.decode(video=0)):
            if i in (40, 45, 50):
                p = frame.to_ndarray(format='bgr24')
                assert p[:288, 745:].max() > 180 and p[288:, 745:].max() > 180
                if i == 45:
                    assert p[:, :726].max() < 30
                else:
                    assert p[:, :726].max() > 180
        assert i > 50


def test_closeups_prefer_visible_neighbor_without_moving_the_boundary():
    from scripts.prepare_link_review_v26 import nearby_portrait

    rows = np.array([[0, 100, 10, 140, 110], [0.4, 110, 15, 150, 115], [0.6, 185, 20, 200, 40]])
    assert nearby_portrait(rows, (140, 200), 0.6)[0] == 0.4
    assert nearby_portrait(rows[::-1], (140, 200), 0)[0] == 0
