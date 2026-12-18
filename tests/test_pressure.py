"""Synthetic ball contacts and processor safeguards. No match labels or recordings."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball.analytics.pressure import possession_audit, reconcile
from aifootball.geometry.registration import boxes_to_reference, detections_to_reference
from aifootball.perception.pressure import pressure_owners, revise


def scene(t=None):
    if t is None:
        t = np.arange(7) / 20
    size = len(t)
    ball = pl.DataFrame(
        dict(frame_id=range(size), ts=t, x_m=np.arange(size) / 20, y_m=[1.0] * size, interpolated=[False] * size)
    )
    owners = ball.select('frame_id', 'ts', track_id=pl.lit(1), team=pl.lit('A'))
    players = {(k, p): (side, d, False) for k in range(size) for p, side, d in [(1, 'A', 1.6), (2, 'B', 0.4)]}
    return ball, owners, players, dict.fromkeys(range(size), 2), {0, 3}


def test_control_at_exact_threshold_and_live_seconds():
    args = scene()
    original = args[1].clone()
    out, [change] = revise(*args, [])
    assert out['team'].to_list() == ['B'] * 7
    assert args[1].equals(original)
    assert (change['end_s'], change['rims']) == (0.3, 2)
    report = possession_audit((0, 1), args[0], out, [change], [], [(0, 0.05)])
    assert report['possession_s'] == {'A': 0, 'B': 0.25}
    assert report['possession_pct'] == {'A': 0, 'B': 100}


@pytest.mark.parametrize(
    'bad',
    [
        'short',
        'few',
        'sparse',
        'gap',
        'stopped',
        'lost',
        'mixed',
        'interpolated',
        'stationary',
        'rims',
        'counter',
        'distant',
    ],
)
def test_unconfirmed_challenge_keeps_original_owner(bad):
    t = {
        'short': np.arange(7) / 21,
        'few': np.arange(4) / 10,
        'sparse': np.arange(10) / 30,
        'gap': [0.0, 0.05, 0.10, 0.15, 0.33, 0.38, 0.43],
    }.get(bad)
    ball, owners, players, contacts, rims = scene(t)
    if bad == 'sparse':
        contacts = dict.fromkeys([0, 2, 3, 6, 9], 2)
    if bad == 'stationary':
        ball = ball.with_columns(x_m=pl.lit(0.0))
    if bad == 'interpolated':
        ball = ball.with_columns(interpolated=pl.col('frame_id') < 3)
    if bad == 'lost':
        del players[3, 2]
    if bad == 'mixed':
        players[3, 2] = ('A', 0.1, False)
    if bad == 'rims':
        rims = {0}
    if bad == 'counter':
        contacts[3] = 1
    if bad == 'distant':
        players[3, 2] = ('B', 1.81, False)
    out, changes = revise(ball, owners, players, contacts, rims, [(0.12, 0.13)] if bad == 'stopped' else [])
    assert not changes and out.equals(owners)


def test_tail_without_detection_is_unassigned_and_bounded():
    ball, owners, players, contacts, rims = scene(np.arange(12) / 20)
    ball = ball.with_columns(interpolated=pl.col('frame_id') >= 7)
    out, [change] = revise(ball, owners, players, {k: v for k, v in contacts.items() if k < 7}, rims, [])
    assert change['until_s'] == 0.45
    assert out['frame_id'].to_list() == [*range(7), 10, 11]
    assert out['team'].to_list() == ['B'] * 7 + ['A', 'A']


def test_registered_video_confirms_contacts_but_not_a_frozen_frame(tmp_path):
    import av

    f = np.arange(9, dtype='int32')
    ts = f / 20
    x = 960 + f * 2
    video = tmp_path / 'contact.mp4'
    K = np.array([[1200, 0, 960], [0, 1200, 540], [0, 0, 1]])
    floor = np.array([[1, 0, 0], [0, -0.5, 0], [0, np.sqrt(0.75), 20]])
    venue = SimpleNamespace(H=np.linalg.inv(K @ floor), frame_width=1920, frame_height=1080, calib=None)
    reg = pl.DataFrame(
        dict(frame_id=f, status=['ok'] * len(f), **{f'h{k}': np.full(len(f), z) for k, z in enumerate(np.eye(3).flat)})
    )
    ball = pl.DataFrame(
        dict(
            frame_id=f,
            ts=ts,
            x_m=f / 30,
            y_m=np.zeros(len(f)),
            image_x=x * 1.0,
            image_y=np.full(len(f), 546.0),
            interpolated=[False] * len(f),
        )
    )
    raw = ball.select(
        'frame_id',
        'image_x',
        'image_y',
        cls=pl.lit('ball'),
        x1=pl.col('image_x') - 6,
        x2=pl.col('image_x') + 6,
        y1=pl.lit(534.0),
        y2=pl.lit(546.0),
    )
    owners = ball.select('frame_id', 'ts', track_id=pl.lit(1), team=pl.lit('A'))
    state = pl.concat(
        [
            ball.select(
                'frame_id',
                'interpolated',
                'y_m',
                x_m=pl.col('x_m') + offset,
                track_id=pl.lit(p),
                team=pl.lit(side),
                role=pl.lit('player'),
            )
            for p, side, offset in ((1, 'A', 1.6), (2, 'B', 0.05))
        ]
    )
    boxes = ball.select(
        'frame_id',
        track_id=pl.lit(2),
        x1=pl.col('image_x') - 12,
        x2=pl.col('image_x') + 12,
        y1=pl.lit(435.0),
        y2=pl.lit(546.0),
    )
    for frozen in (False, True):
        with av.open(str(video), 'w') as dst:
            stream = dst.add_stream('mpeg4', rate=20)
            stream.width, stream.height, stream.pix_fmt = 1920, 1080, 'yuv420p'
            yy, xx = np.indices((17, 17)) - 8
            for i, u in enumerate(x):
                img = np.full((1080, 1920), 65 if frozen else 60 + i * 6, np.uint8)
                if frozen:
                    u = 960
                img[532:549, u - 8 : u + 9][xx**2 + yy**2 <= 36] = 225
                dst.mux(stream.encode(av.VideoFrame.from_ndarray(img, format='gray')))
            dst.mux(stream.encode())
        out, changes = pressure_owners(video, ball, state, owners, boxes, raw, reg, venue, [])
        if frozen:
            assert not changes and out.equals(owners)
        else:
            assert len(changes) == 1 and changes[0]['rims'] >= 2 and out['team'].unique().to_list() == ['B']


def test_pass_requires_an_anchored_endpoint_and_cannot_follow_a_track_switch():
    wrong = dict(kind='pass', start_s=1.0, end_s=1.9, team='B', track_id=3, recipient_track_id=None, success=False)
    recovery = dict(kind='recovery', start_s=1.9, track_id=1, opponent_s=1.0, opponent_track_id=3)
    correct = wrong | dict(end_s=2.0, recipient_track_id=2, success=True)
    change = dict(old=1, new=2, start_s=2.0, end_s=2.4, until_s=2.4, old_contacts=[])
    assert reconcile([wrong, recovery], [correct], [change]) == [correct]
    assert not reconcile([], [correct], [change])
    assert reconcile([wrong, recovery], [correct], [change | {'old_contacts': [1.8, 2.1]}]) == [wrong]
    assert reconcile([wrong, recovery], [correct | {'end_s': 2.09}], [change]) == [wrong]


def test_no_pass_or_reverse_duel_from_losing_player():
    release = dict(kind='pass', start_s=2.4, end_s=3.0, team='A', track_id=1, recipient_track_id=3, success=True)
    change = dict(old=1, new=2, start_s=2.0, end_s=2.35, until_s=2.4, old_contacts=[])
    shot = dict(kind='shot', start_s=1.0)
    duel = dict(kind='duel', start_s=2.4, team='A', track_id=1, opponent_track_id=2, success=True)
    assert reconcile([release, shot], [duel], [change]) == [shot]
    assert reconcile([release], [duel], [change | {'old_contacts': [2.39]}]) == [release]


def test_registration_preserves_unsorted_rows_and_overlay_filter():
    ids = [3, 1, 3, 8, 2]
    det = pl.DataFrame(
        dict(
            frame_id=ids,
            x1=[20.0, 40.0, 70.0, 70.0, 0.0],
            x2=[25.0, 45.0, 75.0, 75.0, 5.0],
            y1=[0.0] * 5,
            y2=[10.0] * 5,
        )
    )
    mats = np.tile(np.eye(3), (3, 1, 1))
    mats[:, 0, 2] = [1, 2, 3]
    reg = pl.DataFrame(
        dict(frame_id=[1, 2, 3], status=['ok'] * 3, **{f'h{k}': col for k, col in enumerate(mats.reshape(3, 9).T)})
    )
    transformed = detections_to_reference(det, reg, [(0, 0, 0.1, 0.1)], (100, 100))
    assert transformed['frame_id'].to_list() == ids[:3]
    expected = [
        boxes_to_reference(np.array(r[1:]), mats[r[0] - 1])[0]
        for r in det.select('frame_id', 'x1', 'y1', 'x2', 'y2').head(3).rows()
    ]
    np.testing.assert_array_equal(transformed.select('x1', 'y1', 'x2', 'y2').to_numpy(), expected)


def test_one_duel_can_have_two_confirmed_segments_without_filling_the_gap():
    won = dict(kind='duel', start_s=1.0, track_id=2, opponent_track_id=1, success=True, team='B')
    old = won | dict(start_s=2.2)
    first = dict(start_s=1.0, end_s=1.5, until_s=1.5, new=2, old=1, old_contacts=[])
    second = first | dict(start_s=1.7, end_s=2.1, until_s=2.1)
    assert reconcile([old], [won], [first, second]) == [old]
    assert not reconcile([old], [won], [first, second | dict(old_contacts=[1.6])])
    assert not reconcile([old], [won], [first, second | dict(start_s=1.88)])
