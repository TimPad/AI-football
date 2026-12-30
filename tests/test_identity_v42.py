"""Stationary contacts and same-frame duplicates on synthetic tracks."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.association import associate_people
from aifootball.perception.boundary_repair import with_visual_ids
from aifootball.perception.camera_motion import MATRIX
from aifootball.perception.kit_samples import SHAPE
from aifootball.perception.stoppage_repair import repair_stoppages
from test_association import observations
from test_identity_v38 import describe, frame, segment


def run(rows, venue, *, reverse=False, block=None):
    ids = rows['track_id'].to_numpy()
    person = np.where(ids < 10, 1, ids)
    if block == 'appearance':
        person[ids == 2] = 2
    _, features, witnesses, kit = describe(rows, person)
    size = rows['frame_id'].max() + 1
    matrix = np.tile(np.eye(3), (size, 1, 1))
    if block == 'camera':
        matrix[:, 0, 2] = np.arange(size) * 8
    reg = pl.DataFrame(
        dict(
            frame_id=np.arange(size),
            ts=np.arange(size) * 0.04,
            status=['ok'] * size,
            **dict(zip(MATRIX, matrix.reshape(size, 9).T, strict=True)),
        )
    )
    if block == 'witnesses':
        witnesses = {}
    if block == 'bench':
        venue = replace(venue, bench=(9.0, 11.0, 0.0))
    out, log = repair_stoppages(
        rows.reverse() if reverse else rows,
        replace(venue, frame_width=400, frame_height=200),
        features,
        witnesses,
        kit,
        [],
        [],
        [],
        [dict(reason='accepted', identity_link=[1, 55])] if block == 'reserved' else [],
        None if block == 'registration' else reg.reverse(),
    )
    json.dumps(log, allow_nan=False)
    return out, log


def bystanders(stop):
    people = [segment(k, 0, stop) for k in range(11, 17)]
    for i, path in enumerate(people):
        for row in path:
            row.update(x1=160.0 + 25 * i, x2=180.0 + 25 * i, foot_x=170.0 + 25 * i)
    return people


@pytest.mark.parametrize(
    'block',
    [
        None,
        'camera',
        'registration',
        'bench',
        'witnesses',
        'reserved',
        'appearance',
        'team',
        'role',
        'stationary',
        'speed',
        'competition',
    ],
)
def test_touchline_requires_a_crossing_and_clean_anchors(venue, block):
    screen = segment(10, 0, 98)
    for r in screen:
        delta = 3 if block == 'stationary' else np.clip(46 - r['frame_id'], -6, 6)
        r.update(team='B', x1=90.0 + delta, x2=110.0 + delta, y2=110.0)
    data = frame(
        segment(1, 0, 45),
        segment(2, 48, 98),
        screen,
        *bystanders(98),
        *([segment(3, 48, 98)] if block == 'competition' else []),
    )
    player = pl.col('track_id') < 10
    second = pl.col('track_id') == 2
    contact = pl.col('frame_id').is_between(43, 49)
    data = data.with_columns(
        foot_y=pl.when(player).then(2.0).otherwise('foot_y'),
        visibility=pl.when(player & contact).then(pl.lit('occluded')).otherwise('visibility'),
    )
    if block == 'team':
        data = data.with_columns(team=pl.when(second).then(pl.lit('B')).otherwise('team'))
    if block == 'role':
        data = data.with_columns(role=pl.when(second).then(pl.lit('referee')).otherwise('role'))
    if block == 'speed':
        data = data.with_columns(foot_x=pl.when(second).then(250.0).otherwise('foot_x'))
    out, events = run(data, venue, block=block)
    if block:
        assert data.equals(out) and not any(e['reason'] == 'accepted' for e in events)
        return
    (e,) = events
    assert e['reason'] == 'accepted' and e['evidence'] == 'touchline_screen'
    assert e['anchors']['frames'] == [42, 50]
    assert out.drop('track_id').equals(data.drop('track_id')) and 2 not in out['track_id']
    again, log = run(data, venue, reverse=True)
    assert again.equals(out) and log == events


@pytest.mark.parametrize(
    'block', [None, 'clean_tail', 'not_contained', 'team', 'reserved', 'camera', 'appearance', 'missing_screen']
)
def test_short_goal_area_fragment_requires_two_sides_and_exact_duplicates(venue, block):
    left = segment(1, 0, 50)
    middle = segment(3, 57, 64)
    right = segment(2, 75, 125)
    for r in left + middle + right:
        r.update(x1=15.0, x2=35.0, y1=80.0, y2=100.0, foot_x=25.0)
    for r in middle:
        r.update(role='unknown', team=None)
    if block == 'team':
        for r in right:
            r['team'] = 'B'
    screen = segment(10, 0, 125)
    for r in screen:
        r.update(x1=6.0, x2=22.0, y1=63.0, y2=108.0)
    if block == 'missing_screen':
        screen = [r for r in screen if r['frame_id'] != 62]
    for r in [left[-1], *middle[-2:]]:
        r.update(x1=6.0, x2=22.0 if block != 'not_contained' else 45.0, y1=63.0, y2=108.0, conf=0.4)
        if block == 'not_contained':
            r['x1'] = 21.0
    data = frame(left, middle, right, screen, *bystanders(125))
    if block != 'clean_tail':
        data = data.with_columns(
            visibility=pl.when(pl.col('conf') < 0.6).then(pl.lit('occluded')).otherwise('visibility')
        )
    out, log = run(data, venue, block=block)
    if block:
        assert data.equals(out) and not any(e['reason'] == 'accepted' for e in log)
        return
    (e,) = log
    assert e['reason'] == 'accepted' and e['evidence'] == 'seated_return'
    assert [q['frame'] for q in e['duplicates']] == [49, 62, 63]
    assert set(out['track_id']) == set(data['track_id']) - {2, 3} and len(out) == len(data) - 3
    assert out.filter(pl.col('track_id') == 10).equals(data.filter(pl.col('track_id') == 10))
    assert not out.select('frame_id', 'track_id').is_duplicated().any()


def exchange():
    first = segment(1, 0, 103)
    middle = segment(3, 35, 46) + segment(3, 60, 115)
    second = segment(2, 118, 180)
    final = segment(4, 140, 200)
    for r in first + middle + second + final:
        f = r['frame_id']
        upper = (
            r['track_id'] == 1
            and (f < 60 or f >= 100)
            or r['track_id'] == 3
            and 60 <= f < 107
            or r['track_id'] == 2
            and f < 130
            or r['track_id'] == 4
        )
        top = 60.0 if upper else 76.0
        r.update(x1=88.0, x2=112.0, y1=top, y2=100.0)
        if f == 60 and r['track_id'] == 1:
            r['y1'] = 60.0
        if r['track_id'] == 1 and f >= 100:
            r['y2'] = 87.0
        if r['track_id'] == 2:
            r['team'] = 'B'
        if r['track_id'] == 3:
            r.update(role='unknown', team=None)
    middle = [r for r in middle if r['frame_id'] != 101]
    data = frame(first, middle, second, final, segment(10, 0, 200), *bystanders(200))
    return data.with_columns(
        visibility=pl.when(
            (pl.col('track_id') == 3)
            | ((pl.col('track_id') == 1) & (pl.col('frame_id') >= 60))
            | ((pl.col('track_id') == 2) & (pl.col('frame_id') < 130))
        )
        .then(pl.lit('occluded'))
        .otherwise('visibility')
    )


@pytest.mark.parametrize('block', [None, 'reserved', 'one_layer', 'same_team', 'no_exit', 'overlap', 'camera'])
def test_exchange_routes_both_people_or_neither(venue, block):
    data = exchange()
    if block == 'one_layer':
        data = data.with_columns(y1=pl.lit(60.0))
    if block == 'same_team':
        data = data.with_columns(team=pl.when(pl.col('track_id') == 2).then(pl.lit('A')).otherwise('team'))
    if block == 'no_exit':
        data = data.filter(pl.col('track_id') != 4).drop('_sample').with_row_index('_sample')
    if block == 'overlap':
        data = data.with_columns(ts=pl.when(pl.col('track_id') == 4).then(pl.col('ts') - 1.0).otherwise('ts')).sort(
            'ts', 'frame_id', 'track_id'
        )
    out, events = run(data, venue, block=block)
    if block:
        assert data.equals(out) and not any(e['reason'] == 'accepted' for e in events)
        return
    (event,) = events
    assert event['reason'] == 'accepted' and event['action'] == 'reroute'
    assert event['motion_break'] == [101] and len(out) == len(data) - 2
    visual = with_visual_ids(out, {'visual_ids': {b: a for a, b in event['identity_links']}})

    def owner(track, f):
        return visual.filter((pl.col('raw_track_id') == track) & (pl.col('frame_id') == f))['visual_id'].item()

    assert owner(1, 40) == owner(3, 90) == owner(1, 101) == owner(2, 120) == owner(4, 150)
    assert owner(3, 40) == owner(1, 90) == owner(3, 110) == owner(2, 150) != owner(4, 150)
    again, log = run(data, venue, reverse=True)
    assert out.equals(again) and events == log


def test_v42_skips_external_labels(venue, monkeypatch):
    from aifootball.perception import stoppage_repair

    data = observations(segment(1, 0, 20))
    with pytest.raises(ValueError, match='V42'):
        associate_people(data, venue, identity_version='v42')
    monkeypatch.setattr(stoppage_repair, 'repair_stoppages', lambda *args: pytest.fail('external labels'))
    out = associate_people(
        data, venue, identity_version='v42', embeddings=np.ones((len(data), 2)), kit=np.zeros((len(data), *SHAPE))
    )
    assert not out.stoppage_repairs and out.rows.height == data.height
