"""Scene-level recovery using synthetic observations and automatic features."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.boundary_repair import local_identities
from aifootball.perception.camera_motion import MATRIX
from aifootball.perception.scene_repair import repair_scenes
from test_identity_v38 import describe, frame, segment


def run(rows, venue, person, *, reverse=False, registration=None, witnesses=None, labels=None):
    _, features, scans, kit = describe(rows, person)
    out, journal = repair_scenes(
        rows.reverse() if reverse else rows,
        replace(venue, frame_width=400, frame_height=200),
        features,
        scans if witnesses is None else witnesses,
        kit,
        [],
        [],
        labels or [],
        registration,
    )
    json.dumps(journal, allow_nan=False)
    return out, journal


@pytest.mark.parametrize(
    'block',
    [
        None,
        'overlap',
        'velocity',
        'team',
        'role',
        'bench',
        'appearance',
        'tie',
        'alias',
        'missing',
        'clock',
        'occluded',
    ],
)
def test_stationary_occlusion(venue, block):
    start = 18 if block == 'overlap' else 28
    data = frame(
        segment(1, 0, 20),
        segment(2, start, 56),
        *(segment(t, 0, 56) for t in range(10, 16)),
        *([segment(3, start, 56)] if block == 'tie' else []),
    )
    right = pl.col('track_id') == 2
    params = {}
    if block == 'velocity':
        data = data.with_columns(foot_x=pl.when(right).then(380.0).otherwise('foot_x'))
    if block == 'clock':
        data = data.with_columns(ts=pl.when(right).then(pl.col('ts') + 1.0).otherwise('ts'))
    if block == 'team':
        data = data.with_columns(team=pl.when(right).then(pl.lit('B')).otherwise('team'))
    if block == 'role':
        data = data.with_columns(role=pl.when(right).then(pl.lit('goalkeeper')).otherwise('role'))
    if block == 'bench':
        venue = replace(venue, bench=(9.0, 11.0, 10.0))
    if block == 'alias':
        params['labels'] = [dict(reason='accepted', identity_link=[1, 10])]
    if block == 'missing':
        params['witnesses'] = {}
    if block == 'occluded':
        data = data.with_columns(visibility=pl.when(right).then(pl.lit('occluded')).otherwise('visibility'))
    ids = data['track_id'].to_numpy()
    person = ids if block == 'appearance' else np.where(ids < 10, 1, ids)
    out, log = run(data, venue, person, **params)
    if block:
        assert out.sort('_sample').equals(data)
        assert not any(e['reason'] == 'accepted' for e in log)
        return
    (edge,) = log
    assert edge['reason'] == 'accepted' and edge['evidence'] == 'stationary_contact'
    assert edge['cost'] == pytest.approx(sum(edge['components'].values()))
    assert 2 not in out['track_id']
    assert out.drop('track_id').equals(data.drop('track_id'))
    again, second = run(data, venue, person, reverse=True)
    assert again.equals(out) and second == log


@pytest.mark.parametrize(
    'block',
    [None, 'ambiguous', 'lookalike', 'weak', 'no_registration', 'incomplete', 'different', 'crowd', 'unreliable'],
)
def test_edit_uses_multiple_views_but_never_joins_motion(venue, block):
    size = 14 if block == 'crowd' else 5
    rows = frame(*(segment(k, 0, 30) for k in range(1, 1 + size)), *(segment(k, 31, 61) for k in range(21, 21 + size)))
    ids = rows['track_id'].to_numpy()
    person = ids.copy()
    if block != 'different':
        person[ids == 21] = 1
    if block in ('ambiguous', 'lookalike'):
        person[ids == 22] = 1
    if block == 'lookalike':
        # The second teammate would have been eliminated by image distance
        # before assignment. At a cut it is unsafe to rely on that distance.
        rows = rows.with_columns(
            *[
                pl.when(pl.col('track_id') == 22).then(pl.col(c) + 150).otherwise(pl.col(c)).alias(c)
                for c in ('x1', 'x2', 'foot_x')
            ]
        )
    if block == 'weak':
        rows = rows.with_columns(
            visibility=pl.when((pl.col('track_id') == 21) & (pl.col('frame_id') < 55))
            .then(pl.lit('occluded'))
            .otherwise('visibility')
        )
    matrix = np.tile(np.eye(3), (3, 1, 1))
    matrix[-1, 0, 2] = 0 if block == 'lookalike' else 120
    reg = pl.DataFrame(
        dict(
            frame_id=[29, 30, 31],
            ts=[1.16, 1.20, 1.24],
            status=['ok', 'unknown' if block == 'incomplete' else 'ok', 'ok'],
            **dict(zip(MATRIX, matrix.reshape(3, 9).T, strict=True)),
        )
    )
    if block == 'no_registration':
        reg = None
    scans = {'scan': ids if block != 'unreliable' else person}
    out, log = run(rows, venue, person, registration=reg, witnesses=scans)
    assert out.equals(rows)
    assert local_identities(log) == ({} if block else {21: 1})
    if block == 'lookalike':
        veto = next(e for e in log if e['reason'] == 'edit_lookalike')
        assert veto['rival_profiles'] == [[1, 22, 1.0]]
    if not block:
        accepted = [e for e in log if e['reason'] == 'accepted']
        (edge,) = accepted
        assert edge['evidence'] == 'edit_gallery' and edge['motion_break']
        assert edge['gallery']['counts'] == [30, 30]
        assert edge['population'] == [5, 5, 0]


@pytest.mark.parametrize('block', [None, 'missing_origin', 'other_team', 'bench', 'reserved', 'missing_exit'])
def test_reciprocal_exchange_is_atomic(venue, block):
    data = frame(segment(1, 0, 31), segment(2, 32, 55), segment(3, 0, 24), segment(4, 24, 80))
    ids, frames = data['track_id'].to_numpy(), data['frame_id'].to_numpy()
    prefix = (ids == 4) & (frames < 32)
    person = np.where((ids == 1) | ((ids == 4) & ~prefix), 1, 2)
    raw = np.where(ids == 2, 1, np.where(ids == 4, 3, ids))
    if block == 'missing_origin':
        raw[ids == 3] = 5
    if block == 'missing_exit':
        person[ids == 2] = 3
    if block == 'bench':
        venue = replace(venue, bench=(0.0, 1.0, 0.0))
    data = data.with_columns(
        raw_track_id=pl.Series(raw),
        role=pl.Series(np.where(ids == 2, 'unknown', 'player')),
        team=pl.Series([('B' if block == 'other_team' else None) if a == 2 else 'A' for a in ids]),
        visibility=pl.Series(np.where(prefix, 'occluded', 'clean')),
        split_reason=pl.Series(
            ['jump' if (a, f) in ((2, 32), (4, 24)) else None for a, f in zip(ids, frames, strict=True)]
        ),
        in_pitch=pl.Series(~((ids == 2) & (frames == 32))),
    )
    labels = [dict(reason='accepted', identity_link=[3, 9])] if block == 'reserved' else []
    # Two trackers followed the raw paths, the others followed the players.
    scans = {'raw1': raw, 'raw2': raw, 'other1': person, 'other2': person}
    out, log = run(data, venue, person, labels=labels, witnesses=scans)
    if block:
        assert out.equals(data) and not local_identities(log)
        return
    assert local_identities(log) == {4: 1, 5: 3, 2: 3}
    assert out.filter(pl.col('track_id') == 5)['frame_id'].to_list() == list(range(24, 32))
    assert out['team'].equals(data['team']) and out['role'].equals(data['role'])
    assert all(e['evidence'] == 'reciprocal_exit' and e['motion_break'] for e in log)
    again, second = run(data, venue, person, reverse=True, witnesses=scans)
    assert again.equals(out) and second == log


def test_external_labels_bypass_scene_repair(venue, monkeypatch):
    from aifootball.perception import scene_repair
    from aifootball.perception.association import associate_people
    from aifootball.perception.kit_samples import SHAPE
    from test_association import observations

    data = observations(segment(1, 0, 20))
    with pytest.raises(ValueError, match='V41'):
        associate_people(data, venue, identity_version='v41')
    monkeypatch.setattr(scene_repair, 'repair_scenes', lambda *args: pytest.fail('external labels'))
    output = associate_people(
        data, venue, identity_version='v41', embeddings=np.ones((len(data), 2)), kit=np.zeros((len(data), *SHAPE))
    )
    assert not output.scene_repairs and output.rows.height == data.height
