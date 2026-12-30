"""Synthetic full-path checks for chained contacts and a clipped false bridge."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.keeper_crossings import _publish, _validate
from aifootball.perception.keeper_repair import _Court
from aifootball.perception.multi_contact import multi_contacts
from test_identity_v38 import frame
from test_identity_v43 import reg
from test_identity_v44 import appearance, assert_intact, part


def _scene(venue, failure=None):
    rows = frame(
        part(2, 0, 19, 70),
        part(2, 27, 45, 70),
        part(3, 0, 23, 70, 'B'),
        part(3, 26, 76, 70, 'B'),
        part(4, 0, 27, 70, 'B'),
        part(5, 23, 76, 70, 'B'),
        part(7, 49, 76, 70),
    )
    t = rows['frame_id'].to_numpy()
    k = rows['track_id'].to_numpy()
    raw = np.select([(k == 2) & (t >= 27), (k == 3) & (t >= 26), k == 5], [4, 6, 3], k)
    actual = np.select(
        [
            (k == 2) & (t >= 16) & (t < 19),
            (k == 2) & (t >= 27) & (t < 39),
            (k == 3) & (t >= 16) & (t < 23),
            (k == 5) & (t < 39),
            (k == 5) & (t >= 39),
            k == 7,
        ],
        [3, 4, 2, 2, 4, 2],
        k,
    )
    tops = np.where(actual == 2, 55, 62)
    covered = ((t >= 13) & (t < 23) & np.isin(k, [2, 3])) | ((t >= 36) & (t < 45) & np.isin(k, [2, 5]))
    if failure == 'missed_first':
        tops[(t < 19) & (k == 2)] = 55
    if failure == 'missed_second':
        tops[(t >= 39) & (k == 5)] = 55
    if failure == 'raw_source':
        raw[k == 4] = 9
    if failure == 'hidden_exit':
        covered[k == 7] = True
    if failure == 'reid':
        actual[k == 7] = 4
    if failure == 'same_jersey':
        actual[:] = 2
    rows = rows.with_columns(
        y1=pl.Series(tops, dtype=pl.Float32),
        y2=pl.Series(tops + 38, dtype=pl.Float32),
        raw_track_id=pl.Series(raw, dtype=pl.Int32),
        fragment_id=pl.Series(10 * k + raw, dtype=pl.Int32),
        visibility=pl.Series(np.where(covered, 'occluded', 'clean')),
    )
    if failure == 'keeper':
        rows = rows.with_columns(role=pl.when(pl.col('track_id') == 4).then(pl.lit('goalkeeper')).otherwise('role'))
    features, kit = appearance(rows, actual)
    v = _Court(rows, replace(venue, frame_width=400, frame_height=200), features, kit, reg(), [])
    if failure == 'reserved':
        v.reserved.add(4)
    return v, actual


def test_chain_commits_three_complete_paths_together(venue):
    v, actual = _scene(venue)
    ((plan, reason),) = multi_contacts(v)
    assert reason is None
    assert _validate(v, plan) is None
    assert (plan.event['cut'], plan.event['second_cut']) == (16, 39)
    assert len(plan.event['edges']) == 8
    fixed = _publish(v, [plan])
    assert_intact(v.rows, fixed)
    assert np.array_equal(fixed['track_id'], actual)
    assert np.array_equal(fixed['team'], np.where(actual == 2, 'A', 'B'))
    assert plan.event == json.loads(json.dumps(plan.event, allow_nan=False))
    v.seq = dict(reversed(list(v.seq.items())))
    ((again, error),) = multi_contacts(v)
    assert error is None and _validate(v, again) is None
    assert _publish(v, [again]).equals(fixed) and again.event == plan.event


@pytest.mark.parametrize(
    'bad', ['missed_first', 'missed_second', 'raw_source', 'hidden_exit', 'reid', 'same_jersey', 'keeper', 'reserved']
)
def test_partial_support_cannot_release_an_exchange(venue, bad):
    v, _ = _scene(venue, bad)
    assert not [plan for plan, reason in multi_contacts(v) if not reason]


def _edge(venue, failure=None):
    rows = frame(part(8, 0, 20, 50), part(8, 30, 61, 50), part(9, 43, 61, 50))
    t = rows['frame_id'].to_numpy()
    k = rows['track_id'].to_numpy()
    prefix = t < 20
    lower = k == 9
    y = np.select([prefix, lower], [100, 130], 50)
    width = np.where(prefix, 6, 24)
    if failure == 'full_frame':
        width[:] = 24
    left = np.where(prefix | lower, 0, np.minimum(t - 30, 20))
    if failure == 'other_side':
        left[lower] = 150
    if failure == 'overlap':
        y[lower] = 70
    dy = np.select([prefix, lower], [t, t - 43], 30 - t)
    if failure == 'turn':
        dy[lower] = 43 - t[lower]
    raw = np.where((k == 8) & ~prefix, 11, k)
    rows = rows.with_columns(
        x1=pl.Series(left, dtype=pl.Float32),
        x2=pl.Series(left + width, dtype=pl.Float32),
        y1=pl.Series(y, dtype=pl.Float32),
        y2=pl.Series(y + 40, dtype=pl.Float32),
        foot_y=pl.Series(100 + dy, dtype=pl.Float32),
        raw_track_id=pl.Series(raw, dtype=pl.Int32),
        fragment_id=pl.Series(raw, dtype=pl.Int32),
    )
    features, kit = appearance(rows, (prefix & (failure != 'same')).astype(int))
    if failure != 'shorts':
        kit[:, 1] = kit[:, 0]
    camera = reg(weak=(26,)) if failure == 'camera' else reg()
    return _Court(rows, replace(venue, frame_width=400, frame_height=200), features, kit, camera, [])


def test_wrong_boundary_is_removed_without_claiming_the_witness(venue):
    v = _edge(venue)
    ((plan, reason),) = multi_contacts(v)
    assert reason is None
    assert plan.event['mode'] == 'multi_split' and plan.event['witness'] == 9
    assert list(plan.routes) == [8, 12] and plan.event['tracks'] == [8]
    fixed = _publish(v, [plan])
    assert_intact(v.rows, fixed)
    assert fixed.filter(pl.col('track_id') == 9).equals(v.rows.filter(pl.col('track_id') == 9))
    assert fixed.filter(pl.col('frame_id') == 30)['track_id'].item() == 12


@pytest.mark.parametrize('bad', ['full_frame', 'other_side', 'overlap', 'turn', 'same', 'shorts', 'camera'])
def test_no_split_based_on_a_crop_alone(venue, bad):
    v = _edge(venue, bad)
    assert not [plan for plan, reason in multi_contacts(v) if not reason]
