"""Synthetic V54 sideline exchanges and double occlusions without archived data."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.keeper_crossings import _publish, _validate
from aifootball.perception.keeper_repair import _Court
from aifootball.perception.occluded_exchange import occluded_exchanges
from aifootball.state.project import exclude_duplicates
from aifootball.state.project import project_identity_tracks as project_tracks
from test_identity_v38 import frame
from test_identity_v43 import reg
from test_identity_v44 import appearance, assert_intact, part


def _court(venue, rows, person, failure):
    f, kit = appearance(rows, person)
    if failure == 'no_reid':
        f, _ = appearance(rows, np.zeros(len(rows), int))
    if failure == 'no_colour':
        kit[:] = 0
    if failure == 'bench':
        venue = replace(venue, bench=(4, 6, 20))
    return _Court(
        rows,
        replace(venue, frame_width=400, frame_height=200),
        f,
        kit,
        reg(weak=[31] if failure == 'camera' else []),
        [],
    )


def _sideline(venue, failure=None):
    rows = frame(part(2, 0, 76, 50, 'B'), part(3, 0, 76, 51, 'B'), part(4, 0, 76, 150), part(5, 0, 76, 250, 'B'))
    t, k = rows['frame_id'].to_numpy(), rows['track_id'].to_numpy()
    person = np.where(t < 35, k, np.where(k < 4, 5 - k, k)) % 2
    outside = (k == 3) & (t >= 30) & (t < 35)
    y = np.where(outside, 203.0, 199.0)
    if failure == 'outside':
        y[(t == 32) & outside] = 209.0
    if failure == 'speed':
        rows = rows.with_columns(
            foot_x=pl.when((pl.col('track_id') == 3) & (pl.col('frame_id') == 32)).then(110.0).otherwise('foot_x')
        )
    if failure == 'no_flip':
        person_boxes = k % 2
    else:
        person_boxes = person
    rows = rows.with_columns(foot_y=pl.Series(y), in_pitch=pl.Series(~outside), y2=pl.Series(100.0 + 5 * person_boxes))
    return _court(venue, rows, person, failure)


def _double(venue, failure=None):
    first = part(2, 0, 27, 51)
    bridge = part(3, 0, 42, 50, 'B')
    anonymous = part(4, 33, 47, 50, None)
    for x in anonymous:
        x.update(role='unknown', y1=66.0 if x['frame_id'] <= 42 else 70.0, y2=90.0)
    if failure == 'distinct':
        anonymous[-1]['x1'] -= 18
    start = part(5, 42, 43, 50, 'B')
    start[0].update(foot_y=120.0, y2=120.0)
    witness = part(9, 0, 80, 51)
    for r in witness:
        r.update(y1=90.0, y2=120.0, foot_y=120.0)
    rows = frame(
        first,
        bridge,
        anonymous,
        start,
        part(5, 46, 80, 50, 'B'),
        part(6, 48, 80, 50, 'B'),
        part(7, 0, 80, 150),
        part(8, 0, 80, 250, 'B'),
        [] if failure == 'no_witness' else witness,
    )
    t, k = rows['frame_id'].to_numpy(), rows['track_id'].to_numpy()
    mask = (k == 4) | ((k == 5) & (t <= 46)) | ((k == 3) & (t >= 27))
    if failure == 'clean':
        mask[(k == 5) & (t == 42)] = False
    rows = rows.with_columns(visibility=pl.Series(np.where(mask, 'occluded', 'clean')))
    person = (((k == 3) & (t < 27)) | ((k == 4) & (t <= 42)) | (k == 6) | (k == 8)).astype(int)
    if failure == 'no_flip':
        person[k == 4] = 1
    if failure == 'wrong_exit':
        person[k == 6] = 0
    return _court(venue, rows, person, failure)


def test_return_to_court_checks_actual_projection_and_keeps_all_off_court_rows(venue):
    v = _sideline(venue)
    ((plan, reason),) = occluded_exchanges(v)
    assert reason is None
    assert _validate(v, plan) == 'outside_or_gap'
    ((plan, reason),) = occluded_exchanges(v)
    assert _validate(v, plan, allow_sideline=True) is None
    out = _publish(v, [plan])
    assert_intact(v.rows, out)
    assert [edge['sideline']['frames'] for edge in plan.event['edges'] if 'sideline' in edge] == [[29, 35]]
    k, t = v.ids, v.frame
    assert np.array_equal(out['track_id'], np.where((t >= 35) & (k < 4), 5 - k, k))
    assert set(out.filter(pl.col('track_id') == 3)['team']) == {'B'}
    json.dumps(plan.event, allow_nan=False)


def test_two_reciprocal_occlusions_keep_only_one_copy_of_nested_box(venue):
    v = _double(venue)
    ((plan, reason),) = occluded_exchanges(v)
    assert reason is None and _validate(v, plan) is None
    out = _publish(v, [plan])
    assert (plan.event['cut'], plan.event['second_cut']) == (27, 43)
    assert plan.event['leg_witness'] == 9
    assert [x['frame'] for x in plan.event['feet']] == [42, 43, 44, 45]
    ignored = plan.event['ignored']
    assert len(ignored) == 1 and ignored[0][1] == 46
    assert len(out) == len(v.rows)
    live = exclude_duplicates(out, ignored)
    assert live.filter(pl.col('track_id') == 2)['frame_id'].to_list() == list(range(80))
    assert live.filter(pl.col('track_id') == 3)['frame_id'].to_list() == [*range(27), *range(33, 43), *range(48, 80)]
    assert live.join(project_tracks(live, v.v), on=['track_id', 'frame_id', 'ts'], how='anti').is_empty()
    json.dumps(plan.event, allow_nan=False)


@pytest.mark.parametrize('bad', ['outside', 'camera', 'bench', 'speed', 'no_reid', 'no_colour', 'no_flip'])
def test_untrusted_touchline_never_changes_either_side(venue, bad):
    v = _sideline(venue, bad)
    assert not any(
        reason is None and _validate(v, p, allow_sideline=True) is None for p, reason in occluded_exchanges(v)
    )


@pytest.mark.parametrize('bad', ['distinct', 'no_flip', 'no_reid', 'no_colour', 'wrong_exit', 'clean', 'no_witness'])
def test_double_contact_requires_nested_duplicate_and_independent_anchors(venue, bad):
    v = _double(venue, bad)
    assert not any(reason is None and _validate(v, p) is None for p, reason in occluded_exchanges(v))
