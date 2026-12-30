"""Reproducible boundary cases, without video, production IDs or manual groups."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception import boundary_repair as repair
from aifootball.perception.association import Features, associate_people
from aifootball.perception.camera_motion import MATRIX
from aifootball.perception.kit_samples import SHAPE
from test_association import observations
from test_stitch import _track


def segment(tid, first, stop):
    rows = _track(tid, 0, (stop - first) / 10)
    for k, row in enumerate(rows, first):
        row.update(frame_id=k, ts=k * 0.04, foot_x=100.0)
    return rows


def frame(*parts):
    return (
        observations(*parts)
        .sort('ts', 'track_id')
        .with_columns(
            visibility=pl.lit('clean'),
            fragment_id=pl.col('track_id'),
            raw_track_id=pl.col('track_id'),
            split_reason=pl.lit(None, dtype=pl.String),
        )
        .with_row_index('_sample')
    )


def describe(rows, person):
    features = Features(np.eye(int(person.max() + 1))[person], np.arange(len(rows)))
    witnesses = {str(k): person for k in range(4)}
    kit = np.zeros((len(rows), *SHAPE), np.float32)
    kit[:, 0, :, 0] = person[:, None] * 65
    xy = rows.select('foot_x', 'foot_y').to_numpy() / 10
    return xy, features, witnesses, kit


def edit(venue, *, reverse=False, shift=160, ambiguous=False):
    data = frame(
        segment(1, 0, 40), *(segment(k, 0, 20) for k in range(2, 6)), *(segment(k, 20, 40) for k in range(6, 10))
    )
    ids, frames = data['track_id'].to_numpy(), data['frame_id'].to_numpy()
    actual = np.where((frames >= 20) & (ids == 1), 2, ids)
    actual = np.where((ids == 6) | ((ids == 7) & ambiguous), 1, actual)
    args = describe(data, actual)
    matrices = np.tile(np.eye(3), (40, 1, 1))
    matrices[20:, 0, 2] = shift
    reg = pl.DataFrame(
        dict(
            frame_id=np.arange(40),
            ts=np.arange(40) * 0.04,
            status=['ok'] * 40,
            **dict(zip(MATRIX, matrices.reshape(40, 9).T, strict=True)),
        )
    )
    out, log = repair.repair_boundaries(
        data.reverse() if reverse else data, replace(venue, frame_width=400, frame_height=200), *args, [], reg.reverse()
    )
    json.dumps(log, allow_nan=False)
    return data, out, log


def test_cut_keeps_visual_id_but_no_interpolation_between_shots(venue):
    before, rows, journal = edit(venue)
    _, again, second = edit(venue, reverse=True)
    assert rows.equals(again) and journal == second
    (e,) = journal
    assert e['motion_break'] and e['identity_link'] == [1, 6] and not e['edges']
    assert rows.height == before.height
    assert rows.filter(pl.col('track_id') == 1)['frame_id'].max() == 19
    assert rows.filter(pl.col('track_id') == 6)['frame_id'].min() == 20
    sources = json.loads(json.dumps(dict(visual_ids=repair.local_identities(journal))))
    seen = repair.with_visual_ids(rows, sources)
    assert seen.filter(pl.col('visual_id') == 1)['frame_id'].to_list() == list(range(40))
    assert seen.drop('visual_id').equals(rows)
    assert not seen.select('frame_id', 'visual_id').is_duplicated().any()


@pytest.mark.parametrize('options', [dict(shift=0), dict(ambiguous=True)])
def test_edit_requires_discontinuity_and_unique_reciprocal_match(venue, options):
    before, out, journal = edit(venue, **options)
    assert out.equals(before) and not journal


@pytest.mark.parametrize('mapping', [{1: 2}, {1: 999}, {1: 2, 2: 1}])
def test_identity_map_rejects_simultaneous_or_invalid_groups(mapping):
    data = frame(segment(1, 0, 10), segment(2, 0, 10))
    with pytest.raises(ValueError):
        repair.with_visual_ids(data, {'visual_ids': mapping})


def test_foot_height_stops_at_first_full_body_and_rejects_missing_anchors(venue):
    data = frame(segment(1, 0, 12), segment(2, 13, 28))
    cropped = pl.col('frame_id').is_in([13, 14, 16, 17])
    data = data.with_columns(
        y2=pl.when(cropped).then(83.0).otherwise(pl.col('y2')),
        visibility=pl.when(pl.col('frame_id').is_between(13, 17)).then(pl.lit('occluded')).otherwise(pl.lit('clean')),
    )
    view = repair._View(data, *describe(data, data['track_id'].to_numpy()), venue, None)
    a, b = view.seq.values()
    points = view.clipped_feet(a, b)
    assert set(points) == set(b[:2])
    assert np.allclose(list(points.values()), [[100, 100], [100, 100]])
    assert not view.clipped_feet(a[:3], b)
    assert not view.clipped_feet(a, b[:5])


def test_duplicate_run_must_cover_both_players_in_order(venue):
    data = frame(*(segment(k, 0, 5) for k in (1, 2, 3)))
    view = repair._View(data, *describe(data, data['track_id'].to_numpy()), venue, None)
    y, x, z = view.seq.values()
    view.box = view.box.copy()
    view.box[z] += np.array([60, 0, 60, 0])
    view.box[y[2:]] = view.box[z[2:]]
    assert view.redundant(y, x, z) == list(zip(y, np.r_[x[:2], z[2:]], strict=True))
    view.box[y[3]] = view.box[x[3]]
    assert not view.redundant(y, x, z)
    assert not view.redundant(y, x, z[1:])


def test_invalid_corrected_step_rolls_back_coordinates_and_ids(venue):
    data = frame(segment(1, 0, 12), segment(2, 12, 25))
    view = repair._View(data, *describe(data, data['track_id'].to_numpy()), venue, None)
    a, b = view.seq.values()
    patch = repair._Change('truncated_exit', {1: (a, b)}, {}, feet={b[1]: np.array([170, 100])})
    original = view.xy.copy()
    out, log = repair._apply(view, data, [patch], [])
    assert log[0]['reason'] == 'corrected_step'
    assert out.equals(data) and np.array_equal(view.xy, original)


def test_manual_team_bypasses_v38(venue, monkeypatch):
    data = observations(_track(1, 0))
    with pytest.raises(ValueError, match='V38'):
        associate_people(data, venue, identity_version='v38')
    monkeypatch.setattr(repair, 'repair_boundaries', lambda *args: pytest.fail('external labels'))
    result = associate_people(
        data, venue, identity_version='v38', embeddings=np.ones((len(data), 2)), kit=np.zeros((len(data), *SHAPE))
    )
    assert not result.boundary_repairs and result.rows.height == data.height


def test_long_suffix_cannot_relabel_the_other_team(venue):
    other = segment(2, 0, 12)
    for row in other:
        row['team'] = 'B'
    data = frame(segment(1, 0, 40), other, segment(3, 12, 40))
    view = repair._View(data, *describe(data, data['track_id'].to_numpy()), venue, None)
    a, b, c = view.seq.values()
    patch = repair._Change('truncated_exit', {1: (a[:12], c), 2: (b, a[12:])}, {})
    out, log = repair._apply(view, data, [patch], [])
    assert log[0]['reason'] == 'accepted'
    assert out.select('track_id', 'team').unique().sort('track_id').rows() == [(1, 'A'), (2, 'B')]
    conflict = repair._Change('truncated_exit', {1: (a,), 2: (b, c)}, {})
    out, log = repair._apply(view, data, [conflict], [])
    assert out.equals(data) and log[0]['reason'] == 'team_conflict'


@pytest.mark.parametrize('witness_count,accepted', [(4, True), (3, False)])
def test_covered_prefix_keeps_both_exits(venue, witness_count, accepted):
    data = frame(segment(1, 0, 12), segment(1, 22, 42), segment(2, 12, 17), segment(2, 22, 42))
    player, f = pl.col('track_id'), pl.col('frame_id')
    prefix = f.is_between(12, 16)
    data = data.with_columns(
        team=pl.when(player == 1).then(pl.lit('A')).otherwise(pl.lit('B')),
        raw_track_id=pl.when((player == 1) & (f >= 22)).then(3).otherwise(1),
        fragment_id=pl.when((player == 1) & (f >= 22)).then(3).otherwise(player),
        visibility=pl.when(prefix).then(pl.lit('occluded')).otherwise(pl.lit('clean')),
        split_reason=pl.when(f == 12).then(pl.lit('appearance')).when((player == 1) & (f == 22)).then(pl.lit('jump')),
    )
    person = data.select(pl.when(prefix).then(1).otherwise(player)).to_series().to_numpy()
    xy, features, witnesses, kit = describe(data, person)
    votes = dict(list(witnesses.items())[:witness_count])
    out, log = repair.repair_boundaries(data, venue, xy, features, votes, kit, [])
    if not accepted:
        assert out.equals(data) and not log
        return
    assert [(e['kind'], e['reason']) for e in log] == [('covered_prefix', 'accepted')]
    assert np.array_equal(out['track_id'].to_numpy(), person)
    assert out.filter(prefix)['team'].to_list() == ['A'] * 5
    assert out.filter(f >= 22).select('track_id', 'team').equals(data.filter(f >= 22).select('track_id', 'team'))
