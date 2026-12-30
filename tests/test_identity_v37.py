"""Synthetic V37 contacts. No match IDs, review labels or archived inputs."""

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball.perception import contact_routing as routing
from aifootball.perception.association import Features, associate_people
from aifootball.perception.kit_samples import SHAPE
from test_association import observations
from test_stitch import _track


def crossing(venue, *, reverse=False, witness_count=3, previous=(), fail=None):
    rows = []
    for track_id, count in [(1, 35), (2, 20)]:
        for i, row in enumerate(_track(track_id, 0, count / 10, foot_x=100 + track_id)):
            row.update(ts=i * 0.04, frame_id=i)
            rows.append(row)
    data = observations(rows)
    if reverse:
        data = data.reverse()
    ids = data['track_id'].to_numpy()
    frames = data['frame_id'].to_numpy()
    dirty = (frames >= 16) & (frames < 20)
    swapped = np.where(dirty, 3 - ids, ids)
    data = data.with_columns(
        raw_track_id=pl.col('track_id'),
        fragment_id=pl.col('track_id'),
        split_reason=pl.lit(None, dtype=pl.String),
        visibility=pl.Series(np.where(dirty, 'overlap', 'clean')),
    ).with_row_index('_sample')
    xy = data.select('foot_x', 'foot_y').to_numpy() / 10
    if fail == 'return':
        xy[(frames == 20) & (ids == 1), 0] += 8
    elif fail == 'second':
        xy[(frames == 16) & (ids == 1), 0] = np.nan
    elif fail == 'bench':
        xy[:, 1] = 0
    witnesses = {str(k): swapped for k in range(witness_count)}
    kit = np.zeros((len(data), *SHAPE), np.float32)
    kit[dirty] = 250
    features = Features(np.eye(2)[swapped - 1], np.arange(len(data)))
    result, log = routing.repair_contacts(data, venue, xy, features, witnesses, kit, previous)
    assert result.height == data.height and result.select('frame_id', 'track_id').is_duplicated().sum() == 0
    assert result.select('fragment_id', 'track_id').unique().height == result['fragment_id'].n_unique()
    assert result.sort('_sample')['raw_track_id'].equals(data['raw_track_id'])
    json.dumps(log, allow_nan=False)
    return data, result.sort('_sample'), swapped, log


def test_bounded_terminal_return_preserves_both_players(venue):
    _, out, expected, log = crossing(venue)
    assert np.array_equal(out['track_id'], expected)
    (event,) = [e for e in log if e['reason'] == 'accepted']
    assert event['proof'] == 'reciprocal_return'
    assert [e['frames'] for e in event['edges']] == [[15, 16], [19, 20], [15, 16]]
    assert all(e['kit'] is None and e['cosine'] is None for e in event['edges'])
    _, again, _, journal = crossing(venue, reverse=True)
    assert out.drop('_sample').equals(again.reverse().drop('_sample')) and log == journal


@pytest.mark.parametrize('fail', ['return', 'second', 'bench', 'witness', 'prior', 'audit'])
def test_whole_change_rolls_back(venue, fail, monkeypatch):
    prior = [dict(reason='accepted', result_ids=[1, 4], start=0.5, stop=0.65)] if fail == 'prior' else []
    if fail == 'audit':
        monkeypatch.setattr(routing, 'audit_steps', lambda *_: SimpleNamespace(invalid=False, jumps=[1]))
    data, out, _, log = crossing(venue, witness_count=2 if fail == 'witness' else 3, previous=prior, fail=fail)
    assert data.equals(out)
    assert all(e['reason'] != 'accepted' for e in log)
    if fail in ('prior', 'audit'):
        assert log[0]['reason'] == ('prior_repair' if fail == 'prior' else 'path_rejected')


def test_shared_layout_routes_each_piece_exactly_once():
    for layout in routing._LAYOUT.values():
        members = [i for _, route in layout for i in route]
        assert sorted(members) == list(range(len(members)))
        assert all(owner in members for owner, _ in layout)


def test_relay_absorbs_a_new_id_but_never_drops_rows(venue):
    # ID 1 follows player B after a gap. Player A reappears as ID 3.
    a, b, c = _track(1, 0, 1.0), _track(2, 0, 1.2), _track(3, 1.3, 1.0)
    tail = _track(1, 1.2, 1.2)
    for row in a + b + c + tail:
        row['frame_id'] = round(row['ts'] * 10)
        row['foot_x'] = 100.0
    rows = observations(a, b, c, tail).sort('ts', 'track_id')
    ids = rows['track_id'].to_numpy()
    ts = rows['ts'].to_numpy()
    identity = np.where((ids == 2) | ((ids == 1) & (ts >= 1.2)), 2, 1)
    dirty = (ids == 1) & (ts < 1.0)
    rows = rows.with_columns(
        visibility=pl.Series(np.where(dirty, 'overlap', 'clean')),
        raw_track_id=pl.Series(np.where(ids == 3, 2, ids)),
        fragment_id=pl.col('track_id'),
        split_reason=pl.lit(None, dtype=pl.String),
    ).with_row_index('_sample')
    features = Features(np.eye(2)[identity - 1], np.arange(len(rows)))
    witnesses = {str(i): identity for i in range(3)}
    kit = np.zeros((len(rows), *SHAPE), np.float32)
    xy = rows.select('foot_x', 'foot_y').to_numpy() / 10
    result, log = routing.repair_contacts(rows, venue, xy, features, witnesses, kit, [])
    assert np.array_equal(result.sort('_sample')['track_id'], identity)
    (event,) = [e for e in log if e['reason'] == 'accepted']
    assert event['kind'] == 'relay' and event['retired'] == [3] and event['result_ids'] == [1, 2]
    assert result.select('fragment_id', 'track_id').unique().height == result['fragment_id'].n_unique()
    assert result.select('frame_id', 'track_id').is_duplicated().sum() == 0


def test_external_labels_bypass_routing(venue, monkeypatch):
    data = observations(_track(1, 0))
    with pytest.raises(ValueError, match='V37'):
        associate_people(data, venue, identity_version='v37')
    monkeypatch.setattr(routing, 'repair_contacts', lambda *args: pytest.fail('external labels'))
    result = associate_people(
        data,
        venue,
        identity_version='v37',
        embeddings=np.ones((len(data), 2)),
        kit=np.zeros((len(data), *SHAPE)),
    )
    assert not result.contact_repairs and result.rows.height == data.height


@pytest.mark.parametrize('bad_edge', [False, True])
def test_three_player_rotation_needs_every_exit(venue, bad_edge):
    # The first tracker misses several frames, then all three IDs rotate.
    items = []
    for track_id in (1, 2, 3):
        for k, r in enumerate(_track(track_id, 0, 3.2)):
            if track_id == 1 and 14 <= k <= 16:
                continue
            r.update(frame_id=k, ts=k * 0.04, foot_x=100.0)
            items.append(r)
    data = (
        observations(items)
        .sort('ts', 'track_id')
        .with_columns(
            raw_track_id=pl.col('track_id'),
            fragment_id=pl.col('track_id'),
            split_reason=pl.lit(None, dtype=pl.String),
            visibility=pl.lit('clean'),
        )
        .with_row_index('_sample')
    )
    ids = data['track_id'].to_numpy()
    frames = data['frame_id'].to_numpy()
    expected = np.where(frames >= 14, (ids + 1) % 3 + 1, ids)
    features = Features(np.eye(3)[expected - 1], np.arange(len(data)))
    witnesses = {str(k): expected for k in range(3)}
    kit = np.zeros((len(data), *SHAPE), np.float32)
    kit[:, 0, :, 0] = expected[:, None] * 50
    xy = data.select('foot_x', 'foot_y').to_numpy() / 10
    if bad_edge:
        xy[(frames == 17) & (ids == 1), 0] = np.nan
    out, log = routing.repair_contacts(data, venue, xy, features, witnesses, kit, [])
    if bad_edge:
        assert data.equals(out) and not any(e['reason'] == 'accepted' for e in log)
    else:
        (event,) = [e for e in log if e['reason'] == 'accepted']
        assert event['proof'] == 'two_kits_third_exit' and len(event['edges']) == 3
        assert np.array_equal(out['track_id'], expected)
        assert not out.select('track_id', 'frame_id').is_duplicated().any()


def test_reject_paths_with_the_same_length_but_an_observation_duplicated():
    view = SimpleNamespace(seq={1: np.array([0, 2]), 2: np.array([1, 3])})
    replacement = {1: np.array([0, 3]), 2: np.array([1, 3])}
    assert routing._problem(view, None, {1, 2}, replacement) == 'coverage'
