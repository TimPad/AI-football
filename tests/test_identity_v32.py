"""Regression cases for short fragments and exchanges at contacts."""

import numpy as np
import polars as pl
import pytest

from aifootball.perception.association import associate_people
from test_association import observations
from test_stitch import _track


def unlabeled(*parts):
    return observations(*parts).with_columns(team=pl.lit(None, dtype=pl.String), role=pl.lit('unknown'))


def test_short_uniform_fragment_is_recognized_from_fixed_teams(venue):
    a = _track(1, 0)
    b = _track(2, 0, a=168, foot_x=220)
    short = _track(3, 2.2, 0.6, a=104, foot_x=111)
    raw = unlabeled(a, b, short)
    old = associate_people(raw, venue, identity_version='v31')
    assert old.rows.filter(pl.col('raw_track_id') == 3)['role'].unique().to_list() == ['unknown']
    new = associate_people(raw, venue, identity_version='v32')
    tail = new.rows.filter(pl.col('raw_track_id') == 3)
    assert tail['track_id'].unique().to_list() == [1]
    assert tail['role'].unique().to_list() == ['player']
    assert any(e.get('inferred') for e in new.decisions if e['reason'] == 'accepted')


@pytest.mark.parametrize('color,confidence', [(134, 0.9), (101, 0.2)])
def test_no_guess_from_tie_or_dirty_crop(venue, color, confidence):
    short = _track(3, 2.2, 0.6, a=color, foot_x=111)
    for row in short:
        row['conf'] = confidence
    raw = unlabeled(_track(1, 0), _track(2, 0, a=168, foot_x=220), short)
    result = associate_people(raw, venue, identity_version='v35')
    tail = result.rows.filter(pl.col('raw_track_id') == 3)
    assert tail['track_id'].unique().to_list() == [3]
    assert tail['role'].unique().to_list() == ['unknown']


def exchange(same_kit=False, swap=True):
    tracks = []
    features = []
    for side in [0, 1]:
        rows = _track(1 + side, 0, 3.2)
        for k, r in enumerate(rows):
            pos = 140 + (1 if side else -1) * abs(k - 16) * 2
            person = side ^ int(swap and k >= 16)
            r.update(frame_id=k, x1=pos - 10, x2=pos + 10, foot_x=pos, torso_a=100 if same_kit else 100 + 27 * person)
            features.append(np.eye(2)[person])
        tracks += rows
    return observations(tracks), np.array(features)


def test_adjacent_exchange_splits_and_recovers_both_trajectories(venue):
    raw, _ = exchange()
    result = associate_people(raw, venue, identity_version='v35')
    assert result.rows.height == len(raw)
    assert result.rows['split_reason'].drop_nulls().to_list() == ['contact_exchange'] * 2
    tail = result.rows.filter(pl.col('frame_id') == 31).sort('raw_track_id')
    assert tail['track_id'].to_list() == [2, 1]
    assert result.rows.select('track_id', 'frame_id').is_duplicated().sum() == 0
    assert result.contacts


def test_no_exchange_when_players_keep_their_appearance(venue):
    raw, vec = exchange(swap=False)
    result = associate_people(raw, venue, identity_version='v35', embeddings=vec)
    assert result.rows['split_reason'].drop_nulls().is_empty()
    assert result.contacts == []


def test_contact_reidentifies_teammates_and_is_order_independent(venue):
    raw, vec = exchange(same_kit=True)
    result = associate_people(raw, venue, identity_version='v35', embeddings=vec)
    other = associate_people(raw.reverse(), venue, identity_version='v35', embeddings=vec[::-1])
    assert result.rows.equals(other.rows) and result.contacts == other.contacts
    assert result.rows.filter(pl.col('frame_id') == 31).sort('raw_track_id')['track_id'].to_list() == [2, 1]
    assert result.contacts[0]['evidence'] == 'reid'


def test_unknown_without_two_teams_remains_unknown(venue):
    raw = unlabeled(_track(4, 0, 0.8))
    assert associate_people(raw, venue, identity_version='v35').rows['role'].to_list() == ['unknown'] * 8


def test_new_box_witnesses_a_change_inside_a_long_id(venue):
    a = _track(1, 0, 3.8)
    b = _track(2, 1.9, 1.9, foot_x=109)
    for k, row in enumerate(a):
        if k >= 19:
            row.update(torso_a=129.0, foot_x=110.0 + (k - 19) * 4, x1=100.0 + (k - 19) * 4, x2=120.0 + (k - 19) * 4)
    result = associate_people(observations(a, b), venue, identity_version='v35')
    assert 'contact_exit' in result.rows['split_reason'].drop_nulls().to_list()
    assert result.rows.filter(pl.col('raw_track_id') == 2)['track_id'].unique().to_list() == [1]


def test_short_unusual_kit_needs_unique_support_from_a_full_track(venue):
    a = _track(1, 0, a=78)
    b = _track(2, 0, a=168, foot_x=240)
    short = _track(3, 2.1, 0.6, a=80, foot_x=111)
    other = [_track(k, 0, a=110, foot_x=300 + k * 5) for k in (4, 10, 16)]
    res = associate_people(unlabeled(a, b, short, *other), venue, identity_version='v35')
    assert res.rows.filter(pl.col('raw_track_id') == 3)['track_id'].unique().to_list() == [1]
    assert res.inferred[3]['method'] == 'endpoint'


def test_endpoint_inference_does_not_spread_to_an_unknown_neighbor(venue):
    a = _track(1, 0, a=78)
    b = _track(2, 0, a=168, foot_x=240)
    first = _track(3, 2.1, 0.6, a=80, foot_x=111)
    second = _track(5, 3.1, 0.6, a=80, foot_x=116)
    other = [_track(k, 0, a=110, foot_x=300 + k * 5) for k in (4, 10, 16)]
    res = associate_people(unlabeled(a, b, first, second, *other), venue, identity_version='v35')
    assert res.inferred[3]['anchor'] == 1
    assert 5 not in res.inferred
    assert res.rows.filter(pl.col('raw_track_id') == 5)['role'].unique().to_list() == ['unknown']


def test_v31_does_not_use_contact_repairs(venue):
    raw, _ = exchange()
    res = associate_people(raw, venue, identity_version='v31')
    assert not res.contacts and not res.inferred
    assert res.rows['track_id'].equals(res.rows['raw_track_id'])


def test_two_indistinguishable_exits_require_review(venue):
    a = _track(1, 0, 3.8)
    for k, row in enumerate(a):
        if k >= 19:
            x = 110.0 + (k - 19) * 4
            row.update(torso_a=129.0, foot_x=x, x1=x - 10, x2=x + 10)
    b = _track(2, 1.9, 1.9, foot_x=109)
    c = _track(3, 1.9, 1.9, foot_x=100)
    for k, row in enumerate(c):
        x = 100.0 - 2 * k
        row.update(foot_x=x, x1=x - 10, x2=x + 10)
    for alt in (b, c):
        assert associate_people(observations(a, alt), venue, identity_version='v35').contacts
    assert associate_people(observations(a, b, c), venue, identity_version='v35').contacts == []
