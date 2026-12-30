"""Automatic disagreements require external support. Fixed labels are immutable."""

from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.association import Features, associate_people
from aifootball.perception.gap_recovery import repair_labels
from test_association import observations
from test_identity_v32 import unlabeled
from test_stitch import _track


def evidence():
    left = _track(1, 0, 3.0)
    right = _track(2, 3.4, 1.0, foot_x=117, a=110)
    for r in right:
        r['team'] = 'B'
    gallery = [_track(i, 5 * i, 3, foot_x=150) for i in range(3, 8)]
    other = _track(8, 40, 3, foot_x=200, a=120)
    for r in other:
        r['team'] = 'B'
    return left, right, [*gallery, other]


def run(venue, parts, reason='team', *, bad=False, reverse=False, inferred=None):
    rows = observations(*parts).with_columns(
        fragment_id=pl.col('track_id'), raw_track_id=pl.col('track_id'), visibility=pl.lit('clean')
    )
    if reverse:
        rows = rows.reverse()
    rows = rows.with_row_index('_sample')
    vec = np.tile([1.0, 0.0], (len(rows), 1))
    ids = rows['track_id'].to_numpy()
    vec[ids == 8] = [0.0, 1.0]
    if bad == 'opposing':
        vec[ids == 2] *= -1
    if bad == 'no_reid':
        vec[ids == 2] = 0
    if bad == 'dirty':
        rows = rows.with_columns(
            visibility=pl.when(pl.col('track_id') == 2).then(pl.lit('overlap')).otherwise(pl.col('visibility'))
        )
    if bad == 'stale':
        rows = rows.with_columns(
            visibility=pl.when((pl.col('track_id') == 1) & (pl.col('ts') > 0.25))
            .then(pl.lit('overlap'))
            .otherwise(pl.col('visibility'))
        )
    if bad == 'same_source':
        rows = rows.with_columns(raw_track_id=pl.col('track_id').replace({1: 2}))
    if bad == 'leak':
        rows = rows.with_columns(raw_track_id=pl.col('track_id').replace({3: 1, 4: 2}))

    features = Features(vec, np.arange(len(rows)))
    xy = rows.select('foot_x', 'foot_y').to_numpy() / 10.0
    return repair_labels(rows, venue, xy, features, [{'from': 1, 'to': 2, 'reason': reason}], inferred or {})


def test_same_team_witnesses_resolve_only_the_conflicting_path(venue):
    a, b, witnesses = evidence()
    out, log = run(venue, [a, b, *witnesses])
    assert out.filter(pl.col('fragment_id') != 8)['team'].unique().to_list() == ['A']
    assert out.filter(pl.col('fragment_id') == 8)['team'].unique().to_list() == ['B']
    assert out['track_id'].n_unique() == 7
    assert log[0]['reason'] == 'accepted'
    assert log[0]['previous'] == 'team'
    assert log[0]['team'] == 'A'
    rev, other = run(venue, [a, b, *witnesses], reverse=True)
    assert log == other
    assert out.drop('_sample').equals(rev.drop('_sample'))


@pytest.mark.parametrize(
    'bad',
    [
        'no_gallery',
        'one_team',
        'shared',
        'leak',
        'same_source',
        'opposing',
        'no_reid',
        'motion',
        'bench',
        'inferred',
        'time',
        'dirty',
        'stale',
    ],
)
def test_unproven_label_is_not_committed(venue, bad):
    a, b, w = evidence()
    if bad == 'no_gallery':
        w = []
    if bad == 'one_team':
        w = w[:-1]
    if bad == 'shared':
        for r in w[1:-1]:
            for z in r:
                z['track_id'] = 3
    if bad == 'motion':
        for z in b:
            z['foot_x'] += 100
    if bad == 'bench':
        venue = replace(venue, bench=(8, 15, 0))
        for z in a + b:
            z['foot_y'] = 5
    if bad == 'time':
        for z in b:
            z['frame_id'] -= 7
    inferred = {k: {} for k in range(3, 8)} if bad == 'inferred' else {}
    out, log = run(venue, [a, b, *w], bad=bad, inferred=inferred)
    assert out.filter(pl.col('fragment_id') == 2)['team'].unique().to_list() == ['B']
    assert not any(e['reason'] == 'accepted' for e in log)
    if bad == 'stale':
        assert log[0]['reason'] == 'stale_profile'
    if bad in ('no_reid', 'dirty', 'same_source', 'leak'):
        assert (
            log[0]['reason']
            == dict(no_reid='no_reid', dirty='no_clean_sample', same_source='chain_split', leak='few_references')[bad]
        )


def test_explicit_caller_labels_bypass_automatic_repairs(venue):
    a, b, w = evidence()
    raw = observations(a, b, *w)
    vec = np.tile([1.0, 0.0], (len(raw), 1))
    old = associate_people(raw, venue, identity_version='v33', embeddings=vec)
    new = associate_people(raw, venue, identity_version='v34', embeddings=vec)
    assert old.rows.equals(new.rows)
    assert not new.label_repairs


def test_v34_without_bank_preserves_v33(venue):
    a, b, w = evidence()
    raw = unlabeled(a, b, *w)
    assert associate_people(raw, venue, identity_version='v33').rows.equals(
        associate_people(raw, venue, identity_version='v34').rows
    )


def test_automatic_team_repair_integrated_and_reproducible(venue):
    a, b, w = evidence()
    for r in b:
        r['torso_a'] = 120.0
    raw = unlabeled(a, b, *w)
    vec = np.tile([1.0, 0.0], (len(raw), 1))
    vec[raw['track_id'].to_numpy() == 8] = [0.0, 1.0]
    prev = associate_people(raw, venue, identity_version='v33', embeddings=vec)
    new = associate_people(raw, venue, identity_version='v34', embeddings=vec)
    assert prev.decisions == new.decisions and prev.recovery == new.recovery
    assert prev.rows['track_id'].n_unique() == 8
    assert new.rows['track_id'].n_unique() == 7
    assert new.label_repairs[0]['reason'] == 'accepted'
    assert new.label_repairs[0]['votes'] == [{'A': 5}] * 2
    assert new.rows.filter(pl.col('raw_track_id') == 2)['track_id'].unique().to_list() == [1]
    rev = associate_people(raw.reverse(), venue, identity_version='v35', embeddings=vec[::-1])
    assert new.rows.equals(rev.rows)
    assert new.label_repairs == rev.label_repairs


@pytest.mark.parametrize('suspect', ['unknown', 'referee'])
def test_unclassified_or_touchline_requires_field_player_support(venue, suspect):
    a, b, w = evidence()
    for r in b:
        r['role'] = suspect
        r['team'] = None
    out, log = run(venue, [a, b, *w], 'role')
    assert log[0]['reason'] == 'accepted'
    assert out.filter(pl.col('fragment_id') == 2)['role'].unique().to_list() == ['player']
    for r in a:
        r.update(role='referee', team=None)
    _, log = run(venue, [a, b, *w], 'role')
    assert log[0]['reason'] == 'role_anchor'


def test_keeper_anchor_needs_goal_area_and_duration(venue):
    for duration, foot_x, expected in [(3, 20, 'keeper_anchor'), (21, 190, 'keeper_evidence'), (21, 20, 'accepted')]:
        a = _track(1, 0, duration, foot_x=foot_x)
        b = _track(2, duration + 0.4, 1, foot_x=foot_x)
        for r in a:
            r.update(foot_x=foot_x, role='goalkeeper')
        for r in b:
            r.update(team='B')
        out, log = run(venue, [a, b], 'role')
        assert log[0]['reason'] == expected
        right = out.filter(pl.col('fragment_id') == 2)
        assert right['team'][0] == ('A' if expected == 'accepted' else 'B')
        assert right['role'][0] == ('goalkeeper' if expected == 'accepted' else 'player')


def test_conflicting_middle_label_cannot_propagate():
    from aifootball.perception.label_repair import consistent_labels

    edges = {
        (0, 1): dict(role='player', team='A'),
        (1, 2): dict(role='goalkeeper', team='A'),
        (3, 4): dict(role='player', team='B'),
    }
    log = list(edges.values())
    consistent_labels(edges)
    assert list(edges) == [(3, 4)]
    assert [r['reason'] for r in log[:2]] == ['label_conflict'] * 2


def test_rejected_projection_restores_labels_and_ids(venue, monkeypatch):
    from types import SimpleNamespace

    from aifootball.perception import gap_recovery

    monkeypatch.setattr(gap_recovery, 'audit_steps', lambda *_: SimpleNamespace(invalid=False, jumps=[{'track_id': 1}]))
    a, b, w = evidence()
    out, log = run(venue, [a, b, *w])
    assert log[0]['reason'] == 'path_rejected'
    assert out.filter(pl.col('fragment_id') == 2).select('track_id', 'team').unique().rows() == [(2, 'B')]


def test_two_sided_repair_requires_both_edges_after_assignment(venue):
    from aifootball.perception.gap_recovery import _apply

    a, b, w = evidence()
    rows = observations(a, b, w[0])
    events = {
        (1, 2): dict(bridge=2, reason='accepted', right_id=2),
        (2, 3): dict(bridge=2, reason='competing', right_id=3),
    }
    out = _apply(rows, venue, {1: (2, 0.2)}, {1: {4}, 2: {6}, 3: {9}}, events)
    assert rows.equals(out)
    assert events[1, 2]['reason'] == 'bridge_incomplete'


def test_bridge_cannot_undo_a_split_from_an_earlier_path(venue):
    from aifootball.perception.gap_recovery import _apply

    a, b, w = evidence()
    rows = observations(a, b, w[0])
    events = {
        (1, 2): dict(bridge=2, reason='accepted', right_id=2),
        (2, 3): dict(bridge=2, reason='accepted', right_id=3),
    }
    out = _apply(rows, venue, {1: (2, 0.2), 2: (3, 0.2)}, {1: {4}, 2: {6}, 3: {4}}, events)
    assert rows.equals(out)
    assert events[1, 2]['reason'] == 'bridge_incomplete'
    assert events[2, 3]['reason'] == 'chain_split'


def test_strong_rival_cannot_be_overridden_by_long_profile():
    from aifootball.perception.gap_recovery import _Profiles, _Tip

    class Views:
        def tip(self, seq, side):
            v = np.array([1.0, 0.0]) if side < 0 else np.array([0.85, np.sqrt(1 - 0.85**2)])
            return _Tip(12, 0.0, np.ones((12, 3)), v, 12, np.array([[1.0, 0.0]]))

    e = {}
    left, right = _Profiles.label_tips(Views(), [0], [1], e)
    assert not e
    assert left.vector @ right.vector == pytest.approx(0.85)
