"""No database, files from organizers or model weights."""

from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip('sqlalchemy')
from scripts.eval_chain_preview import benchmark

from aifootball.service.analysis.chain_preview import ChainMatcher, frozen_chains
from aifootball.service.analysis.consensus_preview import ConsensusMatcher, shift_graph, stable_lead
from aifootball.service.analysis.hybrid import track_key
from aifootball.service.analysis.identity_geometry import Geometry
from aifootball.service.analysis.stable_preview import StableMatcher, clipped_fraction, diffusion, pair_support


def fixture_data():
    tracks = {i: dict(track_id=i, team='A', role='player', intervals=[[i * 5, i * 5 + 4]]) for i in range(1, 11)}
    labels = np.array(['a'] * 3 + ['b'] * 3 + ['a'] * 3 + ['b'])
    scores = np.where(labels[:, None] == labels[None, :], 0.97, 0.01)
    np.fill_diagonal(scores, 0)
    checks = np.full(10, '', dtype='U8')
    return tracks, scores, checks


def bank(tracks, scores, checks):
    return {track_key(t): i for i, t in enumerate(tracks.values())}, scores, checks


def make(tracks, scores, checks, **kwargs):
    return ChainMatcher(tracks, bank(tracks, scores, checks), Geometry({}, []), **kwargs)


def preview():
    examples = {'a': [1, 2, 3], 'b': [4, 5, 6]}
    return dict(
        examples=examples,
        available=deepcopy(examples),
        automatic=[],
        saved={},
        accepted=[dict(track_id=7, player_id='a'), dict(track_id=10, player_id='b')],
        review=[dict(track_id=8, reason='weak'), dict(track_id=9, reason='close')],
    )


def test_three_views_never_use_a_weak_or_protected_example():
    t, s, q = fixture_data()
    q[2] = 'mixed'
    q[6] = 'sparse'
    m = make(t, s, q, protected={9})
    first = m.first_examples(dict(a=[3, 2, 1], b=[4]))
    assert first == {'a': 1, 'b': 4}
    triples = m.suggest(first)
    assert triples['a'] == [1, 2, 8]
    assert len(triples['b']) == 3 and set(triples['b']) <= {4, 5, 6, 10}
    with pytest.raises(ValueError):
        m.suggest({'a': 1, 'b': 1})
    with pytest.raises(ValueError):
        m.first_examples({'a': [3, 7, 9]})


def test_separated_references_and_rejection_of_an_ambiguous_neighbour():
    t, s, q = fixture_data()
    t[2]['intervals'] = t[1]['intervals']
    t[3]['split_from'] = 1
    s[6:9, 3] = s[3, 6:9] = 0.97
    m = make(t, s, q)
    assert 'a' not in m.suggest(dict(a=1, b=4))


def test_frozen_groups_are_all_or_nothing():
    t, _, _ = fixture_data()
    old = dict(tracks=deepcopy(list(t.values())), groups=[{'track_ids': [7, 8, 9]}, {'track_ids': [6, 10]}])
    t[9]['intervals'][0][0] += 0.01
    assert frozen_chains(old, t) == [(6, 10)]


def test_chain_resolves_weak_parts_without_writing_or_self_reinforcement():
    m = make(*fixture_data())
    p = preview()
    got, log = m.resolve(p, [(7, 8, 9)])
    assert got == {7: 'a', 8: 'a', 9: 'a', 10: 'b'}
    assert log[0]['added'] == [8, 9] and p == preview()
    got, log = m.resolve(p, [])
    assert got[8] == got[9] == 'a' and log[0]['kind'] == 'appearance'
    assert not set(range(1, 7)) & got.keys()


def test_conflict_blocks_chain_even_if_other_parts_agree():
    m = make(*fixture_data())
    got, log = m.resolve(preview(), [(7, 8, 9, 10)])
    assert got == {} and log[0]['status'] == 'conflict'
    with pytest.raises(ValueError):
        m.resolve(preview(), [(7, 8), (8, 9)])


@pytest.mark.parametrize('block', ['mixed', 'protected', 'clash', 'split', 'previous', 'duplicate'])
def test_safety_gates(block):
    t, s, q = fixture_data()
    p = preview()
    if block == 'mixed':
        q[7] = 'mixed'
    if block == 'clash':
        t[8]['intervals'] = t[1]['intervals']
    if block == 'split':
        t[8]['split_from'] = 7
    if block == 'previous':
        p['review'][0]['reason'] = 'manual'
    m = make(t, s, q, protected={8} if block == 'protected' else set())
    if block == 'duplicate':
        m.twins.update([8, 9])
    got, _ = m.resolve(p, [(7, 8, 9)])
    assert 8 not in got and 9 not in got


def test_extra_owners_cannot_enter_disguised_as_examples():
    m = make(*fixture_data())
    p = preview()
    p['available']['a'].append(7)
    with pytest.raises(ValueError, match='isolated'):
        m.resolve(p, [])


def synthetic_review():
    t, s, q = fixture_data()
    refs = preview()['examples']
    origin = dict(tracks=list(t.values()), groups=[])
    run = dict(
        id='old',
        tracks=origin,
        manifest={'source_video': {'sha256': 'video', 'width': 100, 'height': 100}},
        side_map={'A': 'away', 'B': 'home'},
        side_map_verified=True,
        match_id='test',
        created_at='2026-01-01',
        revision=1,
        absent_players=[],
    )
    latest = deepcopy(run)
    latest.update(id='new', created_at='2026-01-02')
    labels = {i: o for o, g in refs.items() for i in g} | {7: 'a', 8: 'a', 9: 'a', 10: 'b'}
    data = dict(
        run=latest,
        context=dict(rosters=[dict(side='away', player_id=o) for o in refs]),
        ass={str(i): dict(player_id=o) for i, o in labels.items()},
    )

    return t, s, q, refs, run, data


def test_benchmark_masks_current_groups_and_uses_same_hidden_population():
    t, s, q, refs, run, data = synthetic_review()
    latest = data['run']

    def evaluate():
        return benchmark(data, run, 'A', refs, bank(t, s, q), Geometry({}, []))

    result = evaluate()
    assert result['tested'] == 4
    for v in result['variants'].values():
        assert sum(v['common'].values()) == result['common']
    latest['tracks']['groups'] = [{'track_ids': [7, 10]}]
    assert evaluate() == result
    latest['manifest']['source_video']['sha256'] = 'other'
    with pytest.raises(ValueError, match='matching'):
        evaluate()


def stable(t, s, q, *, cuts=None, separated=None, **options):
    return StableMatcher(
        t, bank(t, s, q), Geometry(separated or {}, []), dict.fromkeys(t, 0.0) | (cuts or {}), **options
    )


def test_missing_clipped_and_invalid_detections_are_not_clear_views():
    obs = {1: [[0, 5, 5, 40, 40], [1, 0, 10, 50, 50]], 2: [], 3: [[0, 12, 12, np.nan, 40], [1, 30, 10, 20, 40]]}
    assert clipped_fraction(obs, 100, 100) == {1: 0.5, 3: 1.0}
    with pytest.raises(ValueError):
        clipped_fraction(obs, 0, 100)
    with pytest.raises(ValueError):
        stable(*fixture_data(), cuts={8: -1})


def test_pair_support_ignores_order_and_graph_handles_no_neighbours():
    x = np.array([[0.9, 0.8, 0.1, 0.2, 0.5, 0.6]])
    refs = np.arange(6).reshape(2, 3)
    np.testing.assert_allclose(pair_support(x, refs), [[0.85, 0.55]])
    np.testing.assert_allclose(pair_support(x, refs), pair_support(x, refs[:, ::-1]))
    np.testing.assert_equal(diffusion(np.eye(4), np.ones(4), 12, 2), np.zeros((4, 4)))
    np.testing.assert_equal(diffusion(np.ones((4, 4)), np.zeros(4), 50, 3), np.zeros((4, 4)))


def test_stable_predictions_are_independent_of_order_within_a_confirmed_triple():
    m = stable(*fixture_data())
    p = preview()
    got, _ = m.resolve(p, [(7, 8, 9)])
    assert got == {7: 'a', 8: 'a', 9: 'a', 10: 'b'}
    assert p == preview()
    p['examples']['a'].reverse()
    assert m.resolve(p, [(7, 8, 9)])[0] == got
    assert not m.resolve(preview(), [(7, 8, 9, 10)])[0]


def test_short_distant_or_clipped_tracks_are_deferred_and_not_used_for_examples():
    t, s, q = fixture_data()
    t[7]['intervals'] = [[601, 605]]
    m = stable(t, s, q, cuts={8: 1.0})
    assert not {7, 8}.intersection(m.resolve(preview(), [])[0])
    assert not {7, 8}.intersection(m.suggest(dict(a=1, b=4))['a'])


@pytest.mark.parametrize(
    'block', ['protected', 'separated', 'conflict', 'time', 'manual', 'clash', 'mixed', 'duplicate']
)
def test_new_recovery_respects_vetoes(block):
    t, s, q = fixture_data()
    p = preview()
    proposals = {7: 'a', 10: 'b'}
    assert stable(t, s, q).stabilize(p, proposals, [], [])[0][8] == 'a'
    if block == 'manual':
        p['review'][0]['reason'] = 'manual'
    if block == 'mixed':
        q[7] = 'mixed'
    if block == 'clash':
        t[8]['intervals'] = t[1]['intervals']
    audit = [{'status': block, 'ids': [8]}] if block in ('time', 'conflict') else []
    m = stable(
        t,
        s,
        q,
        protected={8} if block == 'protected' else set(),
        separated={(7, 8): {}} if block == 'separated' else {},
    )
    if block == 'duplicate':
        m.twins.add(8)
    got, _ = m.stabilize(p, proposals, audit, [])
    assert 8 not in got


@pytest.mark.parametrize('include_consensus', [False, True])
def test_paired_trial_evaluates_only_unseen_tracks_and_swaps_one_start(monkeypatch, include_consensus):
    from scripts import eval_stable_preview as evaluation

    t, s, q, refs, run, data = synthetic_review()
    current = deepcopy(data)
    monkeypatch.setattr(evaluation, 'geometry', lambda *_: {i: [[0, 5, 5, 40, 40]] for i in t})
    monkeypatch.setattr(evaluation, 'team_geometry', lambda *_: Geometry({}, []))
    c = evaluation.Comparison(data, run, 'A', bank(t, s, q), None, include_consensus=include_consensus)
    assert set(c.methods) == ({'v28', 'v29', 'v30'} if include_consensus else {'v28', 'v29'})
    both = c.compare(refs, swap='a')
    assert both['anchors'] == {'a': 1, 'b': 4}
    if include_consensus:
        for field in ('examples', 'alternate_examples', 'fallback', 'proposals'):
            assert both['v29'][field] == both['v30'][field]
    shared = set(t)
    for k in c.methods:
        r = both[k]
        assert sum(r['metrics'].values()) == 4
        assert r['examples']['a'][0] == 1 and r['alternate_examples']['a'][0] == 2
        for key, pred in [('examples', 'predictions'), ('alternate_examples', 'alternate')]:
            visible = {i for ids in r[key].values() for i in ids}
            assert len(visible) == 6 and not visible.intersection(r[pred])
            shared -= visible
    assert len(shared) == both['common']
    for k in c.methods:
        r = both[k]
        assert r['changes'] == sum(r['predictions'].get(i) != r['alternate'].get(i) for i in shared)
    assert data == current
    with pytest.raises(ValueError, match='Reference triples'):
        c.compare(refs | {'a': [1, 2, 10]})


def test_all_pairs_must_win_even_if_the_two_strongest_examples_agree():
    refs = np.arange(6).reshape(2, 3)
    x = np.array([[0.95, 0.9, 0.1, 0.7, 0.6, 0.1], [0.95, 0.9, 0.8, 0.7, 0.6, 0.1], [0.5] * 6])
    for order in (refs, refs[:, ::-1]):
        _, winner, _, _, _, steady = stable_lead(x, order)
        np.testing.assert_equal(winner[:2], [0, 0])
        np.testing.assert_equal(steady, [False, True, False])


def test_shift_graph_requires_visible_peers_and_filters_simultaneous_boxes():
    mask = np.ones(5, dtype=bool)
    gap = np.zeros((5, 5))
    conflict = np.zeros((5, 5), dtype=bool)
    for affinity, blocked, use in [
        (np.eye(5), conflict, mask),
        (np.ones_like(gap), ~conflict, mask),
        (np.ones_like(gap), conflict, ~mask),
    ]:
        np.testing.assert_equal(shift_graph(affinity, gap, blocked, use), gap)
    assert shift_graph(gap[:0, :0], gap[:0, :0], conflict[:0, :0], mask[:0]).shape == (0, 0)
    t, s, q = fixture_data()
    t[7]['intervals'] = [[5, 9], [45, 49]]
    m = ConsensusMatcher(t, bank(t, s, q), Geometry({}, []), dict.fromkeys(t, 0.0))
    assert m.conflict[6, 0] and m.conflict[6, 8] and not m.conflict[6, 7]
    assert m.nearby[6, 6] == m.nearby[6, 0] == m.nearby[6, 8] == 0
    assert m.nearby[6, 7] > 0


@pytest.mark.parametrize('reason', ['protected', 'manual', 'clipped', 'mixed', 'duplicate', 'time', 'conflict'])
def test_consensus_preserves_vetoes_and_never_uses_saved_answers(reason):
    t, s, q = fixture_data()
    cuts = dict.fromkeys(t, 0.0)
    p = preview()

    def model(protected=()):
        return ConsensusMatcher(t, bank(t, s, q), Geometry({}, []), cuts, protected=protected)

    got = model().resolve(p, [(7, 8, 9)])[0]
    assert got == {7: 'a', 8: 'a', 9: 'a', 10: 'b'} and p == preview()
    if reason == 'manual':
        p['review'][0]['reason'] = 'manual'
    if reason == 'mixed':
        q[7] = 'mixed'
    if reason == 'time':
        t[8]['intervals'] = t[1]['intervals']
    if reason == 'clipped':
        cuts[8] = 1
    m = model({8} if reason == 'protected' else set())
    if reason == 'duplicate':
        m.twins.add(8)
    groups = [(7, 8, 9, 10)] if reason == 'conflict' else []
    assert 8 not in m.resolve(p, groups)[0]
    p['saved'] = {8: 'a'}
    with pytest.raises(ValueError, match='isolated'):
        m.resolve(p, groups)


def test_consensus_does_not_assign_overlapping_tracks_to_the_same_player():
    t, s, q = fixture_data()
    t[8]['intervals'] = t[7]['intervals']
    m = ConsensusMatcher(t, bank(t, s, q), Geometry({}, []), dict.fromkeys(t, 0.0))
    p = preview()
    out = m.resolve(p, [])[0]
    assert len({7, 8}.intersection(out)) <= 1
    p['examples']['a'].reverse()
    assert m.resolve(p, [])[0] == out


def test_unusable_group_cannot_propagate_or_override_an_example():
    t, s, q = fixture_data()
    p = preview()
    p['review'][0]['reason'] = 'manual'
    m = ConsensusMatcher(t, bank(t, s, q), Geometry({}, []), dict.fromkeys(t, 0.0))
    # 7 has independent support. 8 is under review and 9 must not inherit 7's name.
    assert m.resolve(p, [(7, 8, 9)])[0] == {7: 'a', 10: 'b'}
    # A confirmed example of player B inside the unusable group blocks player A.
    assert m.resolve(p, [(4, 7, 8, 9)])[0] == {10: 'b'}
    assert p['review'][0]['reason'] == 'manual'
