"""No database, files from organizers or model weights."""

from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip('sqlalchemy')
from scripts.eval_chain_preview import benchmark

from aifootball.service.analysis.chain_preview import ChainMatcher, frozen_chains
from aifootball.service.analysis.hybrid import track_key
from aifootball.service.analysis.identity_geometry import Geometry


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


def test_benchmark_masks_current_groups_and_uses_same_hidden_population():
    t, s, q = fixture_data()
    refs = preview()['examples']
    origin = dict(tracks=list(t.values()), groups=[])
    run = dict(
        id='old',
        tracks=origin,
        manifest={'source_video': {'sha256': 'video'}},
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
