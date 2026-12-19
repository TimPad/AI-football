from copy import deepcopy

import pytest

from aifootball.ratings.match_points import load_policy, match_points
from aifootball.ratings.match_points_v2 import compare_match_points, third


def data(n=1, completed=1):
    match = dict(
        lineup=[dict(player_id=i, side=s) for i, s in (('p', 'home'), ('mate', 'home'), ('opp', 'away'))],
        goals=[],
        cards=[],
        actions=[],
        passes={'p': n},
        goalkeepers={},
        presence={'p': [[0, 60000]]},
        partial=['shots'],
        policy=load_policy(),
    )
    attempts = [dict(id=str(i), player_id='p', t=i, success=i < completed) for i in range(n)]
    return dict(match=match, attempts=attempts, losses=[])


def first(args):
    return compare_match_points(**args)['items'][0]


def shot(player='mate', side='home', t=1000, x=36, y=10):
    return dict(kind='shot', id='s', t=t, side=side, player_id=player, x_m=x, y_m=y, direction='right')


def lost(x=2):
    return dict(id='l', player_id='p', t=10, x_m=x, direction='right')


def test_same_v1_no_mutation_and_no_implicit_turnovers():
    args = data(17, 12)
    original = deepcopy(args)
    out = compare_match_points(**args)
    assert args == original
    assert out['baseline'] == match_points(**original['match'])
    result = out['items'][0]
    assert result['accuracy'] == 12 / 17
    assert result['v1_score'] == 6.17
    assert result['delta'] == dict(accuracy=-0.09, loss=0, chance=0, defence=0)
    assert result['rating'] == 6.1
    assert first(data(50, 25))['score'] == 6.10
    assert first(data(0, 0))['accuracy'] is None


@pytest.mark.parametrize(
    'x,zone,penalty,change', [(0, 'own', -0.12, 0.05), (20, 'middle', -0.06, 0), (39, 'attack', -0.03, -0.03)]
)
def test_zones_mirror_and_only_successful_defence(x, zone, penalty, change):
    args = data()
    args['losses'] = [lost(x)]
    assert third(args['losses'][0]) == zone
    action = dict(side='home', player_id='p', t=100, x_m=40 - x, direction='left')
    args['match']['actions'] = [action | dict(kind='duel', success=False), action | dict(kind='recovery')]
    out = first(args)
    assert out['delta']['defence'] == change
    assert out['delta']['loss'] == penalty
    assert out['v1_score'] == 6.11


def test_loss_followed_by_counter_is_penalised_once():
    args = data(1, 0)
    args['match']['actions'] = [shot('opp', 'away', 6010)]
    args['losses'] = [lost() | dict(pass_id='0', shot_id='s')]
    assert first(args)['score'] == 5.82
    args['match']['actions'][0]['t'] += 1
    with pytest.raises(ValueError, match='window'):
        first(args)


@pytest.mark.parametrize('x,y,value', [(35, 10, 0.15), (30, 10, 0.10), (36, 19, 0.05), (18, 10, 0.05)])
def test_linked_chances_use_shot_geometry(x, y, value):
    args = data()
    args['attempts'][0]['shot_id'] = 's'
    args['match']['actions'] = [shot(x=x, y=y)]
    assert first(args)['delta']['chance'] == value
    args['match']['actions'][0].update(direction='left', x_m=40 - x)
    assert first(args)['delta']['chance'] == value


def test_incomplete_locations_stay_visible():
    args = data()
    args['match']['actions'] = [shot(x=None), dict(kind='shot_block', player_id='p', t=3, side='home')]
    args['attempts'][0]['shot_id'] = 's'
    args['losses'] = [lost(None)]
    out = compare_match_points(**args)
    assert out['missing_context'] == {'chance_location': 1, 'defence_location': 1, 'loss_location': 1}
    assert first(args)['score'] == 6.16


def test_distinguish_raw_change_from_ceiling_and_no_recredit_for_goals():
    args = data()
    args['match']['goals'] = [dict(id=str(i), player_id='mate', side='home', assist_id='p', t=10 + i) for i in range(7)]
    args['losses'] = [lost()]
    result = first(args)
    assert result['v1_rating'] == result['rating'] == 10
    assert result['score'] == pytest.approx(result['v1_score'] - 0.12)
    args['attempts'][0]['shot_id'] = 's'
    args['match']['actions'] = [shot() | {'outcome': 'goal'}]
    with pytest.raises(ValueError, match='protocol'):
        first(args)


@pytest.mark.parametrize('bad', [shot('p'), shot('opp', 'away'), shot(t=0), shot(x=41), shot(y=-1)])
def test_invalid_shot_links(bad):
    args = data()
    args['attempts'][0]['shot_id'] = 's'
    args['match']['actions'] = [bad]
    with pytest.raises(ValueError):
        first(args)


def test_reject_duplicate_credit_and_inconsistent_ledgers():
    args = data(2, 2)
    args['match']['actions'] = [shot()]
    for a in args['attempts']:
        a['shot_id'] = 's'
    with pytest.raises(ValueError, match='duplicate'):
        first(args)
    args = data(2, 0)
    args['losses'] = [lost() | dict(id=i, pass_id='0') for i in ['a', 'b']]
    with pytest.raises(ValueError, match='unique'):
        first(args)
    args['attempts'].pop()
    with pytest.raises(ValueError, match='counts'):
        first(args)
    args['attempts'] *= 2
    with pytest.raises(ValueError, match='distinct'):
        first(args)


def test_reject_relabelled_goal_and_inconsistent_opponent():
    args = data()
    args['match']['goals'] = [dict(id='g', player_id='mate', side='home', assist_id='p', t=1000)]
    args['match']['actions'] = [shot()]
    with pytest.raises(ValueError, match='protocol'):
        first(args)
    args['match']['actions'] = [shot('mate', 'away')]
    args['losses'] = [lost() | dict(shot_id='s')]
    with pytest.raises(ValueError, match='side'):
        first(args)


def test_no_fictitious_rating_for_a_player_without_v1_participation():
    args = data(0, 0)
    args['losses'] = [lost() | dict(player_id='mate')]
    result = compare_match_points(**args)
    assert result['missing_context'] == {'unrated_losses': 1}
    assert [r['player_id'] for r in result['items']] == ['p']


def test_v2_breakdown_and_best_player_are_based_on_adjusted_unrounded_scores():
    from aifootball.ratings.match_points_v2 import match_points_v2

    args = data(20, 10)
    args['losses'] = [lost()]
    args['match']['actions'] = [dict(kind='recovery', player_id='mate', side='home', t=11, direction='right', x_m=8)]
    assert match_points(**args['match'])['best_player_id'] == 'p'
    result = match_points_v2(**args)
    assert result['best_player_id'] == 'mate'
    p, mate = result['items']
    assert p['completed_passes'] == 10
    assert {x['key']: x['points'] for x in p['parts']} == {'loss_own': -0.12, 'pass': 0.05}
    assert p['rating'] == 5.9
    assert mate['rating'] == 6.2 and mate['parts'][-1] == dict(key='defence_own', count=1, points=0.05)


def test_service_link_keeps_event_clock_and_nonstandard_pitch_geometry():
    from aifootball.ratings.match_points_v2 import match_points_v2

    args = data()
    args['match']['actions'] = [{**shot(t=None, x=25, y=8), 'at': 6000, 'length_m': 30, 'width_m': 16}]
    args['attempts'][0]['shot_id'] = 's'
    result = match_points_v2(**args)
    assert result['items'][0]['parts'][-1] == dict(key='chance_close', count=1, points=0.15)
    assert third(dict(x_m=21, direction='right', length_m=30)) == 'attack'
