import json

import pytest
from scripts.scouting_pilot import VIDEO, classify, markdown, report, side_facts


def pass_point(**changes):
    return {
        'id': 'p',
        'side': 'home',
        'source': 'cv_auto',
        'start_ms': 70000,
        'player_id': None,
        'recipient_id': None,
        'verified': False,
        'success': True,
        'start_xy': [4, 8],
        'end_xy': [30, 2],
        'attacking_direction': 'right',
        **changes,
    }


def snapshot():
    return {
        'period': 'all',
        'source': {'kind': 'cv_auto', 'clock_basis': 'video'},
        'pitch': {'length_m': 40, 'width_m': 18},
        'coverage': {'shots': 'partial', 'passes': 'partial'},
        'passes': [pass_point(), pass_point(id='b', success=False), pass_point(id='c', end_xy=None)],
        'shots': [{'side': 'home'}],
        'video_players': [],
        'rows': [
            {'key': key, 'home': {'value': n}, 'away': {'value': 0}, 'source': 'cv_auto', 'coverage': 'partial'}
            for key, n in [('passes_total', 3), ('shots_total', 2), ('shots_on_target', 1)]
        ],
    }


def test_reverse_both_axes_and_use_end_not_start():
    forward = classify(pass_point(), 40, 18)
    reverse = classify(pass_point(start_xy=[36, 10], end_xy=[10, 16], attacking_direction='left'), 40, 18)
    assert forward == reverse
    assert forward['end_lane'] == 'left'
    assert forward['into_third'] and forward['long']


@pytest.mark.parametrize(
    'bad',
    [
        {'attacking_direction': 'unknown'},
        {'success': None},
        {'end_xy': [30, -0.1]},
        {'start_xy': [float('nan'), 1]},
        {'end_xy': None},
    ],
)
def test_missing_geometry_or_outcome_excluded(bad):
    assert classify(pass_point(**bad), 40, 18) is None


def test_quarters_and_boundaries():
    assert classify(pass_point(start_xy=[9, 8], end_xy=[20, 2]), 40, 18)['long']
    assert not classify(pass_point(start_xy=[10, 8], end_xy=[29, 2]), 40, 18)['long']
    result = classify(pass_point(start_xy=[10, 8], end_xy=[30, 12]), 40, 18)
    assert result['long'] and result['end_lane'] == 'right' and result['near_boundary']
    assert not classify(pass_point(start_xy=[27, 8]), 40, 18)['into_third']


def test_attempts_include_failures_and_unknown_players():
    c = side_facts(snapshot(), 'home')['counts']
    assert (c['mapped'], c['classified'], c['into_third'], c['into_third_ok']) == (3, 2, 2, 1)
    assert c['left'] == 1 and c['verified_flag'] == 0
    assert c['shots_total'] == 2 and c['shots_mapped'] == 1


def test_reject_duplicate_and_manual_data():
    stats = snapshot()
    stats['passes'][1]['id'] = 'p'
    with pytest.raises(ValueError, match='Повтор'):
        side_facts(stats, 'home')
    stats = snapshot()
    stats['rows'][1]['source'] = 'manual'
    with pytest.raises(ValueError, match='shots_total'):
        side_facts(stats, 'home')


def test_history_uses_team_id_and_one_slice_per_match(tmp_path):
    for day, home, away in [('01', 'A', 'B'), ('02', 'C', 'A')]:
        folder = tmp_path / 'public' / 'matches' / day
        (folder / 'action-stats').mkdir(parents=True)
        match = {
            'id': day,
            'status': 'ended',
            'scheduled_at': '2026-01-' + day,
            'home_team_id': home,
            'away_team_id': away,
            'home_name': home,
            'away_name': away,
        }
        (folder / 'index.json').write_text(json.dumps(match))
        (folder / 'action-stats' / f'q-{VIDEO}.json').write_text(json.dumps(snapshot()))
        (folder / 'action-stats' / 'index.json').write_text('{}')
    result = report(tmp_path, 'A')
    assert [m['side'] for m in result['matches']] == ['home', 'away']
    assert result['total']['into_third_ok'] == 1
    assert '01:10 Л' in markdown(result)
    assert '0 / 0' not in markdown(report(tmp_path, 'A', '02'))
    assert report(tmp_path, 'A', '02')['total']['into_third'] == 0
    with pytest.raises(ValueError, match='нет подходящих'):
        report(tmp_path, 'X')
