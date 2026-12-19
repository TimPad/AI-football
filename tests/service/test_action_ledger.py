"""Private event review never writes manual facts or overrides a published rating."""

import json
from uuid import uuid4

import pytest

from aifootball.analytics.exchange import ExchangeError, validate_events
from aifootball.service.ratings.ledger import auto_ledger

from .test_analysis_import import upload
from .test_analysis_jobs import analytics_match, new_job  # noqa: F401
from .test_auto_rating_sources import _protocol


def entry(kind, tid, ms, **kw):
    return (
        dict(
            period=1,
            kind=kind,
            team='A' if tid < 3 else 'B',
            track_id=tid,
            start_ms=ms,
            end_ms=ms,
            start_xy=[35, 10],
            end_xy=None,
            direction='right' if tid < 3 else 'left',
            sequence=1,
            recipient_track_id=None,
            opponent_track_id=None,
            opponent_ms=None,
            success=None,
            on_target=None,
            confidence=0.7,
            excluded=False,
        )
        | kw
    )


def score(rows, assigned=None, tracks=None, protocol=()):
    if tracks is None:
        tracks = [dict(track_id=i, role='player', intervals=[[0, 60]]) for i in range(1, 4)]
    if assigned is None:
        assigned = {1: 'p', 2: 'q', 3: 'r'}
    return auto_ledger(
        run_id='fixed',
        ledger=rows,
        tracks=tracks,
        assigned=assigned,
        side_map={'A': 'home', 'B': 'away'},
        lineup=[dict(player_id=i, side=s) for i, s in [('p', 'home'), ('q', 'home'), ('r', 'away')]],
        protocol=protocol,
        pitch={'length_m': 40, 'width_m': 20},
        duration_ms=60000,
        players_on_pitch=5,
    )


def parts(view, pid):
    item = next(i for i in view['rating']['items'] if i['player_id'] == pid)
    return {p['key']: p['points'] for p in item['parts']}


def test_identity_cut_and_ambiguous_intervals():
    def track(i, a, b):
        return dict(track_id=i, split_from=1, role='player', intervals=[[a, b]])

    rows = [entry('shot', 1, t, on_target=True) for t in (500, 999, 1000, 2500, 3500, 4100)]
    result = score(rows, {4: 'p', 5: 'q', 6: 'r'}, [track(4, 0, 1), track(5, 1, 3), track(6, 2, 4)])
    assert [r['player_id'] for r in result['rows']] == ['p', 'p', 'q', None, None, None]
    assert [r['identity'] for r in result['rows'][-3:]] == ['ambiguous', 'wrong_side', 'outside_track']
    assert parts(result, 'p')['shot_on_target'] == 0.3 and parts(result, 'q')['shot_on_target'] == 0.15


def test_phase_link_requires_assigned_receiver_and_known_clock():
    p = entry('pass', 1, 1000, end_ms=1600, recipient_track_id=2, success=True)
    s = entry('shot', 2, 2000, on_target=True)
    view = score([p, s])
    assert parts(view, 'p')['chance_close'] == 0.15
    assert view['rows'][0]['shot_id'] == view['rows'][1]['id']
    for changed in [dict(period=2), dict(sequence=2), dict(start_ms=7100, end_ms=7100), dict(excluded=True)]:
        assert 'chance_close' not in parts(score([p, s | changed]), 'p')
    unnamed = score([p, s], {1: 'p'})
    assert unnamed['teams']['home']['chances'] == 1
    assert unnamed['players']['p']['chances'] == 0 and 'chance_close' not in parts(unnamed, 'p')
    assert score([p, s], {1: 'p', 2: 'p'})['rows'][0]['skip'] == 'same_player'
    goal = dict(id='g', kind='goal', player_id='q', side='home', video_ms=2000)
    result = score([p, s], protocol=[goal])
    assert 'chance_close' not in parts(result, 'p') and 'shot_on_target' not in parts(result, 'q')


def test_direct_counter_and_no_double_defence_or_automatic_recovery_credit():
    loss = entry('turnover', 1, 1000, opponent_track_id=3, opponent_ms=1350)
    gain = entry('recovery', 3, 1350, opponent_track_id=1, opponent_ms=1000)
    touch = dict(gain, kind='interception')
    duel = dict(gain, kind='duel', success=True)
    shot = entry('shot', 3, 2550, on_target=False)
    view = score([loss, gain, touch, duel, shot])
    assert parts(view, 'p') == {'loss_shot': -0.18}
    assert parts(view, 'r') == {'defence_own': 0.05, 'tackle': 0.15}
    assert parts(score([loss, gain, touch]), 'r')['interception'] == 0.1
    assert parts(score([loss, gain]), 'r') == {}
    assert parts(score([loss]), 'p') == {}
    assert parts(score([loss, gain, dict(shot, period=2)]), 'p') == {'loss_attack': -0.03}


@pytest.mark.parametrize(
    'bad',
    [
        dict(track_id=7),
        dict(start_ms=-1),
        dict(end_ms=999999),
        dict(team='Z'),
        dict(sequence=False),
        dict(start_xy=[10, 999]),
        dict(extra=1),
        dict(opponent_track_id=2),
    ],
)
def test_bad_ledger_is_rejected(bad):
    doc = dict(
        schema_version='1',
        ball=dict(model='test', sha256='a' * 64, frames_with_ball=0.8),
        kinds=[],
        events=[],
        ledger=[entry('shot', 1, 1000, **bad)],
    )
    with pytest.raises(ExchangeError):
        validate_events(doc, {1: {}, 2: {}}, dict(length_m=40, width_m=20), 60)


def test_api_is_scoped_read_only_and_resolves_assignments(admin_client, analytics_match, send_command):
    from test_analysis_exchange import events_doc, result_zip

    match, _ = _protocol(admin_client, analytics_match, send_command, publish=True)
    job = new_job(admin_client, match)
    doc = json.loads(events_doc())
    doc['ledger'] = [
        entry('pass', 1, 10000, end_ms=11200, recipient_track_id=2, success=True),
        entry('shot', 3, 140000, on_target=True),
    ]
    raw = result_zip(
        job, mutate=lambda m, *_: m.update(contract_version='3'), extras={'events.json': json.dumps(doc).encode()}
    )
    uploaded = upload(admin_client, match, raw)
    assert uploaded.status_code == 200, uploaded.text
    run = uploaded.json()
    base = f'/api/v1/matches/{match["id"]}'
    reader = f'{base}/action-ledger?run_id={run["id"]}'
    home = next(p['player_id'] for p in run['context']['rosters'] if p['side'] == 'home')
    saved = admin_client.put(
        f'{base}/analysis/runs/{run["id"]}/assignments',
        json={
            'request_id': str(uuid4()),
            'expected_revision': run['revision'],
            'side_map': {'A': 'home', 'B': 'away'},
            'assignments': [{'track_id': 1, 'player_id': home}],
        },
    )
    assert saved.status_code == 200, saved.text
    before = admin_client.get(f'{base}/performance-actions').json()
    response = admin_client.get(reader)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body['rows'][0]['player_id'] == home and body['rows'][1]['player_id'] is None
    assert body['rating']['model_version'] == 'match-points-v2' and body['rating']['complete'] is False
    assert admin_client.get(reader).json() == body
    assert admin_client.get(f'{base}/performance-actions').json() == before
    assert admin_client.get(reader.replace(match['id'], str(uuid4()))).status_code == 404
    assert admin_client.get(reader.replace('/api/v1/', '/api/v1/public/')).status_code == 404


def test_block_link_needs_one_opposing_shot_and_no_double_count_on_repeat():
    shot = entry('shot', 1, 1000, on_target=None)
    block = entry('shot_block', 3, 1500)
    one = score([shot, block])
    assert one['rows'][1]['shot_id'] == one['rows'][0]['id']
    assert score([shot, block]) == one
    assert score([shot, entry('shot', 2, 1300), block])['rows'][-1]['shot_id'] is None
    assert score([shot, dict(block, period=2)])['rows'][-1]['shot_id'] is None


def test_specialist_tackle_can_precede_gain_and_pickup_is_not_an_interception():
    rows = [
        entry('tackle', 1, 2200, success=True, evidence='defense'),
        entry('pickup', 1, 3900, evidence='defense'),
        entry('interception', 3, 5100, evidence='defense'),
        dict(entry('tackle', 3, 9900, success=True, evidence='defense'), track_id=None),
    ]
    view = score(rows)
    assert view['players']['p']['tackle'] == view['players']['p']['pickup'] == 1
    assert parts(view, 'p')['tackle'] == 0.15 and 'interception' not in parts(view, 'p')
    assert view['teams']['away']['tackle'] == 1 and 'tackle' not in parts(view, 'r')
    assert view['rows'][-1]['identity'] == 'no_track'
    assert parts(view, 'r')['interception'] == 0.1


def test_confirmed_loss_uses_transfer_zone_and_refuses_short_contacts_and_same_side():
    loss = entry(
        'turnover', 1, 1000, opponent_track_id=3, opponent_ms=1300, end_ms=1300, end_xy=[4, 6], evidence='control'
    )
    gain = entry('recovery', 3, 1300, opponent_track_id=1, opponent_ms=1000)
    assert parts(score([loss, gain]), 'p') == {'loss_own': -0.12}
    for reason in ('no_control', 'shot_release'):
        view = score([dict(loss, evidence=reason), gain])
        assert view['rows'][0]['skip'] == reason and parts(view, 'p') == {}
    assert parts(score([loss, dict(gain, team='A')]), 'p') == {}


def test_only_corroborated_shot_and_one_save_per_touch():
    shot = entry('shot', 1, 1200, evidence='keeper_contact', on_target=True)
    save = entry('save', 3, 1000, evidence='lineblock')
    blocked = entry('shot_block', 3, 1400, evidence='keeper_response')
    cross = entry('shot', 1, 7500, on_target=False, evidence='restart_cross')
    view = score([save, shot, blocked, cross])
    assert view['teams']['home']['shot'] == view['teams']['away']['save'] == 1
    assert view['rows'][0]['shot_id'] == view['rows'][1]['id']
    assert view['rows'][2]['skip'] == 'keeper_response'
    assert score([dict(shot, evidence=None), dict(save, start_ms=1500)])['rows'][1]['shot_id'] is None


def test_touchline_pass_only_bridges_a_short_internal_gap_on_one_uncut_track():
    tracks = [
        dict(track_id=1, role='player', intervals=[[0, 1], [3, 6]]),
        dict(track_id=2, role='player', intervals=[[0, 6]]),
    ]
    p = entry('pass', 1, 2000, recipient_track_id=2, success=True, end_ms=2600)
    assert score([p], tracks=tracks)['rows'][0]['player_id'] is None
    p['evidence'] = 'touchline'
    assert score([p], tracks=tracks)['rows'][0]['player_id'] == 'p'
    tracks[0]['intervals'] = [[0, 1], [5, 6]]
    assert score([p], tracks=tracks)['rows'][0]['player_id'] is None
    tracks[0]['intervals'] = [[0, 1]]
    tracks.append(dict(track_id=4, split_from=1, role='player', intervals=[[3, 6]]))
    assert score([p], tracks=tracks)['rows'][0]['player_id'] is None


@pytest.mark.parametrize('reason', ['pass_through', 'pressing'])
def test_pass_attribution_only_skips_the_flagged_attempt(reason):
    attempt = entry('pass', 1, 1000, end_ms=1600, opponent_track_id=3, opponent_ms=1600, success=False, evidence=reason)
    real = entry('pass', 1, 2400, end_ms=2900, recipient_track_id=2, success=True)
    view = score([attempt, real])
    assert [r['skip'] for r in view['rows']] == [reason, None]
    assert view['teams']['home']['pass'] == view['players']['p']['pass'] == 1
    assert parts(view, 'p') == parts(score([real]), 'p')


def test_kick_in_identity_requires_return_before_reception_without_a_cut():
    p = entry('pass', 1, 4000, recipient_track_id=2, success=True, end_ms=4600, evidence='kick_in_return')
    tracks = [
        dict(track_id=1, role='player', intervals=[[0, 1], [4.3, 6]]),
        dict(track_id=2, role='player', intervals=[[0, 6]]),
    ]
    assert score([p], tracks=tracks)['rows'][0]['player_id'] == 'p'
    for change in (dict(evidence='touchline'), dict(end_ms=4200), dict(end_ms=5800)):
        assert score([p | change], tracks=tracks)['rows'][0]['player_id'] is None
    tracks.append(dict(track_id=4, split_from=1, role='player', intervals=[[6, 7]]))
    assert score([p], tracks=tracks)['rows'][0]['player_id'] is None


def test_aerial_pass_and_later_loss_are_charged_to_distinct_players():
    proof = dict(evidence='aerial_receipt', sequence=None)
    rows = [
        entry('pass', 1, 500, end_ms=1200, end_xy=[30, 10], recipient_track_id=2, success=True, **proof),
        entry('turnover', 2, 1200, end_ms=2000, end_xy=[28, 10], opponent_track_id=3, opponent_ms=2000, **proof),
        entry('recovery', 3, 2000, opponent_track_id=2, opponent_ms=1200, **proof),
    ]
    view = score(rows)
    assert view['players']['p']['completed'] == 1
    assert not view['players']['p'].get('turnover')
    assert view['players']['q']['turnover'] == view['teams']['home']['turnover'] == 1
    assert view['teams']['away']['recovery'] == 1


def test_defense_loss_requires_a_unique_reverse_link_in_the_same_period():
    loss = entry(
        'turnover',
        1,
        1500,
        end_ms=2100,
        end_xy=[22, 8],
        evidence='defense_loss',
        opponent_track_id=3,
        opponent_ms=2100,
        sequence=None,
    )
    take = entry('tackle', 3, 1900, evidence='defense', opponent_track_id=1, opponent_ms=1500, success=True)
    view = score([loss, take])
    assert view['teams']['home']['turnover'] == view['teams']['away']['tackle'] == 1
    assert not view['teams']['away'].get('recovery')
    assert score([loss, take], {3: 'r'})['teams']['home']['turnover'] == 1
    for invalid in [
        [],
        [take, take],
        [take | dict(excluded=True)],
        [take | dict(period=2)],
        [take | dict(team='A')],
        [take | dict(opponent_ms=1550)],
        [take | dict(kind='pickup')],
        [take | dict(start_ms=2200)],
    ]:
        assert score([loss, *invalid])['rows'][0]['skip'] == 'unconfirmed_change'
