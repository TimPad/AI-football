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


def score(rows, assigned=None, tracks=None, protocol=(), *, recovery=None, side_map=None, scoreboard=None):
    if tracks is None:
        tracks = [dict(track_id=i, role='player', intervals=[[0, 60]]) for i in range(1, 4)]
    if assigned is None:
        assigned = {1: 'p', 2: 'q', 3: 'r'}
    return auto_ledger(
        run_id='fixed',
        ledger=rows,
        recovery=recovery,
        scoreboard=scoreboard,
        tracks=tracks,
        assigned=assigned,
        side_map={'A': 'home', 'B': 'away'} if side_map is None else side_map,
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


def _finish(**changes):
    return (
        dict(
            period=1,
            team='A',
            plate='left',
            board_ms=10500,
            track_id=1,
            at_ms=9000,
            evidence='flight',
            assist_track_id=2,
            assist_ms=7000,
        )
        | changes
    )


def test_finish_review_resolves_split_at_shot_and_pass_without_changing_protocol_or_rating():
    tracks = [
        dict(track_id=4, split_from=1, role='player', team='A', intervals=[[0, 9]]),
        dict(track_id=5, split_from=1, role='player', team='A', intervals=[[9, 20]]),
        dict(track_id=6, split_from=2, role='player', team='A', intervals=[[0, 8]]),
        dict(track_id=7, split_from=2, role='player', team='A', intervals=[[8, 20]]),
    ]
    protocol = [dict(id='manual', kind='goal', side='home', player_id='q', assist_id='p', video_ms=8000)]
    params = dict(assigned={4: 'q', 5: 'p', 6: 'q', 7: 'p'}, tracks=tracks, protocol=protocol)
    previous = score([], **params)
    assert previous['finish_review'] == []
    recovery = dict(goals=[_finish(), _finish(team='B')])
    view = score([], recovery=recovery, **params)
    assert view == previous | dict(finish_review=[_finish(side='home', player_id='p', assist_player_id='q')])
    assert protocol[0]['player_id'] == 'q' and protocol[0]['assist_id'] == 'p'
    assert recovery['goals'] == [_finish(), _finish(team='B')]


def test_finish_review_follows_scoreboard_mapping_and_refuses_ambiguous_or_wrong_side():
    reversed_sides = {'A': 'away', 'B': 'home'}
    recovery = dict(goals=[_finish(), _finish(plate='right')])
    view = score([], assigned={1: 'r', 2: 'q'}, side_map=reversed_sides, recovery=recovery)
    assert len(view['finish_review']) == 1
    hint = view['finish_review'][0]
    assert hint['side'] == 'away' and hint['player_id'] == 'r' and hint['assist_player_id'] is None
    assert score([], side_map={'A': 'home', 'B': 'home'}, recovery=recovery)['finish_review'] == []
    tracks = [dict(track_id=k, role='player', split_from=1, intervals=[[0, 10]]) for k in (4, 5)]
    assert (
        score([], assigned={4: 'p', 5: 'q'}, tracks=tracks, recovery=recovery)['finish_review'][0]['player_id'] is None
    )
    assert score([], assigned={1: 'r'}, recovery=recovery)['finish_review'][0]['player_id'] is None


def test_finish_review_does_not_suggest_a_self_assist_or_later_pass():
    for hint in [_finish(), _finish(assist_track_id=1), _finish(assist_ms=9000)]:
        view = score([], assigned={1: 'p', 2: 'p' if hint == _finish() else 'q'}, recovery={'goals': [hint]})
        assert view['finish_review'][0]['assist_player_id'] is None


def _zone(tid=1, frames=1500, near=1500, **changes):
    return dict(period=1, team='A', track_id=tid, frames=frames, near=near) | changes


def _recovery(zones, **changes):
    return dict(
        zones=zones, saves=[dict(period=1, team='A', track_id=1, at_ms=2000) | changes], goals=[], model_sha256=None
    )


def _unattributed_save():
    return entry('save', 1, 2000, evidence='lineblock') | dict(track_id=None)


def test_save_assignment_uses_direct_role_evidence_across_tracks_without_adding_events():
    row = _unattributed_save()
    tracks = [
        dict(track_id=1, role='player', team='A', intervals=[[0, 20]]),
        dict(track_id=2, role='player', team='A', intervals=[[21, 60]]),
    ]
    recovery = _recovery([_zone(1, 600, 600), _zone(2, 900, 450)])
    view = score([row], {1: 'p', 2: 'p'}, tracks, recovery=recovery)
    assert len(view['rows']) == 1 and view['rows'][0]['track_id'] == 1 and view['rows'][0]['player_id'] == 'p'
    assert view['teams']['home']['save'] == view['players']['p']['save'] == 1
    assert 'save' in parts(view, 'p')
    assert view['rating']['missing']['goalkeeper_unknown'] == ['away']
    assert row['track_id'] is None
    assert score([row], {1: 'p', 2: 'p'}, tracks)['rows'][0]['player_id'] is None
    assert not score([], recovery=recovery)['rows']


@pytest.mark.parametrize(
    'zones',
    [
        [_zone(frames=1499, near=1499)],
        [_zone(near=1049)],
        [_zone(period=2)],
        [_zone(team='B')],
        [_zone(1, 100, 100), _zone(2, 2000, 0)],
        [_zone(1, 100, 60), _zone(2, 2000, 2000)],
        [],
    ],
)
def test_save_cannot_default_to_a_roster_keeper_or_weak_zone(zones):
    tracks = [dict(track_id=k, team='A', role='player', intervals=[[0, 60]]) for k in (1, 2)]
    view = score([_unattributed_save()], {1: 'p', 2: 'p'}, tracks, recovery=_recovery(zones))
    assert view['rows'][0]['player_id'] is None
    assert view['teams']['home']['without_player'] == 1 and 'save' not in parts(view, 'p')


def test_conflicting_keeper_roles_or_mixed_tracks_do_not_credit_a_save():
    tracks = [dict(track_id=k, team='A', role='player', intervals=[[0, 60]]) for k in (1, 2)]
    recovery = _recovery([_zone(), _zone(2)])
    view = score([_unattributed_save()], tracks=tracks, recovery=recovery)
    assert view['rows'][0]['player_id'] is None
    assert 'home' in view['rating']['missing']['goalkeeper_unknown']
    cut = [
        dict(track_id=k, team='A', role='player', split_from=1, intervals=[span])
        for k, span in ((4, [0, 3]), (5, [3, 60]))
    ]
    view = score([_unattributed_save()], {4: 'p', 5: 'q'}, cut, recovery=recovery)
    assert view['rows'][0]['player_id'] is None and 'home' in view['rating']['missing']['goalkeeper_unknown']


def test_recovery_is_a_unique_exact_match_on_an_unassigned_live_save_only():
    rows = [_unattributed_save()]
    tracks = [dict(track_id=k, team='A', role='player', intervals=[[0, 60]]) for k in (1, 2)]
    for changes in (dict(period=2), dict(team='B'), dict(at_ms=2001)):
        assert score(rows, tracks=tracks, recovery=_recovery([_zone()], **changes))['rows'][0]['track_id'] is None
    recovery = _recovery([_zone()])
    for variant in (dict(excluded=True), dict(evidence='keeper_response'), dict(kind='pickup'), dict(track_id=2)):
        row = rows[0] | variant
        assert score([row], tracks=tracks, recovery=recovery)['rows'][0]['track_id'] == row['track_id']
    assert score(rows, {1: 'r'}, tracks, recovery=recovery)['rows'][0]['player_id'] is None
    recovery['saves'].append(dict(recovery['saves'][0], track_id=2))
    assert score(rows, tracks=tracks, recovery=recovery)['rows'][0]['player_id'] is None


def test_original_and_split_child_cannot_share_observations():
    tracks = [
        dict(track_id=1, role='player', team='A', intervals=[[0, 3]]),
        dict(track_id=4, role='player', team='A', split_from=1, intervals=[[3, 60]]),
    ]
    view = score([_unattributed_save()], {1: 'p', 4: 'q'}, tracks, recovery=_recovery([_zone()]))
    assert view['rows'][0]['track_id'] is None
    assert 'home' in view['rating']['missing']['goalkeeper_unknown']


def test_recovery_keeps_previous_save_points_and_does_not_infer_from_role_alone():
    tracks = [dict(track_id=1, team='A', role='goalkeeper', intervals=[[0, 60]])]
    explicit = entry('save', 1, 1000, evidence='lineblock')
    rows = [explicit, _unattributed_save()]
    before = score(rows, tracks=tracks)
    after = score(rows, tracks=tracks, recovery=_recovery([_zone(frames=200, near=200)]))
    assert before['rating'] == after['rating']
    assert after['rows'][0] == before['rows'][0]
    assert after['rows'][1]['player_id'] is None
    assert after['players']['p']['save'] == 1 and after['teams']['home']['save'] == 2


def test_repeated_save_time_and_outside_track_do_not_inherit_candidates():
    row = _unattributed_save()
    tracks = [dict(track_id=1, team='A', role='player', intervals=[[0, 60]])]
    recovery = _recovery([_zone()])
    view = score([row, row], tracks=tracks, recovery=recovery)
    assert all(r['player_id'] is None for r in view['rows'])
    tracks[0]['intervals'] = [[5, 60]]
    assert score([row], tracks=tracks, recovery=recovery)['rows'][0]['track_id'] is None


def test_complete_video_candidates_offer_separate_preview_only_for_anonymous_protocol():
    protocol = [dict(id='manual', kind='goal', side='home')]
    recovery = dict(goals=[_finish()])
    board = dict(goals=[dict(side='left', period=1, t_s=10.5)])
    rows = [entry('shot', 1, 9000, on_target=True), entry('shot', 2, 7000, on_target=True)]
    original = score(rows, protocol=protocol)
    enriched = score(rows, protocol=protocol, recovery=recovery, scoreboard=board)
    assert original['rating'] == enriched['rating']
    assert original['rows'] == enriched['rows']
    assert enriched['goals_without_time'] == 1
    preview = enriched['video_rating_preview']
    assert 'home' in preview['ready_sides']
    assert preview['missing']['goals_without_author'] == 0
    assert 'goal' in parts({'rating': preview}, 'p') and 'assist' in parts({'rating': preview}, 'q')
    assert all('shot_on_target' not in parts({'rating': preview}, k) for k in ('p', 'q'))
    assert protocol == [dict(id='manual', kind='goal', side='home')]
    for changes in (
        dict(own_goal=True),
        dict(video_ms=9000),
        dict(player_id='p'),
        dict(assist_id='q'),
        dict(side='away'),
    ):
        assert (
            score(rows, protocol=[protocol[0] | changes], recovery=recovery, scoreboard=board)['video_rating_preview']
            is None
        )
    for other in (
        None,
        dict(goals=[]),
        dict(goals=board['goals'] * 2),
        dict(goals=[dict(side='left', period=1, t_s=10)]),
    ):
        assert score(rows, protocol=protocol, recovery=recovery, scoreboard=other)['video_rating_preview'] is None
