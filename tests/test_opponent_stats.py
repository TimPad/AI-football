"""Synthetic, in-memory replays. No models, archives or database."""

from copy import deepcopy
from uuid import UUID

import pytest

from aifootball.analytics.exchange import ValidatedResult

pytest.importorskip('sqlalchemy')

from aifootball.analytics.opponent_stats import opponent_stats  # noqa: E402

HOME, AWAY, EXTRA = (str(UUID(int=n)) for n in (1, 2, 3))
ALIAS = dict(player_id=EXTRA, side='away', display_name='Игрок ID-7F9C')


def event(kind, ms, tid=2, **fields):
    return (
        dict(
            kind=kind,
            period=1,
            team='B',
            start_ms=ms,
            end_ms=ms,
            track_id=tid,
            direction='right',
            start_xy=None,
            end_xy=None,
            sequence=None,
            recipient_track_id=None,
            opponent_track_id=None,
            opponent_ms=None,
            success=None,
            on_target=None,
            excluded=False,
            confidence=None,
        )
        | fields
    )


def window(start, end, tid=2, pid=AWAY):
    return dict(track_id=tid, player_id=pid, start_ms=start, end_ms=end)


@pytest.fixture
def game():
    tracks = [dict(track_id=i, team='A' if i == 1 else 'B', intervals=[[0, 60]], role='player') for i in [1, 2, 3]]
    goals = [
        dict(
            period=1 if i < 3 else 2,
            team='B',
            plate='right',
            track_id=2,
            board_ms=6000 + i * 10000,
            at_ms=5000 + i * 10000,
            evidence='shot',
            assist_track_id=None,
            assist_ms=None,
        )
        for i in range(5)
    ]
    markers = [dict(side='left', t_s=2, period=1)] + [
        dict(side='right', t_s=g['board_ms'] / 1000, period=g['period']) for g in goals
    ]
    result = ValidatedResult(
        manifest=dict(match_id='m', run_id='r', source_video=dict(sha256='v', duration_s=60)),
        tracks=dict(tracks=tracks),
        report=dict(
            pitch=dict(length_m=40, width_m=20),
            scoreboard=dict(final=dict(left=1, right=5), goals=markers),
        ),
        checks={},
        files={},
        content_hash='h',
        events=dict(ledger=[], recovery=dict(goals=goals, saves=[], zones=[])),
    )
    frozen = dict(
        video=dict(sha256='v'),
        match_id='m',
        side_map=dict(A='home', B='away'),
        tracks=deepcopy(tracks),
        assigned={'1': HOME},
        lineup=[dict(player_id=HOME, side='home'), dict(player_id=AWAY, side='away')],
        protocol=[dict(id='home', kind='goal', side='home', player_id=HOME)]
        + [dict(id=str(i), kind='goal', side='away', player_id=None) for i in range(5)],
    )
    return result, frozen


def replay(game, bindings, aliases=()):
    return opponent_stats(*game, bindings, side='away', players_on_pitch=5, aliases=aliases)


def test_local_windows_do_not_extend_to_neighbouring_plays_or_halves(game):
    result, _ = game
    result.events['ledger'] = [
        event('carry', 999),
        event('carry', 1000),
        event('carry', 1999),
        event('carry', 2000),
        event('carry', 2500, excluded=True),
        event('carry', 3000),
        event('carry', 35001, period=2),
    ]
    original = deepcopy(game)
    bindings = [window(1000, 2000), window(2000, 3000, pid=EXTRA), window(35001, 35002, pid=EXTRA)]
    view = replay(game, bindings, [ALIAS])
    assert [r['player_id'] for r in view['rows']] == [None, AWAY, AWAY, EXTRA, EXTRA, None, EXTRA]
    assert view['players'] == {AWAY: {'carry': 2}, EXTRA: {'carry': 2}}
    assert view['period_players']['1'][EXTRA] == {'carry': 1}
    assert view['period_players']['2'] == {EXTRA: {'carry': 1}}
    assert view['rating']['ready_sides'] == ['home']
    assert game == original


def test_ambiguous_intersections_and_mask_gaps_abstain(game):
    result, _ = game
    result.events['ledger'] = [event('carry', ms) for ms in [1000, 1500, 2000, 2500, 3000]]
    for t in (result.tracks['tracks'][1], game[1]['tracks'][1]):
        t['intervals'] = [[0, 2.2], [2.8, 60]]
    view = replay(game, [window(1000, 2000)] * 2 + [window(1500, 3100, pid=EXTRA)], [ALIAS])
    assert [r['player_id'] for r in view['rows']] == [AWAY, None, EXTRA, None, EXTRA]
    assert view['rows'][1]['identity'] == 'ambiguous'
    assert view['players'] == {AWAY: {'carry': 1}, EXTRA: {'carry': 2}}


def test_pass_reception_uses_end_time_and_never_awards_a_pass_to_self(game):
    result, _ = game
    result.events['ledger'] = [
        event('pass', 1000, success=True, recipient_track_id=3, end_ms=1300),
        event('pass', 1500, success=True, recipient_track_id=3, end_ms=1700),
        event('pass', 1800, success=False, end_ms=1900),
        event('recovery', 2000, tid=1, team='A', opponent_track_id=2, opponent_ms=1800),
    ]
    bindings = [window(1000, 1810), window(1300, 1301, 3, EXTRA), window(1700, 1701, 3)]
    view = replay(game, bindings, [ALIAS])
    assert view['rows'][0]['recipient_id'] == EXTRA
    assert view['rows'][1]['skip'] == 'same_player'
    assert view['rows'][3]['opponent_id'] == AWAY
    assert view['players'][AWAY] == {'pass': 2, 'completed': 1, 'chances': 0}
    assert EXTRA not in view['players']


@pytest.mark.parametrize(('known', 'rated'), [(3, False), (4, True), (5, True)])
def test_goal_gate_preserves_denominator_and_opponents_rating(game, known, rated):
    result, _ = game
    hits = result.events['recovery']['goals']
    hits[0].update(assist_track_id=3, assist_ms=4400)
    result.events['ledger'] = [event('shot', 4400, 3, on_target=True), event('shot', 5000, on_target=True)]
    windows = [window(h['at_ms'], h['at_ms'] + 1) for h in hits[:known]]
    view = replay(game, windows + [window(4400, 4401, 3, EXTRA)], [ALIAS])
    rating = view['rating']
    assert rating['video_preview'] and not rating['complete']
    assert rating['model_version'] == 'match-points-v2'
    assert rating['policy']['goal_authors_min'] == 0.8
    assert rating['missing']['goals_by_side']['away'] == {'total': 5, 'without_author': 5 - known}
    assert ('away' in rating['ready_sides']) == rated
    assert [r['skip'] for r in view['rows']] == ['assist_contact', 'video_goal']
    assert view['players'][AWAY] == {'goals': known, 'shot': known, 'on_target': known}
    assert view['players'][EXTRA] == {'assists': 1}
    assert view['period_players']['1'][AWAY]['goals'] == 3
    assert view['period_players']['2'].get(AWAY, {}).get('goals') == (known - 3 or None)
    items = {i['player_id']: i for i in rating['items']}
    assert items[HOME]['parts'] == [dict(key='goal', count=1, points=1.0)]
    if rated:
        assert items[EXTRA]['display_name'] == ALIAS['display_name']
        assert items[EXTRA]['rating'] == 6.6
        assert items[AWAY]['parts'] == [dict(key='goal', count=known, points=float(known))]
        assert rating['missing']['without_on_court'] == 2
    else:
        assert set(items) == {HOME}


@pytest.mark.parametrize('bad', ['own', 'missing', 'wrong_score', 'wrong_path', 'duplicate', 'near', 'official'])
def test_unreconciled_finishes_cannot_unlock_rating_but_raw_stats_remain(game, bad):
    result, frozen = game
    result.events['ledger'] = [event('interception', 1200, evidence='defense')]
    hits = result.events['recovery']['goals']
    board = result.report['scoreboard']
    if bad == 'own':
        frozen['protocol'][1]['own_goal'] = True
    elif bad == 'missing':
        hits.pop()
    elif bad == 'wrong_score':
        board['final']['right'] = 4
    elif bad == 'wrong_path':
        board['goals'][:2] = reversed(board['goals'][:2])
    elif bad == 'duplicate':
        hits[1]['board_ms'] = hits[0]['board_ms']
    elif bad == 'near':
        hits[1]['at_ms'] = hits[0]['at_ms'] + 1000
    elif bad == 'official':
        frozen['protocol'][1]['player_id'] = AWAY
    view = replay(game, [window(1000, 50000)])
    assert not view['finishes']
    assert view['players'][AWAY] == {'interception': 1}
    assert view['rating']['ready_sides'] == ['home']
    assert view['rating']['missing']['goals_by_side']['away']['without_author'] == (
        4 if bad in ('official', 'own') else 5
    )


def test_score_only_requires_every_marker_and_uses_match_clock_only_if_complete(game):
    result, frozen = game
    frozen['protocol'][0]['player_id'] = None
    assert not replay(game, [window(1000, 50000)])['finishes']
    hits = result.events['recovery']['goals']
    hits[0]['board_ms'], hits[1]['board_ms'] = hits[1]['board_ms'], hits[0]['board_ms']
    hits.insert(0, hits[0] | dict(team='A', plate='left', at_ms=1800, board_ms=2000, track_id=1))
    view = replay(game, [window(1000, 50000)])
    assert len(view['finishes']) == 6
    assert view['rating']['ready_sides'] == ['home', 'away']
    assert any(p['key'] == 'team_conceded' for p in view['rating']['items'][0]['parts'])


@pytest.mark.parametrize(
    'bad',
    [
        window(-1, 1000),
        window(1000, 1000),
        window(1000, 60001),
        window(True, 1000),
        window(1, 2.5),
        window(1, 2, True),
        window(1, 2, 4),
        window(1, 2, 1),
        window(1, 2, pid=EXTRA),
        window(1, 2, pid=HOME),
        window(1, 2, pid='shirt-7'),
    ],
)
def test_rejects_bad_windows_or_unknown_identity(game, bad):
    with pytest.raises(ValueError):
        replay(game, [bad])


@pytest.mark.parametrize('bad', ['video', 'match', 'intervals', 'assigned', 'alias', 'team', 'display', 'outside'])
def test_rejects_unrelated_or_conflicting_evidence(game, bad):
    result, frozen = game
    alias = ALIAS.copy()
    if bad == 'video':
        frozen['video']['sha256'] = 'other'
    elif bad == 'match':
        frozen['match_id'] = 'other'
    elif bad == 'intervals':
        frozen['tracks'][1]['intervals'] = [[0, 65]]
    elif bad == 'assigned':
        frozen['assigned']['2'] = AWAY
    elif bad == 'alias':
        alias['player_id'] = AWAY
    elif bad == 'team':
        alias['side'] = 'home'
    elif bad == 'display':
        alias['display_name'] = ' '
    elif bad == 'outside':
        for t in (result.tracks['tracks'][1], frozen['tracks'][1]):
            t['intervals'] = [[1, 60]]
    with pytest.raises(ValueError):
        replay(game, [window(100, 200, pid=EXTRA)], [alias])
