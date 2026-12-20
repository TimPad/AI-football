"""Only synthetic UUIDs and frame observations. No CV models or database."""

import json
from types import SimpleNamespace
from uuid import UUID

import polars as pl
import pytest

from aifootball.analytics.ledger_pass_review import apply_pass_review, read_review, review_context

pytest.importorskip('sqlalchemy')
from aifootball.analytics.opponent_stats import opponent_stats  # noqa: E402
from test_opponent_stats import ALIAS, EXTRA, event, game, window  # noqa: E402, F401

KEEPER, PARTNER, RIVAL = (str(UUID(int=n)) for n in (10, 11, 12))
SIDES = {KEEPER: 'home', PARTNER: 'home', RIVAL: 'away'}
TEAMS = {'A': 'home', 'B': 'away'}


def row(key, kind='pass', **changes):
    return (
        dict(
            id=key,
            kind=kind,
            team='B',
            side='away',
            period=1,
            track_id=8,
            start_ms=1100,
            end_ms=1400,
            direction='right',
            success=False,
            player_id=None,
            recipient_id=None,
            identity='unassigned',
            skip=None,
            opponent_track_id=6,
            opponent_ms=1400,
            opponent_id=PARTNER,
            recipient_track_id=None,
            possession_id='old',
            sequence=8,
        )
        | changes
    )


def check(rows, *decisions):
    apply_pass_review(rows, decisions, SIDES, TEAMS, {KEEPER})


def restart(**fields):
    return dict(id='p', action='assign', player_id=KEEPER, recipient_id=PARTNER, success=True) | fields


def test_switch_removes_only_reciprocal_counterpart_and_resets_the_old_chain():
    gain = row('r', 'recovery', start_ms=1400, track_id=6, opponent_track_id=8, opponent_ms=1100, side='home')
    rows = [row('p'), row('t', 'turnover'), gain, gain | dict(id='other', opponent_track_id=7)]
    check(rows, restart())
    p = rows[0]
    assert (p['team'], p['side'], p['direction'], p['success']) == ('A', 'home', 'left', True)
    assert (p['player_id'], p['recipient_id']) == (KEEPER, PARTNER)
    assert all(p[k] is None for k in ('possession_id', 'opponent_id', 'opponent_track_id', 'opponent_ms'))
    assert [r['skip'] for r in rows] == [None, 'reviewed_no_change', 'reviewed_no_change', None]


def test_merge_split_keeper_and_fix_back_pass():
    after = row(
        'after',
        side='home',
        track_id=6,
        player_id=KEEPER,
        success=True,
        recipient_id=PARTNER,
        start_ms=1800,
        end_ms=2200,
        end_xy=[4, 5],
    )
    before = row(
        'before', side='home', player_id=PARTNER, start_ms=100, end_ms=500, opponent_ms=500, opponent_track_id=8
    )
    rows = [before, row('p'), after]
    check(rows, restart(incoming_pass='before', merge_duplicate='after'))
    assert before['success'] and before['recipient_id'] == KEEPER and before['identity'] == 'reviewed_pass'
    assert after['skip'] == 'reviewed_duplicate'
    assert rows[1]['end_xy'] == [4, 5] and rows[1]['end_ms'] == 2200


@pytest.mark.parametrize(
    'bad',
    [
        restart(player_id=PARTNER, recipient_id=KEEPER),
        restart(success=False),
        restart(recipient_id=KEEPER),
        restart(recipient_id=RIVAL),
        restart(merge_duplicate='unrelated'),
        restart(player_id='unknown'),
    ],
)
def test_review_does_not_override_identity_or_conflicting_side(bad):
    with pytest.raises(ValueError):
        check([row('p')], bad)
    with pytest.raises(ValueError):
        check([row('p', player_id=RIVAL)], restart())


def test_independent_change_survives_a_rejected_pass():
    rows = [row('p'), row('loss', 'turnover')]
    check(rows, dict(id='p', action='reject'))
    assert [r['skip'] for r in rows] == ['reviewed_no_pass', None]


def test_private_review_is_pinned_to_package_snapshot_and_id_windows(tmp_path):
    result = SimpleNamespace(manifest=dict(match_id='m', run_id='r'), content_hash='package')
    ctx = review_context(result, b'lineup', b'windows', 5)
    path = tmp_path / 'review.json'

    def read():
        return read_review(path, result, b'lineup', b'windows', 5)

    path.write_text(json.dumps(ctx | dict(decisions=[restart()])))
    assert read() == [restart()]
    with pytest.raises(ValueError):
        read_review(path, result, b'lineup', b'new-windows', 5)
    for change in (
        dict(content_hash='other'),
        dict(snapshot_sha256='wrong'),
        dict(decisions=[restart()] * 2),
        dict(decisions=[restart(start_xy=[4, 5])]),
        dict(proposals=[]),
    ):
        path.write_text(json.dumps(ctx | dict(decisions=[restart()]) | change))
        with pytest.raises(ValueError):
            read()


def test_measure_contacts_from_matching_non_interpolated_observations(tmp_path):
    result = SimpleNamespace(
        manifest=dict(
            match_id='m', run_id='r', context_hash='c', source_video={'sha256': 'v'}, camera_profile_id='venue'
        ),
        report={'pitch': {'length_m': 40, 'width_m': 20}},
        content_hash='h',
    )
    ctx = review_context(result, b'f', None, 5)
    path = tmp_path / 'review.json'
    path.write_text(json.dumps(ctx | dict(decisions=[restart(contacts=dict(start=[3, 1120], end=[9, 1480]))])))
    (tmp_path / 'meta.json').write_text(
        json.dumps(dict(context_hash='c', source_sha256='v', camera_profile_id='venue'))
    )
    points = pl.DataFrame(
        dict(
            ts=[1.11, 1.48, 1.59],
            track_id=[3, 9, 9],
            x_m=[3.0, 7.0, 6.0],
            y_m=[2.0, 4.0, 5.0],
            interpolated=[False, True, False],
        )
    )
    points.write_parquet(tmp_path / 'state.parquet')

    def read():
        return read_review(path, result, b'f', None, 5, artifacts=tmp_path)

    rows = [row('p')]
    check(rows, *read())
    assert (rows[0]['start_xy'], rows[0]['end_xy'], rows[0]['track_id']) == ([3, 2], [6, 5], 3)
    points.head(2).write_parquet(tmp_path / 'state.parquet')
    with pytest.raises(ValueError, match='Unobserved'):
        read()


def test_joint_replay_recomputes_half_totals_and_points_without_mutation(game):
    result, snapshot = game
    result.events['ledger'] = [
        event('pass', ms, success=True, recipient_track_id=3, start_xy=[1, 1], end_xy=[2, 2])
        for ms in (1200, 2400, 3600)
    ]

    def run(decisions=()):
        return opponent_stats(
            result,
            snapshot,
            [window(4000, 50000)],
            side='away',
            players_on_pitch=5,
            aliases=[ALIAS],
            pass_decisions=decisions,
        )

    original = run()
    a, b, _ = original['rows']
    decisions = [dict(id=a['id'], action='assign', player_id=EXTRA), dict(id=b['id'], action='reject')]
    updated = run(decisions)
    assert updated['teams']['away']['pass'] == 2
    assert updated['period_players']['1'][EXTRA]['completed'] == 1
    assert updated['rows'][2]['player_id'] is None
    player = next(p for p in updated['rating']['items'] if str(p['player_id']) == EXTRA)
    assert player['completed_passes'] == 1
    assert run(decisions) == updated and run() == original


def correction(**updates):
    return (
        dict(
            id='p',
            action='correct',
            player_id=PARTNER,
            side='home',
            recipient_id=KEEPER,
            success=True,
            measured=dict(
                track_id=11, recipient_track_id=6, start_ms=1010, end_ms=1610, start_xy=[10, 4], end_xy=[5, 6]
            ),
        )
        | updates
    )


def test_repair_outfield_transfer_with_unordered_duplicate_chain_and_first_time_finish():
    from aifootball.service.ratings.ledger import _links

    p = row('p', side='home', team='A', shot_id=None)
    shot = row(
        'shot',
        'shot',
        side='home',
        team='A',
        track_id=8,
        start_ms=1720,
        end_ms=1720,
        player_id=PARTNER,
        shot_id=None,
        possession_id=None,
        on_target=False,
    )
    previous = row('false', 'pass', player_id=RIVAL, track_id=6, opponent_track_id=15)
    gain = row('gain', 'recovery', track_id=15, opponent_track_id=12)
    rows = [p, previous, gain, shot]
    check(rows, correction(remove=['gain', 'false'], first_time_shot=['shot']))
    _links([r for r in rows if not r['skip']], 5000)
    assert p['shot_id'] == 'shot'
    assert shot['player_id'] == KEEPER and shot['start_ms'] == 1610 and shot['start_xy'] == p['end_xy']
    assert [gain['skip'], previous['skip']] == ['reviewed_no_change', 'reviewed_no_pass']


def test_correction_checks_previous_identity_and_reverses_direction_without_changing_other_contacts():
    p = row('p', player_id=RIVAL, identity='assigned', success=True, recipient_id=RIVAL)
    other = row('other', 'carry')
    with pytest.raises(ValueError):
        check([p], correction())
    check([p, other], correction(previous_player_id=RIVAL))
    assert p['side'] == 'home' and p['team'] == 'A' and p['direction'] == 'left'
    assert p['recipient_id'] == KEEPER and p['player_id'] == PARTNER
    assert p['opponent_id'] is None and p['possession_id'] is None
    assert other == row('other', 'carry')


def test_missing_identity_is_never_guessed_at_either_end():
    p = row('p')
    check([p], correction(player_id=None))
    assert p['success'] and p['player_id'] is None and p['recipient_id'] == KEEPER
    p = row('p')
    check([p], correction(recipient_id=None))
    assert p['success'] and p['recipient_id'] is None
    p = row('p')
    rows = [p, row('r', 'recovery')]
    check(rows, dict(id='p', action='defer', remove=['r']))
    assert p == row('p') and rows[1]['skip'] == 'reviewed_no_change'


@pytest.mark.parametrize(
    'bad',
    [
        dict(side='away'),
        dict(player_id=KEEPER),
        dict(player_id='unknown'),
        dict(recipient_id=RIVAL),
        dict(success=False),
        dict(opponent_id=RIVAL),
        dict(remove=['shot']),
        dict(remove=['far']),
        dict(remove=['period']),
        dict(observed_periods=[2]),
        dict(remove=['unrelated']),
        dict(remove=['missing']),
        dict(receiver_actions=['shot']),
        dict(first_time_shot=['shot']),
        dict(sender_actions=['p']),
        dict(measured=correction()['measured'] | dict(end_ms=1000)),
        dict(measured=correction()['measured'] | dict(track_id=6)),
    ],
)
def test_review_does_not_remove_unrelated_or_protected_events(bad):
    rows = [
        row('p'),
        row('shot', 'shot', on_target=True),
        row('period', 'recovery', period=2),
        row('far', 'recovery', start_ms=9000, end_ms=9000),
        row('unrelated', 'carry', track_id=7, opponent_track_id=None),
    ]
    with pytest.raises(ValueError):
        check(rows, correction(**bad))


def test_opponent_contact_and_real_loss_have_the_correct_author():
    p = row('p')
    gain = row('gain', 'recovery', track_id=6, start_ms=1500)
    loss = row('loss', 'turnover', track_id=11, side='home')
    check(
        [p, gain, loss],
        correction(
            recipient_id=None, success=False, opponent_id=RIVAL, sender_actions=['loss'], opponent_actions=['gain']
        ),
    )
    assert p['opponent_id'] == RIVAL and p['recipient_track_id'] is None
    assert gain['player_id'] == RIVAL and gain['opponent_id'] == loss['player_id'] == PARTNER
    assert gain['start_ms'] == loss['end_ms'] == p['end_ms']


def test_private_decisions_reject_overlaps_and_injected_coordinates(tmp_path):
    result = SimpleNamespace(manifest=dict(match_id='m', run_id='r'), content_hash='h')
    ctx = review_context(result, b'f', None, 5)
    path = tmp_path / 'review.json'
    d = correction(contacts=dict(start=[11, 1000], end=[6, 1600]))
    d.pop('measured')
    for bad in (
        dict(measured={}),
        dict(end_xy=[10, 3]),
        dict(automatic=True),
        dict(success=1),
        dict(remove=['p']),
        dict(remove=['x'], receiver_actions=['x']),
        dict(recipient_id=None, receiver_actions=['r']),
        dict(opponent_id=RIVAL),
        dict(remove='x'),
        dict(first_time_shot=['x', 'y']),
    ):
        path.write_text(json.dumps(ctx | dict(decisions=[d | bad])))
        with pytest.raises(ValueError, match='Invalid|Incompatible|Missing player'):
            read_review(path, result, b'f', None, 5)


def test_kick_in_and_missed_pass_use_registered_ball_only(tmp_path):
    from hashlib import sha256

    from aifootball.analytics.exchange import canonical

    identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    context = dict(match_id='m', camera=dict(id='venue', motion='ptz', calibration=None, homography=identity))
    job = tmp_path / 'job.json'
    job.write_text(json.dumps(dict(context=context)))
    meta = dict(context_hash=sha256(canonical(context)).hexdigest(), camera_profile_id='venue', source_sha256='v')
    result = SimpleNamespace(
        manifest=dict(match_id='m', run_id='r', source_video={'sha256': 'v'}, **meta),
        report={'pitch': {'length_m': 40, 'width_m': 20}},
        content_hash='package',
    )
    (tmp_path / 'meta.json').write_text(json.dumps(meta))
    pl.DataFrame(dict(ts=[1.0], track_id=[11], x_m=[1.0], y_m=[20.5], interpolated=[False])).write_parquet(
        tmp_path / 'state.parquet'
    )
    pl.DataFrame(dict(frame_id=[1], track_id=[11], x1=[0.0], x2=[2.0], y1=[12.0], y2=[21.0])).write_parquet(
        tmp_path / 'tracks.parquet'
    )
    pl.DataFrame(
        dict(frame_id=[1, 2], status=['ok', 'ok'], **{f'h{i}': [v, v] for i, v in enumerate(sum(identity, []))})
    ).write_parquet(tmp_path / 'registration.parquet')
    balls = pl.DataFrame(
        dict(
            ts=[1.0, 1.6],
            cls=['ball', 'ball'],
            frame_id=[1, 2],
            conf=[0.7, 0.8],
            x1=[0.0, 9.0],
            x2=[2.0, 11.0],
            y2=[20.05, 3.0],
        )
    )
    ball_path = tmp_path / 'detections.parquet'
    balls.write_parquet(ball_path)
    path = tmp_path / 'review.json'
    d = correction(success=False, recipient_id=None, contacts=dict(start=[11, 1000, 'ball'], end=['ball', 1600]))
    d.pop('measured')
    path.write_text(json.dumps(review_context(result, b'f', None, 5) | dict(decisions=[d])))

    def run():
        p = row('p')
        check([p], *read_review(path, result, b'f', None, 5, artifacts=tmp_path, job=job))
        return p

    p = run()
    assert p['start_xy'] == [1.0, 20.0] and p['end_xy'] == [10.0, 3.0]
    assert p['opponent_id'] is None and p['opponent_track_id'] is None and p['opponent_ms'] is None
    for bad in [balls.head(1), pl.concat([balls, balls.tail(1)])]:
        bad.write_parquet(ball_path)
        with pytest.raises(ValueError, match='ball endpoint'):
            run()
    job.write_text(json.dumps(dict(context=context | dict(match_id='other'))))
    with pytest.raises(ValueError, match='camera'):
        run()


def test_combined_projection_masks_aliases_and_refuses_duplicate_or_stale_replay():
    from scripts.watch_video import _check_pass_projection, _roster_decisions

    d = correction(remove=['repeat'])
    base = _roster_decisions([d], {RIVAL})
    assert base[0]['player_id'] is None and base[0]['recipient_id'] is None
    assert d['player_id'] == PARTNER
    p = row('p')
    check([p, row('repeat')], d)
    _check_pass_projection([p], [d])
    for events in ([p, p], [p, row('repeat')], [p | dict(success=False)], [p | dict(recipient_id=None)]):
        with pytest.raises(ValueError):
            _check_pass_projection(events, [d])


def _unresolved_chain():
    return [
        row('p'),
        row(
            'gain',
            'recovery',
            track_id=6,
            side='home',
            start_ms=1400,
            opponent_track_id=8,
            opponent_ms=1100,
            possession_id='new',
        ),
        row(
            'next',
            track_id=6,
            side='home',
            start_ms=2160,
            end_ms=3600,
            success=True,
            opponent_track_id=None,
            opponent_ms=None,
            recipient_track_id=7,
            possession_id='new',
        ),
    ]


def test_unresolved_kick_preserved_when_phantom_recovery_and_next_pass_are_removed():
    rows = _unresolved_chain()
    check(rows, dict(id='p', action='defer', remove=['next', 'gain']))
    assert rows[0] == row('p')
    assert [r['skip'] for r in rows] == [None, 'reviewed_no_change', 'reviewed_no_pass']


@pytest.mark.parametrize(
    'bad',
    [
        dict(shot_id='shot'),
        dict(track_id=7),
        dict(start_ms=3010),
        dict(possession_id='another'),
        dict(side='away'),
        dict(success=False),
    ],
)
def test_unresolved_kick_cannot_hide_a_different_pass(bad):
    rows = _unresolved_chain()
    rows[2].update(bad)
    with pytest.raises(ValueError):
        check(rows, dict(id='p', action='defer', remove=['gain', 'next']))
    assert not any(r['skip'] for r in rows)
    with pytest.raises(ValueError):
        check(_unresolved_chain(), dict(id='p', action='defer', remove=['next']))
