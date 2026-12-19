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
