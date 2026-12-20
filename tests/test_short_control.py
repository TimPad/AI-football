from copy import deepcopy

import polars as pl
import pytest

from aifootball.analytics.short_control import recover_short


def example(keeper=False):
    side_map = {'A': 'home', 'B': 'away'}
    period = dict(span=[0, 5], stops=[[1, 4]])
    meta = dict(fps=20, length=40, width=20, replays=[])
    samples, tracks = [], []
    for i in range(13):
        obs = dict(
            frame_id=i,
            ts=1 + i / 20,
            x_m=2.0 if keeper else 15 + i / 5,
            y_m=10.0,
            team='A',
            track_id=2,
            interpolated=False,
        )
        samples.append(obs)
        tracks.append(
            dict(obs, x_m=obs['x_m'] - 0.4, role='goalkeeper' if keeper else 'player', speed=0.1 if keeper else 4.0)
        )
    actions = [dict(kind='recovery', side='home', direction='right', start_ms=1000)]
    if keeper:
        actions = [
            dict(kind='shot', side='away', direction='left', start_ms=800),
            dict(kind='save', side='home', direction='right', start_ms=1050),
        ]
    return dict(
        episodes=[],
        samples=samples,
        meta=meta,
        number=1,
        period=period,
        side_map=side_map,
        actions=actions,
        state=pl.DataFrame(tracks),
    )


def test_restore_short_contact_without_mutation():
    args = example()
    args['episodes'].append(dict(id='1-0010', start=0.95, end=1.65, side='home', contact_reason='short_contact'))
    before = deepcopy(args['episodes'])
    assert recover_short(**args) == [
        dict(start=1.0, end=1.6, side='home', method='regain', reason='recovery_carry', source='1-0010')
    ]
    assert args['episodes'] == before


def test_recover_inside_estimated_stop_after_opponent_not_uncontested_run():
    args = example()
    args['actions'] = []
    assert not recover_short(**args)
    args['samples'][:0] = [
        dict(args['samples'][0], ts=i / 20, team='B', track_id=3, frame_id=i + 100) for i in range(13, 20)
    ]
    (row,) = recover_short(**args)
    assert row['method'] == 'regain' and 'source' not in row


@pytest.mark.parametrize('reason', ['', 'keeper_conflict'])
def test_respect_existing_sequence_and_unknown_keeper(reason):
    args = example()
    args['episodes'].append(dict(id='1-0003', start=1.5, end=2.0, side='away', contact_reason=reason))
    assert not recover_short(**args)


def test_require_visible_ball_and_carrier_motion():
    args = example()
    args['state'] = args['state'].with_columns(x_m=pl.lit(15.0))
    assert not recover_short(**args)
    args = example()
    args['state'] = args['state'].with_columns(interpolated=pl.lit(True))
    assert not recover_short(**args)
    args = example()
    for row in args['samples'][3:]:
        row['interpolated'] = True
    assert not recover_short(**args)


def test_catch_at_own_goal_only_and_no_replay():
    args = example(keeper=True)
    (row,) = recover_short(**args)
    assert row['method'] == 'save' and row['side'] == 'home'
    args['actions'][-1]['direction'] = 'left'
    assert not recover_short(**args)
    args = example(keeper=True)
    args['meta']['replays'] = [[1.4, 2.0]]
    assert not recover_short(**args)


def test_ball_crossing_keeper_is_not_a_catch():
    args = example(keeper=True)
    for i, r in enumerate(args['samples']):
        r['y_m'] = 7 + i * 0.5
    assert not recover_short(**args)


def test_keeper_proximity_without_shot_or_save_does_not_count():
    args = example(keeper=True)
    args['actions'] = [dict(kind='pass', side='home', direction='right', start_ms=900)]
    assert not recover_short(**args)
