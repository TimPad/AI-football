"""Synthetic goalkeeper support with only the tracking and control inputs."""

import polars as pl
import pytest

from aifootball.analytics.fifth_player import support_events

KEEPER = (175, 100, 195)
HOME = (140, 180, 125)
AWAY = (100, 130, 110)


def match(*, right=True, keeper_kit=KEEPER, teammates=4, depth=2, owner=9, runs=((110, 9),)):
    """Ten seconds at the defended goal, then one-second attacks at 10 fps."""
    state, tracks, control = [], [], []

    def player(frame, track, x, y, kit, team='A', role='player'):
        key = dict(frame_id=frame, track_id=track)
        state.append(
            dict(**key, ts=frame / 10, x_m=x if right else 40 - x, y_m=y, team=team, role=role, interpolated=False)
        )
        tracks.append(
            dict(
                **key,
                in_pitch=True,
                conf=0.9,
                x1=50,
                x2=70,
                y1=20,
                y2=80,
                torso_l=kit[0],
                torso_a=kit[1],
                torso_b=kit[2],
            )
        )

    for frame in range(100):
        player(frame, 1, 1, 10, keeper_kit, role='goalkeeper')
        player(frame, 2, 12, 4, HOME)
        player(frame, 6, 27, 8, AWAY, team='B')

    for start, track in runs:
        for frame in range(start, start + 10):
            # The keeper gets a new track and an outfield role away from goal.
            player(frame, track, 20 + depth, 10, keeper_kit)
            for i in range(teammates):
                player(frame, 2 + i, 25, 4 + 4 * i, HOME)
            control.append(dict(frame_id=frame, ts=frame / 10, team='A', track_id=owner, period=1, interpolated=False))
    return dict(
        episodes=[dict(id='p1', side='home', period=1, start=10, end=12, keeper=None, keeper_track=None)],
        state=pl.DataFrame(state),
        tracks=pl.DataFrame(tracks),
        control=pl.DataFrame(control),
        meta=dict(length=40, width=20, fps=10, periods=[dict(span=[0, 30], stops=[])], replays=[]),
        side_map={'A': 'home', 'B': 'away'},
        rows=[
            dict(period=1, team='A', direction='right' if right else 'left'),
            dict(period=1, team='B', direction='left' if right else 'right'),
        ],
        frame_size=(400, 200),
    )


@pytest.mark.parametrize('right', [True, False])
def test_kit_recovers_touch_after_role_and_track_change(right):
    data = match(right=right, teammates=3)
    (signal,) = support_events(**data)
    assert (signal['method'], signal['side'], signal['track']) == ('kit_touch', 'home', 9)
    assert (signal['keeper'], signal['linked'], signal['touches']) == (11, 'p1', 10)
    assert data['episodes'][0]['keeper'] is None


def test_off_ball_support_links_to_largest_possession_overlap():
    data = match(owner=2)
    first = data['episodes'][0]
    data['episodes'].append(dict(first, id='p2', start=11.2))
    first['end'] = 11.1
    (signal,) = support_events(**data)
    assert (signal['method'], signal['linked'], signal['touches']) == ('kit_possession', 'p2', 0)


def test_existing_keeper_role_takes_priority_over_kit():
    data = match()
    data['episodes'][0].update(keeper=10.9, keeper_track=1)
    (signal,) = support_events(**data)
    assert (signal['method'], signal['linked'], signal['track'], signal['keeper']) == ('role', 'p1', 1, 10.9)


def test_duplicate_track_suppressed_but_later_attack_kept():
    data = match(runs=((110, 9), (130, 9), (220, 9)))
    data['episodes'] = []
    assert [s['keeper'] for s in support_events(**data)] == [11, 22]


def test_new_track_does_not_duplicate_same_possession():
    data = match(owner=2, runs=((110, 9), (190, 10)))
    data['episodes'][0]['end'] = 20
    (signal,) = support_events(**data)
    assert (signal['linked'], signal['track']) == ('p1', 9)


def test_formation_during_inferred_stoppage_only_flags_review():
    data = match(owner=2)
    data['episodes'] = []
    data['meta']['periods'][0]['stops'] = [[10, 13]]
    (signal,) = support_events(**data)
    assert (signal['method'], signal['linked'], signal['touches']) == ('formation_review', None, 0)
    assert data['episodes'] == []
    data['control'] = data['control'].head(4)
    assert support_events(**data) == []


@pytest.mark.parametrize(
    'options',
    [
        pytest.param(dict(keeper_kit=HOME), id='same-kit-as-teammates'),
        pytest.param(dict(keeper_kit=AWAY), id='same-kit-as-opponents'),
        pytest.param(dict(teammates=2), id='only-two-teammates'),
        pytest.param(dict(teammates=3, owner=2), id='off-ball-with-only-three-teammates'),
        pytest.param(dict(depth=0), id='on-halfway-line'),
        pytest.param(dict(depth=10), id='first-seen-too-deep'),
    ],
)
def test_ambiguous_kit_insufficient_teammates_or_bad_entry(options):
    assert support_events(**match(**options)) == []


def test_replay_excludes_even_a_clear_keeper_touch():
    data = match()
    data['meta']['replays'] = [[11.3, 11.6]]
    assert support_events(**data) == []


@pytest.mark.parametrize('source', ['state', 'control'])
def test_interpolated_samples_cannot_establish_support(source):
    data = match()
    data[source] = data[source].with_columns(interpolated=pl.col('track_id') == 9)
    assert support_events(**data) == []


@pytest.mark.parametrize(('team', 'period'), [('B', 1), ('A', 2)])
def test_control_must_belong_to_same_team_and_period(team, period):
    data = match()
    data['control'] = data['control'].with_columns(team=pl.lit(team), period=pl.lit(period))
    assert support_events(**data) == []


def test_referee_in_keepers_colors_is_not_support():
    data = match(owner=2)
    data['state'] = data['state'].with_columns(
        role=pl.when(pl.col('track_id') == 9).then(pl.lit('referee')).otherwise(pl.col('role'))
    )
    assert support_events(**data) == []


def test_restart_separates_same_runner_in_two_attacks():
    data = match(runs=((110, 9), (155, 9)))
    data['episodes'].append(dict(data['episodes'][0], id='p2', start=15, end=17))
    assert len(support_events(**data)) == 1
    data['meta']['periods'][0]['stops'] = [[12, 15]]
    assert [s['linked'] for s in support_events(**data)] == ['p1', 'p2']


def test_three_teammates_and_measured_touch_between_fragments():
    data = match(teammates=3)
    first = data['episodes'][0]
    first['end'] = 10.7
    assert not support_events(**data)
    data['episodes'].append(dict(first, id='p2', start=12.3, end=13))
    (signal,) = support_events(**data)
    assert signal['method'] == 'kit_touch' and signal['linked'] is None
    data['episodes'].append(dict(first, id='p3', side='away', start=11, end=11.9))
    assert not support_events(**data)


@pytest.mark.parametrize('tags', [dict(v4='restart'), dict(v9='image_pass', inferred=True)])
def test_restored_restart_does_not_hide_unconfirmed_formation(tags):
    data = match()
    data['episodes'][0].update(tags)
    data['control'] = data['control'].with_columns(
        team=pl.when(pl.col('frame_id') < 114).then(pl.lit('A')).otherwise(None)
    )
    (signal,) = support_events(**data)
    assert (signal['method'], signal['touches'], signal['linked']) == ('formation_review', 4, 'p1')
