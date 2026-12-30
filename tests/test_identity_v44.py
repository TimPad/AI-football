"""Goal-area exchanges made from synthetic detections, without a roster or video."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball.perception.association import Features
from aifootball.perception.keeper_repair import repair_keepers
from aifootball.perception.kit_samples import SHAPE
from test_identity_v38 import frame, segment
from test_identity_v43 import reg


@pytest.fixture
def court(venue):
    return replace(venue, frame_width=400, frame_height=200)


def part(tid, start, stop, x, team='A'):
    rows = segment(tid, start, stop)
    for r in rows:
        r.update(
            team=team, role='goalkeeper' if tid == 1 else 'player', foot_x=float(x), x1=float(x - 10), x2=float(x + 10)
        )
    return rows


def appearance(rows, person):
    vectors = Features(np.eye(int(person.max() + 1), dtype=np.float32)[person], np.arange(len(rows)))
    kit = np.zeros((len(rows), *SHAPE), np.float32)
    kit[:, 0, :, 2] = person[:, None] * 50
    return vectors, kit


def pair(team='A'):
    rows = frame(part(1, 0, 24, 44), part(1, 32, 64, 52), part(2, 0, 32, 52, team), part(2, 32, 64, 44, team))
    t = rows['frame_id'].to_numpy()
    k = rows['track_id'].to_numpy()
    actual = np.where(t < 32, k, 3 - k)
    return rows, actual, *appearance(rows, actual)


def assert_intact(before, after):
    cols = [k for k in before.columns if k not in ('fragment_id', 'track_id', 'team', 'role', 'split_reason')]
    assert before.sort('_sample').select(cols).equals(after.sort('_sample').select(cols))
    assert not after.select('frame_id', 'track_id').is_duplicated().any()
    assert after.select('track_id', 'role', 'team').unique().height == after['track_id'].n_unique()
    assert after.select('fragment_id', 'raw_track_id', 'track_id').unique().height == after['fragment_id'].n_unique()


def test_exchanges_only_the_exit_and_preserves_input_order_map(court):
    rows, actual, f, kit = pair()
    out, log = repair_keepers(rows, court, f, kit, reg(), [])
    assert_intact(rows, out)
    assert np.array_equal(out.sort('_sample')['track_id'], actual)
    assert set(out.filter(pl.col('role') == 'goalkeeper')['track_id']) == {1}
    again, events = repair_keepers(rows.reverse(), court, f, kit, reg().reverse(), [])
    assert again.equals(out) and events == log
    accepted = [e for e in log if e['reason'] == 'accepted']
    assert len(accepted) == 1 and len(accepted[0]['edges']) == 2
    json.dumps(log, allow_nan=False)


def test_suppressed_duplicates_leave_holes_in_both_feature_banks(court):
    rows, _, features, kit = pair()
    expected, evidence = repair_keepers(rows, court, features, kit, reg(), [])
    # Keep every second observation as if an earlier stage dropped duplicates.
    # Reading either bank by compacted row number would pick missing samples.
    keep = np.arange(1, 2 * len(rows), 2)
    index = np.full(2 * len(rows), -1)
    index[keep] = features.index
    full_kit = np.zeros((2 * len(rows), *SHAPE), dtype=kit.dtype)
    full_kit[keep] = kit
    subset = rows.with_columns(_sample=pl.col('_sample') * 2 + 1).reverse()
    out, journal = repair_keepers(subset, court, replace(features, index=index), full_kit, reg(), [])
    assert_intact(subset, out)
    assert out.drop('_sample').equals(expected.drop('_sample'))
    assert journal == evidence
    assert any(e['reason'] == 'accepted' for e in journal)


@pytest.mark.parametrize(
    'bad', ['team', 'unknown', 'bench', 'edit', 'missing', 'gaps', 'visual', 'weak', 'clean', 'speed', 'separate']
)
def test_suppresses_untrusted_exchanges(court, bad):
    rows, _, f, kit = pair('B' if bad == 'team' else None if bad == 'unknown' else 'A')
    camera = reg()
    locked = []
    if bad == 'bench':
        court = replace(court, bench=(3, 7, 10))
    elif bad == 'edit':
        camera = reg(shift=120)
        camera = camera.with_columns(
            pl.when(pl.col('frame_id') == 28).then(pl.lit('weak')).otherwise(pl.col('status')).alias('status')
        )
    elif bad == 'missing':
        f = Features(f.vectors, np.full(len(rows), -1))
    elif bad == 'gaps':
        court = replace(court, max_gap_s=0.12)
    elif bad == 'visual':
        locked = [dict(reason='label_conflict', root=11, tracks=[11, 2], edges=[])]
    elif bad == 'weak':
        kit[:] = 0
    elif bad == 'clean':
        rows = rows.with_columns(visibility=pl.lit('occluded'))
    elif bad == 'speed':
        rows = rows.with_columns(foot_x=pl.when(pl.col('frame_id') >= 32).then(220.0).otherwise(pl.col('foot_x')))
    elif bad == 'separate':
        rows = rows.with_columns(**{k: pl.col(k) + 100 * (pl.col('track_id') == 2) for k in ('x1', 'x2')})
    out, log = repair_keepers(rows, court, f, kit, camera, locked)
    assert out.equals(rows)
    assert not any(e['reason'] == 'accepted' for e in log)


def crowd(with_duplicate):
    # Three entrants. The field player's last frames are interleaved
    # with the first detections mistakenly given to the keeper.
    data = [
        part(1, 0, 21, 42),
        part(1, 21, 22, 60),
        part(1, 25, 61, 60),
        part(2, 0, 18, 49),
        part(2, 24, 61, 42),
        part(3, 0, 20, 60),
    ]
    if with_duplicate:
        data.extend([part(3, 22, 25, 60), part(3, 33, 34, 42), part(4, 0, 19, 42), part(4, 26, 61, 49)])
    else:
        data.append(part(3, 26, 61, 49))
    rows = frame(*data)
    t, k = rows['frame_id'].to_numpy(), rows['track_id'].to_numpy()
    keep = (k == 4) & (t < 21) | (k == 3) & (t == 33) & with_duplicate
    occlusion = keep | ((t >= 19) & (t <= 25))
    rows = rows.with_columns(visibility=pl.Series(np.where(occlusion, 'occluded', 'clean')))
    person = np.where(t <= 20, k, np.where(k == 1, 3, np.where(k == 2, 1, 2)))
    if with_duplicate:
        person[(k == 3) & (t < 25)] = 3
        person[keep] = 4
    f, kit = appearance(rows, person)
    # Corrupted descriptors inside the contact must never vote.
    kit[occlusion] = 125
    f.vectors[occlusion] = 0
    return rows, person, f, kit


@pytest.mark.parametrize('duplicate', [False, True])
def test_three_player_rotation_including_interleaved_detections(court, duplicate):
    rows, actual, f, kit = crowd(duplicate)
    out, log = repair_keepers(rows, court, f, kit, reg(), [])
    assert_intact(rows, out)
    assert np.array_equal(out.sort('_sample')['track_id'], actual)
    event = next(e for e in log if e['reason'] == 'accepted')
    assert event['mode'] == 'crowd' and event['jump_m'] > 1.5
    assert len(event['edges']) == (6 if duplicate else 3)
    assert all(0 < e['gap_s'] <= court.max_gap_s for e in event['edges'])
    if duplicate:
        assert event['residual_frames'] == [33]


@pytest.mark.parametrize('bad', ['missing_leg', 'overlap', 'real_player', 'bench', 'camera'])
def test_whole_rotation_rejected_when_one_exit_cannot_be_proven(court, bad):
    rows, _, f, kit = crowd(True)
    k = rows['track_id'].to_numpy()
    camera = reg()
    if bad == 'missing_leg':
        f.index[k == 2] = -1
    elif bad == 'overlap':
        rows = rows.with_columns(
            frame_id=pl.when((pl.col('track_id') == 3) & (pl.col('frame_id') == 22))
            .then(21)
            .otherwise(pl.col('frame_id'))
        )
    elif bad == 'real_player':
        rows = rows.with_columns(
            visibility=pl.when(pl.col('track_id') == 4).then(pl.lit('clean')).otherwise(pl.col('visibility'))
        )
    elif bad == 'bench':
        court = replace(court, bench=(4.8, 5.0, 10))
    elif bad == 'camera':
        camera = reg(weak=[23])
    out, log = repair_keepers(rows, court, f, kit, camera, [])
    assert not any(e['reason'] == 'accepted' for e in log)
    assert out.sort('_sample').equals(rows.sort('_sample'))


def test_reclaim_short_raw_prefix_and_refuse_composite_prior(court):
    rows = frame(
        part(3, 0, 10, 52),
        part(2, 10, 24, 52, 'B'),
        part(1, 6, 16, 44),
        part(1, 24, 135, 52),
        part(2, 24, 135, 44, 'B'),
    )
    rows = rows.with_columns(raw_track_id=pl.when(pl.col('track_id') == 3).then(2).otherwise(pl.col('track_id')))
    t, k = rows['frame_id'].to_numpy(), rows['track_id'].to_numpy()
    person = np.where(t >= 24, k, np.where(k == 1, 2, 1))
    f, kit = appearance(rows, person)
    out, events = repair_keepers(rows, court, f, kit, reg(), [])
    assert_intact(rows, out)
    assert np.array_equal(out.sort('_sample')['track_id'], person)
    assert any(e['mode'] == 'raw_prefix' and e['reason'] == 'accepted' for e in events)
    bad = rows.with_columns(fragment_id=pl.when(pl.col('frame_id') < 4).then(7).otherwise(pl.col('fragment_id')))
    assert repair_keepers(bad, court, f, kit, reg(), [])[0].equals(bad)


@pytest.mark.parametrize('independent', [True, False])
def test_automatic_team_conflict_requires_independent_simultaneous_teammates(court, independent):
    rows = frame(
        part(1, 0, 40, 44, 'B'),
        part(1, 50, 100, 52, 'B'),
        part(2, 0, 40, 52),
        part(2, 50, 100, 44),
        part(3, 0, 95, 160),
        part(4, 0, 95, 220),
        part(5, 0, 95, 260, 'B'),
        part(6, 0, 95, 300, 'B'),
    )
    t, k = rows['frame_id'].to_numpy(), rows['track_id'].to_numpy()
    if not independent:
        rows = rows.with_columns(raw_track_id=pl.when(pl.col('track_id') == 4).then(3).otherwise(pl.col('track_id')))
    person = np.where((t >= 50) & (k <= 2), 3 - k, k)
    f, kit = appearance(rows, person)
    kit[:, 0, :, 2] = np.select([person == 1, person == 2, person < 5], [90, 100, 95], default=170)[:, None]
    out, log = repair_keepers(rows, court, f, kit, reg(), [])
    assert_intact(rows, out)
    if independent:
        assert any(e['mode'] == 'field_pair' and e['reason'] == 'accepted' for e in log)
        assert np.array_equal(out.sort('_sample')['track_id'], person)
        assert set(out.filter(pl.col('track_id') == 1)['team']) == {'A'}
        assert set(out['role']) == {'player'}
    else:
        assert out.equals(rows)
