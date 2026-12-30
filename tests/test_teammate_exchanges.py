"""Simulated crossings among identically labelled field tracks."""

import json

import numpy as np
import polars as pl
import pytest

from aifootball.perception.teammate_exchanges import teammate_candidates
from test_identity_v44 import appearance


def _scene(*, swap=True, gap=False, depth=20, pan=0, zoom=1, team='A', role='player', keep_features=False):
    data = []
    person = []
    for frame in range(75):
        t = (frame - 37) / 25
        for actor in (0, 1):
            track = 1 - actor if swap and frame >= 37 else actor
            if gap and track == 1 and 33 <= frame < 37:
                continue
            x = 450 + pan * t + (1 - 2 * actor) * t * 75 * zoom
            y = 300 + actor * depth * zoom
            data.append(
                dict(
                    track_id=track,
                    frame_id=frame,
                    ts=frame / 25,
                    team='A' if track == 0 else team,
                    role='player' if track == 0 else role,
                    x1=x - 24 * zoom,
                    x2=x + 24 * zoom,
                    y1=y - 100 * zoom,
                    y2=y,
                    visibility='occluded' if abs(t) < 0.25 else 'clean',
                    in_pitch=True,
                )
            )
            person.append(track if keep_features else actor)
    rows = pl.DataFrame(data).with_row_index('_sample')
    return rows, *appearance(rows, np.array(person))


@pytest.mark.parametrize('pan,zoom', [(0, 1), (250, 0.65), (-70, 1.3)])
def test_relative_motion_finds_one_cut_and_is_order_independent(pan, zoom):
    rows, f, k = _scene(pan=pan, zoom=zoom)
    events = list(teammate_candidates(rows, f, k))
    assert len(events) == 1
    e = events[0]
    assert (e['first'], e['second'], e['frame']) == (0, 1, 37)
    assert e['evidence']['reid_gain'] > 0 and e['evidence']['kit_gain'] > 0
    assert list(teammate_candidates(rows.reverse(), f, k)) == events
    assert events == json.loads(json.dumps(events, allow_nan=False))
    fixed = rows.with_columns(
        track_id=pl.when(pl.col('frame_id') >= 37).then(1 - pl.col('track_id')).otherwise('track_id')
    )
    assert not list(teammate_candidates(fixed, f, k))


@pytest.mark.parametrize(
    'kwargs',
    [
        dict(swap=False),
        dict(team='B'),
        dict(team=None),
        dict(role='goalkeeper'),
        dict(keep_features=True),
        dict(depth=0),
        dict(depth=60),
    ],
)
def test_no_exchange_when_a_turn_or_near_miss_is_equally_plausible(kwargs):
    assert not list(teammate_candidates(*_scene(**kwargs)))


def test_one_missing_box_without_vertical_reversal_needs_clean_appearance():
    rows, f, k = _scene(gap=True, depth=0)
    events = list(teammate_candidates(rows, f, k))
    assert [q['frame'] for q in events] == [37]
    assert events[0]['evidence']['skipped']
    dirty = rows.with_columns(visibility=pl.lit('occluded'))
    assert not list(teammate_candidates(dirty, f, k))
    assert not list(teammate_candidates(rows, None, k))
    assert not list(teammate_candidates(rows, f, None))
    assert not list(teammate_candidates(rows, f, np.zeros_like(k)))


def test_gap_can_start_on_missing_track_and_does_not_consume_occluded_samples():
    rows, f, k = _scene()
    # The second path disappears just after the exchange. Its image
    # descriptors and those of the merged box cannot vote for either ID.
    rows = rows.filter(~((pl.col('track_id') == 1) & pl.col('frame_id').is_between(37, 40)))
    dirty = rows.filter(pl.col('visibility') == 'occluded')['_sample'].to_numpy()
    before = list(teammate_candidates(rows, f, k))
    assert [q['frame'] for q in before] == [37]
    f.vectors[dirty] = np.nan
    k[dirty] = np.nan
    assert list(teammate_candidates(rows, f, k)) == before


def test_a_strong_kit_veto_survives_missing_reid():
    rows, f, k = _scene(keep_features=True)
    f.index.fill(-1)
    assert not list(teammate_candidates(rows, f, k))
    matches = list(teammate_candidates(rows, f, np.zeros_like(k)))
    assert [q['frame'] for q in matches] == [37]
    assert matches[0]['evidence']['reid_gain'] is None


def test_gap_before_reversal_cannot_move_the_switch_to_the_wrong_side():
    rows, f, kit = _scene()
    f.index.fill(-1)
    rows = rows.filter(~((pl.col('track_id') == 1) & pl.col('frame_id').is_between(34, 35)))
    shift = pl.when((pl.col('track_id') == 0) & (pl.col('frame_id') == 33)).then(-45).otherwise(0)
    rows = rows.with_columns(y1=pl.col('y1') + shift, y2=pl.col('y2') + shift)
    assert [q['frame'] for q in teammate_candidates(rows, f, np.zeros_like(kit))] == [37]
