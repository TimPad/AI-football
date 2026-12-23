"""Additional independent proposals, using only synthetic observations."""

import numpy as np
import polars as pl
import pytest

from aifootball.perception.switch_discovery import discover_switches
from aifootball.perception.teammate_switches import Switch, apply_splits


def scene(*, count=18, gap=0.5, change=True, jump=92, pair=False):
    rows = []
    pixels = []
    for track in range(1, 3 if pair else 2):
        for i in range(-18, count):
            side = track if i < 0 or not change else 3 - track
            x = 350 + (side - 1) * jump
            y = 300
            rows.append(
                dict(
                    track_id=track,
                    frame_id=100 + i + (round(gap * 25) if i >= 0 else 0),
                    ts=5 + i * 0.04 + (gap if i >= 0 else 0),
                    x1=x,
                    y1=y,
                    x2=x + 53,
                    y2=y + 132,
                    torso_l=120,
                    torso_a=128,
                    torso_b=128,
                    role='player',
                    in_pitch=True,
                    review_team='A',
                    conf=0.90,
                    segment_id=track,
                    review_track_id=track,
                    needs_review=False,
                    split_reason=None,
                )
            )
            p = np.full((32, 16, 3), [20, 40, 210] if side == 1 else [30, 200, 30], np.uint8)
            p[16:] = 20 if side == 1 else 215
            pixels.append(p)
    return pl.DataFrame(rows), np.array(pixels)


def test_discovery_after_loss_without_existing_peak():
    rows, px = scene()
    cuts = discover_switches(rows, px, [])
    assert [(c.track_id, c.frame_id) for c in cuts] == [(1, 112)]
    assert cuts == discover_switches(rows.reverse(), px[::-1], [])
    assert not discover_switches(rows, px, [Switch(1, 99, 'A', 'short_tail')])
    protected = apply_splits(rows, [Switch(1, 99, 'A', 'manual')])
    assert discover_switches(protected, px, []) == cuts
    assert apply_splits(protected, cuts).equals(protected)


def test_reciprocal_jump_after_simultaneous_loss_with_similar_jerseys():
    rows, px = scene(pair=True)
    px[:] = px[0]
    assert [(c.track_id, c.frame_id) for c in discover_switches(rows, px, [])] == [(1, 112), (2, 112)]


def test_pan_and_stable_appearance_are_not_switches():
    rows, px = scene(pair=True, change=False)
    offset = pl.when(pl.col('frame_id') > 99).then(142).otherwise(0)
    moved = rows.with_columns(x1=pl.col('x1') + offset, x2=pl.col('x2') + offset)
    assert not discover_switches(moved, px, [])
    with pytest.raises(ValueError):
        discover_switches(rows, px[:-1], [])
    with pytest.raises(ValueError):
        discover_switches(pl.concat([rows, rows]), np.vstack([px, px]), [])


def test_lone_last_observation_requires_a_neighbour():
    rows, px = scene(pair=True, gap=0, change=False)
    mask = (rows['track_id'] == 1) & (rows['frame_id'] == 100)
    shift = pl.when(pl.Series(mask)).then(92).otherwise(0)
    rows = rows.with_columns(x1=pl.col('x1') + shift, x2=pl.col('x2') + shift)
    keep = (rows['track_id'] == 2) | (rows['frame_id'] <= 100)
    cuts = discover_switches(rows.filter(keep), px[keep.to_numpy()], [])
    assert cuts == [Switch(1, 100, 'A', 'terminal_overlap')]
    assert not discover_switches(rows.head(19), px[:19], [])


def test_same_team_handoff_one_frame_apart():
    rows, px = scene(pair=True, gap=0)
    px[:] = px[0]
    extra = (pl.col('track_id') == 2) & (pl.col('frame_id') == 100)
    moved = rows.with_columns(
        x1=pl.when(extra).then(442).otherwise(pl.col('x1')), x2=pl.when(extra).then(495).otherwise(pl.col('x2'))
    )
    assert discover_switches(moved, px, []) == [
        Switch(1, 100, 'A', 'staggered_exchange'),
        Switch(2, 101, 'A', 'staggered_exchange'),
    ]


def test_short_diversion_is_atomic_and_does_not_override_a_prior_veto():
    rows, px = scene(pair=True, gap=0, change=False)
    low = (pl.col('track_id') == 1) & ~pl.col('frame_id').is_between(100, 102)
    rows = rows.with_columns(
        x1=pl.when(low).then(205).otherwise(350),
        x2=pl.when(low).then(312).otherwise(403),
        y1=pl.when(low).then(365).otherwise(300),
    )
    px[18:21] = px[-1]
    cuts = discover_switches(rows, px, [])
    assert cuts == [Switch(1, 100, 'A', 'brief_diversion'), Switch(1, 103, 'A', 'brief_diversion')]
    assert not discover_switches(rows, px, [Switch(1, 101, 'A', 'short_contact')])
    bad = rows.with_columns(ts=pl.lit(float('nan')))
    with pytest.raises(ValueError):
        discover_switches(bad, px, [])
