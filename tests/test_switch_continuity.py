"""Synthetic fixtures for geometric continuity, with no roster or video inputs."""

import polars as pl
import pytest

from aifootball.perception.switch_continuity import refine_continuity
from aifootball.perception.teammate_switches import Switch, apply_splits


def sample(track, frame, x, width=44, y=100, h=100, conf=0.9, role='player'):
    return dict(
        track_id=track,
        frame_id=frame,
        ts=frame / 25,
        x1=x - width / 2,
        y1=y,
        x2=x + width / 2,
        y2=y + h,
        role=role,
        conf=conf,
        in_pitch=True,
        review_team='A',
        review_track_id=track,
        segment_id=track,
        needs_review=False,
        split_reason=None,
    )


def test_partial_track_bridges_a_gap_only_if_both_ends_line_up():
    person = [sample(1, t, 200 + 5 * t) for t in range(18) if not 5 <= t <= 11]
    bridge = [sample(2, t, 200 + 5 * t, role='unknown') for t in range(4, 12)]
    gap = Switch(1, 12, 'A', 'occlusion_gap')
    result, _, removed = refine_continuity(pl.DataFrame(person + bridge), [gap], [gap])
    assert not result and removed == [Switch(1, 12, 'A', 'bridged_gap')]
    for bad in [bridge[:-3], bridge[:-1] + [sample(2, 11, 190)], bridge[:2] + bridge[6:]]:
        assert refine_continuity(pl.DataFrame(person + bad), [gap], [gap])[0] == [gap]


def test_crossing_requires_a_distinct_neighbour_and_reappearance():
    main = [sample(1, t, 164 + 6 * t, 19 if 9 <= t < 13 else 44) for t in range(28) if not 5 <= t < 9]
    other = [sample(2, t, 200) for t in range(28)]
    gap = Switch(1, 9, 'A', 'occlusion_gap')
    _, _, removed = refine_continuity(pl.DataFrame(main + other), [gap], [gap])
    assert removed == [Switch(1, 9, 'A', 'passing_behind')]
    assert refine_continuity(pl.DataFrame(main + other[:5]), [gap], [gap])[0] == [gap]


def test_outward_exit_is_directional_and_requires_clipping():
    gap = Switch(1, 11, 'A', 'occlusion_gap')
    for mirror in (False, True):

        def rows(touch, mirror=mirror):
            return pl.DataFrame(
                [
                    sample(1, t, x if mirror else 1920 - x)
                    for t, x in enumerate([110, 95, 84, 66, 54, 0, 0, 0, 0, 0, 0, 29, 25, touch, touch])
                    if x
                ]
            )

        assert refine_continuity(rows(22), [gap], [gap])[2] == [Switch(1, 11, 'A', 'outward_exit')]
        assert refine_continuity(rows(28), [gap], [gap])[0] == [gap]


def test_partial_body_and_atomic_return():
    rows = pl.DataFrame(
        [sample(1, t, 200, h=70 if t < 6 else 110, conf=0.45) for t in range(10)]
        + [sample(2, t, 202) for t in range(6, 10)]
    )
    cut = Switch(1, 6, 'A', 'short_contact')
    assert refine_continuity(rows, [cut], [])[2] == [Switch(1, 6, 'A', 'partial_body')]
    pair = [cut, Switch(1, 8, 'A', 'short_return')]
    assert refine_continuity(rows, pair, [])[0] == pair
    with pytest.raises(ValueError, match='Unpaired'):
        refine_continuity(rows, pair[1:], [])


def test_copied_tail_requires_two_continuing_boxes_and_respects_prior_veto():
    rows = pl.DataFrame(
        [sample(1, t, 240 if t >= 7 else 200) for t in range(10)]
        + [sample(2, t, 200) for t in range(12)]
        + [sample(3, t, 240) for t in range(12)]
    )
    cut = Switch(1, 7, 'A', 'copied_tail')
    assert refine_continuity(rows.reverse(), [], []) == ([cut], [cut], [])
    assert not refine_continuity(rows.filter(pl.col('frame_id') < 10), [], [])[0]
    assert not refine_continuity(rows, [], [Switch(1, 6, 'A', 'short_tail')])[0]
    with pytest.raises(ValueError, match='Duplicate'):
        refine_continuity(rows, [cut, cut], [])


def test_shared_box_splits_at_separation_without_overwriting_manual_review():
    main = [sample(1, t, 200 if t < 8 else (222 if t < 13 else 252), 80 if 8 <= t < 13 else 40) for t in range(24)]
    other = [sample(2, t, 200) for t in range(24) if not 8 <= t < 16]
    rows = pl.DataFrame(main + other)
    cut = Switch(1, 13, 'A', 'separated_pair')
    assert refine_continuity(rows, [], [])[0] == [cut]
    protected = apply_splits(rows, [Switch(1, 14, 'A', 'manual')])
    assert apply_splits(protected, refine_continuity(protected, [], [])[0]).equals(protected)
    assert not refine_continuity(pl.DataFrame(main + other[:8]), [], [])[0]
    assert not refine_continuity(pl.DataFrame(main[:13] + [sample(1, t, 200) for t in range(13, 24)] + other), [], [])[
        0
    ]
