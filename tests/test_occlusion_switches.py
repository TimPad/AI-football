"""Synthetic crossings and occluded tails. No video or organizer state required."""

import numpy as np
import polars as pl
import pytest

from aifootball.perception.occlusion_switches import find_occlusions
from aifootball.perception.teammate_switches import apply_splits


def scene(*, swap=True, shared_jersey=True, gap=False):
    data = []
    patches = []
    for track in (1, 2):
        for frame in range(75):
            if gap and track == 1 and frame >= 35 and frame not in (43, 44, 45):
                continue
            person = 3 - track if frame >= 38 and swap else track
            # One player moves left and the other moves right.
            x = 300 + (1 if person == 1 else -1) * 3 * (frame - 38)
            data.append(
                dict(
                    track_id=track,
                    frame_id=frame,
                    ts=frame / 25,
                    x1=x,
                    y1=80,
                    x2=x + 45,
                    y2=194,
                    conf=0.9,
                    torso_l=person * 100,
                    torso_a=128,
                    torso_b=128,
                    role='player',
                    in_pitch=True,
                    review_team='A',
                    review_track_id=track + 10,
                    segment_id=track,
                    needs_review=False,
                    split_reason=None,
                )
            )
            patch = np.zeros((32, 16, 3), np.uint8)
            patch[:] = [20, 20, 20] if person == 1 else [220, 220, 220]
            if shared_jersey:
                patch[5:15] = [10, 180, 10]
            patches.append(patch)
    return pl.DataFrame(data), np.array(patches)


def test_two_shorts_exchange_and_order_independence():
    rows, pixels = scene()
    cuts = find_occlusions(rows, pixels)
    assert [(c.track_id, c.reason) for c in cuts] == [(1, 'motion_exchange'), (2, 'motion_exchange')]
    assert all(abs(c.frame_id - 38) <= 2 for c in cuts)
    assert cuts == find_occlusions(rows.reverse(), pixels[::-1])
    revised = apply_splits(rows, cuts)
    assert revised['segment_id'].n_unique() == 4
    assert revised['needs_review'].all()
    assert apply_splits(revised, cuts).equals(revised)


def test_pass_by_and_occlusion_with_return_are_not_switches():
    rows, pixels = scene(swap=False)
    assert not find_occlusions(rows, pixels)
    pixels[35:42] = pixels[-1]
    assert not find_occlusions(rows, pixels)
    rows, pixels = scene()
    pixels[:] = pixels[0]
    assert not find_occlusions(rows, pixels)


def test_short_tail_and_preexisting_manual_cut():
    rows, pixels = scene(gap=True, shared_jersey=False)
    cuts = find_occlusions(rows, pixels)
    assert any(c.track_id == 1 and c.frame_id == 43 for c in cuts)
    mask = (pl.col('track_id') == 1) & (pl.col('frame_id') >= 43)
    protected = rows.with_columns(
        segment_id=pl.when(mask).then(4).otherwise(pl.col('segment_id')),
        split_reason=pl.when(mask & (pl.col('frame_id') == 43)).then(pl.lit('manual')).otherwise(None),
    )
    assert find_occlusions(protected, pixels) == cuts
    assert (
        apply_splits(protected, cuts).filter(pl.col('track_id') == 1).equals(protected.filter(pl.col('track_id') == 1))
    )


def test_invalid_observations():
    rows, pixels = scene()
    with pytest.raises(ValueError):
        find_occlusions(rows, pixels[:-1])
    with pytest.raises(ValueError):
        find_occlusions(pl.concat([rows, rows.head(1)]), np.concatenate([pixels, pixels[:1]]))


def test_return_requires_a_second_physical_break():
    rows, pixels = scene(swap=False, shared_jersey=False)
    first = pl.col('track_id') == 1
    diverted = first & pl.col('frame_id').is_between(37, 43)
    # The tracker loses the player, recovers him briefly and then ends this track.
    skip = first & (pl.col('frame_id').is_between(44, 51) | (pl.col('frame_id') >= 56))
    shift = pl.when(diverted).then(-55).otherwise(0)
    pixels[37:44] = pixels[-1]
    rows = rows.with_columns(
        x1=pl.col('x1') + shift,
        x2=pl.col('x2') + shift,
        torso_l=pl.when(diverted).then(200).otherwise(pl.col('torso_l')),
    )
    keep = rows.select(~skip).to_series().to_numpy()
    cuts = find_occlusions(rows.filter(keep), pixels[keep])
    assert [(c.track_id, c.frame_id, c.reason) for c in cuts] == [(1, 37, 'short_contact'), (1, 52, 'short_return')]


def test_offline_review_cli_preserves_input_and_refuses_overwrite(tmp_path, monkeypatch):
    import hashlib
    import json

    from scripts import refine_teammates as cli

    rows, pixels = scene()
    tracks = tmp_path / 'tracks.parquet'
    rows.reverse().write_parquet(tracks)
    video = tmp_path / 'recording'
    video.write_bytes(b'synthetic')
    meta = tmp_path / 'meta.json'
    meta.write_text(
        json.dumps(
            dict(
                target_fps=25,
                source_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                frame_width=1920,
                frame_height=1080,
            )
        )
    )

    def fake_patches(source, selected):
        assert source == video and selected['ts'].is_sorted()
        return pixels[::-1]

    monkeypatch.setattr(cli, 'read_patches', fake_patches)
    output = tmp_path / 'proposal'
    args = tracks, video, meta, None, None, output
    stats = cli.run(*args, occlusions_only=True)
    assert stats['added'] == 2
    assert stats['withheld'] == 0
    assert json.loads((output / 'withheld.json').read_text()) == []
    assert len(json.loads((output / 'proposals.json').read_text())) == 2
    assert pl.read_parquet(tracks).equals(rows.reverse())
    with pytest.raises(FileExistsError):
        cli.run(*args, occlusions_only=True)
    delayed = tmp_path / 'delayed'
    assert cli.run(*args[:-1], delayed, occlusions_only=True, deferred=True) == stats
    assert len(json.loads((delayed / 'decisions.json').read_text())) == 2
    discovery = tmp_path / 'discovery'
    assert cli.run(*args[:-1], discovery, occlusions_only=True, deferred=True, discover=True) == stats
    assert json.loads((discovery / 'discovered.json').read_text()) == []
    final = tmp_path / 'continuity'
    assert cli.run(*args[:-1], final, occlusions_only=True, deferred=True, discover=True, continuity=True) == stats
    assert json.loads((final / 'continuity.json').read_text()) == {'added': [], 'withdrawn': []}
    context = tmp_path / 'context'
    assert (
        cli.run(*args[:-1], context, occlusions_only=True, deferred=True, discover=True, continuity=True, context=True)
        == stats
    )
    audit = json.loads((context / 'context.json').read_text())
    assert len(audit['accepted']) == 2 and not audit['uncertain']
    with pytest.raises(ValueError, match='continuity'):
        cli.run(*args, context=True)
    with pytest.raises(ValueError, match='discover'):
        cli.run(*args, occlusions_only=True, deferred=True, continuity=True)
    with pytest.raises(ValueError, match='deferred'):
        cli.run(*args, occlusions_only=True, discover=True)
    with pytest.raises(ValueError, match='occlusions-only'):
        cli.run(*args, deferred=True)
    video.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='does not match'):
        cli.run(*args, occlusions_only=True)


def test_same_jersey_survives_zoom_and_truncation():
    from aifootball.perception.occlusion_checks import contact_rejection

    # A red shirt stays in place, the rest of the box is filled with an opponent.
    before = np.zeros((10, 32, 16, 3), np.uint8)
    before[:, 4:14] = [10, 20, 190]
    after = before.copy()
    after[:, 14:] = [30, 165, 10]
    boxes = np.tile([50, 10, 110, 160], (20, 1)).astype(float)
    boxes[10:, 3] = 92
    assert contact_rejection(before, after, boxes[:10], boxes[10:], 0.49) == 'anchored_crop'
    # When the lower kit changes and both players are visible, equal shirts
    # alone must not veto an exchange.
    boxes[10:, 3] = 160
    boxes[10:, [0, 2]] += 42
    assert contact_rejection(before, after, boxes[:10], boxes[10:], 0.82) is None


def test_identical_colours_and_changing_background():
    from aifootball.perception.occlusion_checks import contact_rejection

    a = np.full((14, 32, 16, 3), 25, np.uint8)
    a[:, 4:14, 3:-3] = [15, 150, 30]
    b = a.copy()
    b[:, :, :2] = [150, 0, 10]
    b[:, :, 14:] = [160, 0, 20]
    boxes = np.tile([10, 10, 70, 160], (14, 1))
    assert contact_rejection(a, b, boxes, boxes + 35, 0.82) == 'kit_continuity'


def test_unresolved_short_tail_does_not_replace_a_clear_change():
    from aifootball.perception.occlusion_checks import contact_rejection

    a = np.zeros((10, 32, 16, 3), np.uint8)
    a[:, 4:14] = [240, 50, 20]
    b = np.full((2, 32, 16, 3), 120, np.uint8)
    old = np.tile([0, 5, 50, 155], (10, 1))
    new = np.tile([50, 5, 150, 155], (2, 1))
    assert contact_rejection(a, b, old, new, 0.42) == 'blurred_edge'
    b[:, 4:14] = [10, 20, 240]
    b[:, ::3] = 5
    assert contact_rejection(a, b, old, new, 0.36) == 'merged_edge'
    assert contact_rejection(a, b, old, new, 0.89) is None


def test_weak_blurred_tail_is_auditable_and_does_not_move_to_adjacent_frame():
    from aifootball.perception.occlusion_switches import review_occlusions

    rows, pixels = scene(gap=True, shared_jersey=False)
    tail = (pl.col('track_id') == 1) & (pl.col('frame_id') >= 43)
    rows = rows.with_columns(conf=pl.when(tail).then(0.53).otherwise(0.91))
    decisions = review_occlusions(rows, pixels)
    assert decisions == review_occlusions(rows.reverse(), pixels[::-1])
    accepted, rejected = decisions
    assert not accepted
    assert [(c.track_id, c.frame_id, c.reason) for c in rejected] == [(1, 43, 'blurred_edge')]
    assert apply_splits(rows, accepted).equals(rows)


def test_close_teammate_covering_the_whole_player():
    from aifootball.perception.occlusion_checks import contact_rejection

    patch = np.full((12, 32, 16, 3), 15, np.uint8)
    patch[:, 4:14] = [20, 200, 30]
    old = np.tile([60, 53, 105, 142], (12, 1))
    new = np.tile([45, 20, 130, 180], (3, 1))
    assert contact_rejection(patch, patch[:3], old, new, 0.63) is None
    assert contact_rejection(patch, patch[:3], old, new, 0.39) == 'merged_edge'


def test_distant_reacquisition_has_no_shared_silhouette():
    from aifootball.perception.occlusion_checks import contact_rejection

    old = np.tile([20, 50, 100, 160], (14, 1))
    new = np.tile([310, 50, 364, 160], (2, 1))
    red = np.tile(np.array([20, 40, 255], np.uint8), (14, 32, 16, 1))
    blue = red[:2, :, :, ::-1].copy()
    blue[:, ::3] = 15
    assert contact_rejection(red, blue, old, new, 0.40) is None


def test_delayed_exchange_and_direct_continuation():
    from aifootball.perception.deferred_switches import decide_contacts
    from aifootball.perception.teammate_switches import Switch

    # Distinct candidate times, same shirt, different shorts. Neither colour
    # nor a simultaneous observation at the peak is required.
    proposals = [Switch(1, 35, 'A', 'short_contact'), Switch(2, 42, 'A', 'occlusion_gap')]
    rejected = [Switch(c.track_id, c.frame_id, 'A', 'kit_continuity') for c in proposals]
    rows, pixels = scene()
    mask = ~((rows['track_id'] == 2) & rows['frame_id'].is_between(33, 41))
    pixels[35:42] = 100
    cuts, decisions = decide_contacts(rows.filter(mask), pixels[mask.to_numpy()], proposals, rejected)
    assert cuts == proposals
    assert {d.evidence for d in decisions} == {'exchange'}
    assert all(not d.single for d in decisions)
    assert decide_contacts(rows.filter(mask).reverse(), pixels[mask.to_numpy()][::-1], proposals, rejected)[0] == cuts
    rows, pixels = scene(swap=False)
    assert not decide_contacts(rows, pixels, proposals, rejected)[0]
    assert not decide_contacts(rows, pixels, proposals, [])[0]


def test_deferred_inconclusive_and_missing_proposal():
    from aifootball.perception.deferred_switches import decide_contacts
    from aifootball.perception.teammate_switches import Switch

    rows, pixels = scene(swap=False)
    edge = Switch(1, 38, 'A', 'short_contact')
    pixels[:] = pixels[0]
    assert not decide_contacts(rows, pixels, [edge], [Switch(1, 38, 'A', 'merged_edge')])[0]
    with pytest.raises(ValueError):
        decide_contacts(rows, pixels, [Switch(1, 100, 'A', 'short_tail')], [])
    with pytest.raises(ValueError):
        decide_contacts(rows, pixels, [edge, edge], [])


def test_duplicate_tail_requires_a_persistent_neighbour():
    from aifootball.perception.deferred_switches import decide_contacts
    from aifootball.perception.teammate_switches import Switch

    rows, pixels = scene(swap=False, shared_jersey=False)
    first = rows['track_id'] == 1
    frame = rows['frame_id']
    keep = ~first | (frame <= 39)
    pixels[38:40] = pixels[-1]
    proposal = Switch(1, 38, 'A', 'short_tail')
    veto = Switch(1, 38, 'A', 'merged_edge')
    cuts, meta = decide_contacts(rows.filter(keep), pixels[keep.to_numpy()], [proposal], [veto])
    assert cuts == [proposal]
    assert not meta[0].single and meta[0].partner == 2
    assert meta[0].evidence == 'duplicate_tail'
    # Two boxes that end together are insufficient.
    keep = frame <= 39
    assert not decide_contacts(rows.filter(keep), pixels[keep.to_numpy()], [proposal], [veto])[0]


def test_frozen_frame_and_short_return_protection():
    from aifootball.perception.deferred_switches import decide_contacts
    from aifootball.perception.teammate_switches import Switch

    rows, pixels = scene(swap=False)
    rows = rows.head(75).with_columns(x1=pl.lit(180), x2=pl.lit(220))
    one = Switch(1, 38, 'A', 'short_contact')
    back = Switch(1, 51, 'A', 'short_return')
    cuts, meta = decide_contacts(rows, pixels[:75], [one], [])
    assert not cuts and meta[0].evidence == 'still_frame'
    assert decide_contacts(rows, pixels[:75], [one, back], [])[0] == [one, back]
    with pytest.raises(ValueError, match='Missing start'):
        decide_contacts(rows, pixels[:75], [back], [])


def test_temporary_change_has_two_different_breaks():
    from aifootball.perception.deferred_switches import decide_contacts
    from aifootball.perception.teammate_switches import Switch

    rows, pixels = scene(swap=False, shared_jersey=False)
    rows = rows.head(75)
    diverted = pl.col('frame_id').is_between(21, 46)
    shift = pl.when(diverted).then(-52).otherwise(0)
    rows = rows.with_columns(x1=pl.col('x1') + shift, x2=pl.col('x2') + shift)
    pixels[21:47] = pixels[-1]
    proposal = Switch(1, 21, 'A', 'short_contact')
    veto = Switch(1, 21, 'A', 'kit_continuity')
    assert not decide_contacts(rows, pixels[:75], [proposal], [veto])[0]
    keep = ~rows['frame_id'].is_between(27, 32)
    cuts, meta = decide_contacts(rows.filter(keep), pixels[:75][keep.to_numpy()], [proposal], [veto])
    assert cuts == [proposal] and meta[0].evidence == 'temporary_change'
