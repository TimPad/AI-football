"""Synthetic kit evidence only. No video, ONNX runtime, weights, or player data."""

from itertools import pairwise
from types import SimpleNamespace
from uuid import UUID

import numpy as np
import polars as pl
import pytest

from aifootball.analytics.kit_identity import (
    _resolve_overlaps,
    make_identities,
    number_hints,
    pitch_guard,
    propose,
)
from aifootball.perception import jerseys

MATCH, RUN, PLAYER, OTHER = (str(UUID(int=n)) for n in range(1, 5))
SHEET = dict(match_id=MATCH, side='away', player_id=PLAYER, shirt_number='03', verified=True)


def segment(tid, start, end, mode=0, strength=0.9):
    return dict(track_id=tid, start_ms=start, end_ms=end, mode=mode, strength=strength)


def group(mode=0, first=1):
    return [segment(i, i * 10000, i * 10000 + 1000, mode) for i in range(first, first + 3)]


def read(tid, offset, number='03', *, ink=16, confidence=0.9):
    return dict(track_id=tid, ms=tid * 10000 + offset, number=number, confidence=confidence, ink=ink)


def votes(first=1):
    return [read(i, t) for i in [first, first + 1] for t in (0, 999)]


def make(readings=(), intervals=None, roster=(), match=MATCH, run=RUN, side='away'):
    return make_identities(match, run, side, group() if intervals is None else intervals, readings, roster)


def test_reading_is_a_unique_frame_inside_a_half_open_interval():
    rows = votes()[:3]
    ignored = [
        read(3, -1),
        read(3, 1000),
        read(4, 100),
        read(3, 20, confidence=0.899),
        read(3, 40, ink=15),
    ]
    assert number_hints(rows * 4 + ignored, group()) == {}
    assert number_hints(votes(), group(), strict=True) == {0: '03'}
    # Two confident but conflicting OCR passes invalidate that frame entirely.
    assert number_hints(votes() + [read(2, 999, '08')], group()) == {}
    assert number_hints(votes() + [read(2, 999, '08', confidence=0.89)], group()) == {0: '03'}


@pytest.mark.parametrize('bad', ['003', '', ' 03', 'О3', '3A', '３', 3, True, None])
def test_never_normalises_noise_or_leading_zeroes(bad):
    with pytest.raises(ValueError):
        number_hints([read(1, 10, bad)], group())


def test_boolean_is_not_a_confident_reading():
    with pytest.raises(ValueError):
        number_hints([row | dict(confidence=True) for row in votes()], group(), strict=True)


def test_one_full_size_track_cannot_reveal_a_name_even_with_weak_corroboration():
    rows = [read(1, i * 100) for i in range(8)]
    assert number_hints(rows, group()) == {}
    rows += [read(2, 400, ink=12)]
    assert number_hints(rows, group()) == {0: '03'}
    assert number_hints(rows, group(), strict=True) == {}
    view = make(rows, roster=[SHEET])
    assert view['roster_candidates'] == []
    assert view['aliases'][0]['shirt_number'] == '03'
    assert all(r['player_id'] != PLAYER for r in view['bindings'])


def test_similar_digit_competes_with_the_leader_instead_of_being_auto_corrected():
    rows = votes() + [read(3, 10, '08'), read(3, 100, '08')]
    assert number_hints(rows, group()) == {0: '03'}
    assert number_hints(rows, group(), strict=True) == {}
    assert not make(rows, roster=[SHEET])['roster_candidates']
    assert number_hints(rows + [read(3, 200, '08')], group()) == {}
    # Exactly four-to-one is sufficient for the stricter threshold.
    assert number_hints(rows[:-1], group(), strict=True) == {0: '03'}


def test_a_number_read_on_two_kits_does_not_identify_either_kit():
    intervals = group() + group(1, 4)
    rows = votes() + votes(4)
    assert number_hints(rows, intervals) == number_hints(rows, intervals, strict=True) == {}
    view = make(rows, intervals, [SHEET])
    assert not view['roster_candidates']
    assert len({p['player_id'] for p in view['aliases']}) == 2
    assert all(p['shirt_number'] is None for p in view['aliases'])


def test_verified_unique_match_sheet_candidate_accepts_lazy_ocr_and_iterable_inputs():
    view = make(iter(votes()), iter(group()), iter([SHEET]))
    assert not view['aliases']
    assert view['roster_candidates'] == [dict(mode=0, shirt_number='03', player_id=PLAYER)]
    assert len(view['bindings']) == 3
    assert {r['player_id'] for r in view['bindings']} == {PLAYER}


@pytest.mark.parametrize(
    'roster',
    [
        [],
        [SHEET | dict(verified=False)],
        [SHEET | dict(verified=1)],
        [SHEET | dict(shirt_number='3')],
        [SHEET, SHEET | dict(player_id=OTHER)],
        [SHEET, SHEET | dict(shirt_number='13')],
    ],
)
def test_unknown_or_ambiguous_sheet_produces_an_alias_not_a_roster_match(roster):
    view = make(votes(), roster=roster)
    assert view['roster_candidates'] == []
    (alias,) = view['aliases']
    assert UUID(alias['player_id']).version == 5
    assert alias['player_id'] not in {PLAYER, OTHER}
    assert alias['display_name'].startswith('Игрок ID-') and alias['shirt_number'] == '03'


@pytest.mark.parametrize('representation', [str.upper, lambda pid: pid.replace('-', '')])
def test_two_shirt_numbers_for_the_same_uuid_are_ambiguous_even_if_formatted_differently(representation):
    pid = str(UUID(int=0xABC123))
    roster = [
        SHEET | dict(player_id=pid),
        SHEET | dict(player_id=representation(pid), shirt_number='13'),
    ]
    view = make(votes(), roster=roster)
    assert view['roster_candidates'] == []
    assert len(view['aliases']) == 1
    assert all(r['player_id'] != pid for r in view['bindings'])


@pytest.mark.parametrize(
    'opts',
    [
        dict(side='other'),
        dict(roster=[SHEET | dict(side='home')]),
        dict(run='unknown'),
        dict(roster=[SHEET | dict(match_id=OTHER)]),
        dict(roster=[SHEET | dict(player_id='unknown')]),
        dict(match='bad', roster=[SHEET | dict(match_id='bad')]),
    ],
)
def test_wrong_roster_side_or_non_uuid_cannot_be_accepted(opts):
    with pytest.raises(ValueError):
        make(votes(), **opts)


def test_do_not_suggest_a_roster_player_already_visible_on_another_track():
    def match(a, b):
        return make_identities(MATCH, RUN, 'away', group(), votes(), [SHEET], occupied={PLAYER: [(a, b)]})

    assert match(0, 10000)['roster_candidates'][0]['player_id'] == PLAYER
    clash = match(0, 10001)
    assert not clash['roster_candidates']
    assert clash['aliases'][0]['shirt_number'] == '03'
    assert all(r['player_id'] != PLAYER for r in clash['bindings'])


def test_identity_is_scoped_to_match_run_and_side_and_ignores_mode_renumbering():
    def alias(**opts):
        return make(**opts)['aliases'][0]['player_id']

    assert alias() == alias(intervals=list(reversed(group(9))))
    assert len({alias(), alias(match=OTHER), alias(run=OTHER), alias(side='home')}) == 4
    assert make(intervals=group()[:2])['bindings'] == []
    assert make(intervals=group()[:2] * 3)['aliases'] == []


def test_merge_abutting_observations_without_filling_gaps_or_crossing_track_ids():
    intervals = [segment(1, 0, 20), segment(1, 20, 40), segment(1, 41, 90), segment(2, 90, 120), segment(3, 120, 125)]
    rows = make(intervals=intervals)['bindings']
    assert [(r['track_id'], r['start_ms'], r['end_ms']) for r in rows] == [
        (1, 0, 40),
        (1, 41, 90),
        (2, 90, 120),
        (3, 120, 125),
    ]


def test_simultaneous_lookalikes_are_rejected_unless_one_is_much_stronger():
    a, b = segment(1, 0, 100, strength=0.86), segment(2, 50, 150, strength=0.82)
    assert _resolve_overlaps([a, b]) == []
    assert _resolve_overlaps([b, a | dict(strength=0.65)]) == [b]
    other = b | dict(mode=1)
    after = segment(3, 100, 200)
    assert _resolve_overlaps([after, other, a]) == [a, other, after]


def test_pitch_guard_uses_only_real_samples_in_accepted_windows_and_respects_direction():
    windows = [segment(i, 0, 30000, mode=i) for i in range(5)]
    rows = []
    for tid in range(5):
        for i in range(300):
            x = 39 if i < 150 else 1
            rows.append(
                (tid, i / 10, float(x if tid == 1 else 40 - x), 0.2 if tid in (0, 3) else 10.0, tid == 3 and i == 5)
            )
    # A track at the sideline after its accepted interval must not affect its candidate.
    rows.extend((4, 30 + i / 10, 20.0, 0.0, False) for i in range(450))
    state = pl.DataFrame(rows, schema=['track_id', 'ts', 'x_m', 'y_m', 'interpolated'], orient='row')
    pitch = dict(length_m=40, width_m=20)
    spans = [(0, 15), (15, 30)]
    kept, reasons = pitch_guard(windows, state, spans, {1: 'right', 2: 'left'}, pitch)
    assert reasons == {0: 'sideline', 1: 'opposing_goal'}
    assert kept == windows[2:]
    assert pitch_guard(windows, state, spans, {1: 'right'}, pitch)[1] == {0: 'sideline'}
    assert pitch_guard([], state, spans, {}, pitch) == ([], {})
    with pytest.raises(ValueError):
        pitch_guard(windows, state, spans, {}, pitch | dict(width_m=0))


def test_visual_modes_require_repeated_distinct_kit_evidence_and_respect_observation_gaps():
    keys = np.array([(tid, 600 * i) for i in range(147) for tid in range(4)])
    features = np.eye(4)[keys[:, 0]]
    tracks = {i: [(1000, 20000), (40000, 55199)] for i in range(4)}
    dark = keys[:, 0] != 0
    windows, summary = propose(keys, features, features, dark, tracks, keeper_tracks={0})
    assert summary['modes'] == 4 and summary['silhouette'] >= 0.45
    assert {w['track_id'] for w in windows} == {1, 2, 3}
    for w in windows:
        assert any(lo <= w['start_ms'] < w['end_ms'] <= hi for lo, hi in tracks[w['track_id']])
    assert all(a['track_id'] != b['track_id'] or a['end_ms'] <= b['start_ms'] for a, b in pairwise(windows))
    with pytest.raises(ValueError, match='Duplicate'):
        propose(keys, features, features, dark, tracks, extra=(keys[:1], features[:1], features[:1], dark[:1]))


def test_uninformative_features_or_short_track_history_do_not_generate_players():
    keys = np.array([(tid, 600 * i) for i in range(150) for tid in range(2)])
    features = np.zeros((300, 4))
    dark = np.ones(300, dtype=bool)
    for n in (25, 300):
        assert propose(keys[:n], features[:n], features[:n], dark[:n], {}) == ([], {})
    for wrong in [keys.astype(float), keys[::-1], keys[:, 0], np.zeros_like(keys), keys[:-1]]:
        with pytest.raises(ValueError):
            propose(wrong, features, features, dark, {})


def glyphs():
    img = np.full((200, 100, 3), 18, dtype=np.uint8)
    img[39:76, 35:42, :] = 193
    img[39:76, 54:61, :] = 193
    return img


def test_cv_gates_discard_poor_frames_and_descriptor_does_not_use_the_head():
    crop = glyphs()
    assert jerseys.dark_kit(crop)
    assert jerseys.print_quality(crop) > 0.15 and jerseys.ink_height(crop) >= 16
    assert [p.shape for p in jerseys.panels(crop)] == [(48, 64, 3)] * 2
    bright = np.full_like(crop, 230)
    assert not jerseys.dark_kit(bright)
    for bad in [crop[:90], crop[:, :20], bright, np.zeros_like(crop)]:
        assert jerseys.print_quality(bad) == 0
    assert jerseys.ink_height(bright) == 0
    feature = jerseys.kit_descriptor(crop)
    crop[:28] = 255
    np.testing.assert_array_equal(jerseys.kit_descriptor(crop), feature)
    assert np.isfinite(feature).all()


CHARS = ['', '0', '3', 'A', ' ']


def scores(*sequences):
    logits = np.zeros((len(sequences), 6, len(CHARS)))
    for i, seq in enumerate(sequences):
        for j, v in enumerate(seq):
            logits[i, j, v] = 0.98
    return logits


def test_ctc_keeps_leading_zero_and_repeated_digits_only_after_blank_and_rejects_text():
    data = scores([1, 1, 2, 2], [2, 0, 2], [2, 2, 2], [3, 2], [2, 4], [1, 2, 1], [])
    data[0, 2, 2] = 0.91
    assert list(jerseys.decode_ctc(data, CHARS)) == [(0, '03', 0.91), (1, '33', 0.98), (2, '3', 0.98)]


def test_reader_counts_one_consensus_per_frame_and_rejects_disagreement_without_onnx():
    calls = []

    def run(_, inputs):
        batch = inputs['image']
        calls.append(batch.shape)
        assert batch.dtype == np.float32 and -1 <= batch.min() <= batch.max() <= 1
        data = scores([1, 2], [1, 2], [1, 2], [2], [2], [2])
        data[-2:] *= 0.8
        return [data]

    reader = jerseys.ShirtReader.__new__(jerseys.ShirtReader)
    reader.chars = CHARS
    reader.session = SimpleNamespace(run=run, get_inputs=lambda: [SimpleNamespace(name='image')])
    samples = {(1, t): glyphs() for t in range(6)}
    samples[(2, 42)] = np.zeros_like(glyphs())
    (row,) = reader.read(samples)
    assert calls == [(6, 3, 48, 64)]
    assert row['number'] == '03' and row['track_id'] == 1 and row['ink'] >= 16 and row['confidence'] == 0.98
