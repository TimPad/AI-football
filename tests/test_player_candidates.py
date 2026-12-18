"""Standalone synthetic appearance tests. No photos, labels or models are needed."""

from dataclasses import replace
from uuid import UUID

import numpy as np
import pytest

from aifootball.analytics.player_candidates import Fragment, suggest_players

people = [UUID(int=i) for i in range(1, 5)]
roster = dict(zip(people, ('A', 'A', 'B', 'B'), strict=True))
vectors = np.eye(4)


def part(tid, person=0, t=10.0, team=None):
    return Fragment(tid, team or roster[people[person]], t, t + 0.8, np.tile(vectors[person], (12, 1)))


def examples():
    fs = [part(i * 10 + j, i, float(j)) for i in range(4) for j in range(3)]
    return fs, {f.track_id: people[f.track_id // 10] for f in fs}


def check(*query):
    fs, confirmed = examples()
    return suggest_players([*fs, *query], confirmed, roster)


def test_preserves_confirmations_and_matches_same_player_in_disjoint_spans():
    fs, confirmed = examples()
    before = confirmed.copy()
    result = suggest_players([*fs, part(101), part(105, t=200), part(100, 2)], confirmed, roster)
    assert {i: r.candidate for i, r in result.items()} == {101: people[0], 105: people[0], 100: people[2]}
    assert confirmed == before
    assert all(r.reason == 'review' for r in result.values())


def test_simultaneous_queries_are_withheld_in_either_order():
    a, b = part(101), part(102, t=10.6)
    result = check(a, b)
    assert result == check(b, a)
    assert all(r.candidate is None and r.reason == 'proposal_overlap' for r in result.values())


def test_overlap_with_confirmed_identity_is_rejected():
    assert check(part(100, t=1.8))[100].reason == 'confirmed_overlap'


def test_no_fallback_to_a_teammate_when_colour_disagrees():
    assert check(part(100, person=3, team='A'))[100].reason == 'team'


def test_no_assignment_when_roster_missing_examples():
    fs, confirmed = examples()
    del confirmed[11]
    r = suggest_players([*fs, part(100)], confirmed, roster)
    assert r[100].candidate is None


def test_mixed_appearance_rejected_even_with_a_clear_average_winner():
    f = part(100)
    f.frames[-4:] = vectors[1]
    result = check(f)[100]
    assert result.candidate is None and result.reason == 'inconsistent'


def test_reference_must_not_prefer_another_player():
    fs, confirmed = examples()
    fs[0] = part(0, person=1, t=0, team='A')
    result = suggest_players([*fs, part(100)], confirmed, roster)
    assert result[100].candidate is None and result[100].reason == 'reference_conflict'


@pytest.mark.parametrize('bad', [np.zeros((6, 4)), np.full((6, 4), np.nan), np.ones((5, 4))])
def test_unusable_frames_do_not_get_an_identity(bad):
    assert check(replace(part(100), frames=bad))[100].reason == 'frames'


def test_duplicate_ids_or_overlapping_references_are_not_silently_accepted():
    fs, confirmed = examples()
    with pytest.raises(ValueError):
        suggest_players([*fs, fs[0]], confirmed, roster)
    with pytest.raises(ValueError):
        suggest_players([part(0, t=1), *fs[1:]], confirmed, roster)


def test_tied_appearance_is_not_resolved_by_uuid_order():
    query = replace(part(100), frames=np.tile(vectors[0] + vectors[1], (12, 1)))
    assert check(query)[100].reason == 'ambiguous'


def test_no_proposals_from_unlabelled_examples():
    assert suggest_players([part(101), part(102, t=20)], {}, roster)[101].candidate is None


def test_separate_galleries_must_agree_and_never_vote_on_their_own_examples():
    from aifootball.analytics.player_candidates import matching_suggestions

    fs, first = examples()
    other = [replace(f, track_id=f.track_id + 200, start=f.start + 4, end=f.end + 4) for f in fs]
    last = {tid + 200: p for tid, p in first.items()}
    clips = [*fs, *other, part(101)]
    agreed = matching_suggestions(clips, first, last, roster)
    assert list(agreed) == [101] and agreed[101].candidate == people[0]
    swapped = {k: (people[1] if v == people[0] else people[0] if v == people[1] else v) for k, v in last.items()}
    assert matching_suggestions(clips, first, swapped, roster)[101].candidate is None
    with pytest.raises(ValueError):
        matching_suggestions(clips, first, first, roster)
