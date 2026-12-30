"""Small, calibrated examples. Distances use conftest's 10 px/m."""

from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball import schemas
from aifootball.analytics.identity_links import link_tracks, track_ends
from aifootball.analytics.validation import evaluate_tracking
from aifootball.perception import association as stitch
from test_stitch import _track
from test_track_groups import piece, state


def test_tracking_one_to_one_and_global_identity():
    gt = pl.DataFrame(dict(frame_id=[0, 0, 1, 1], track_id=[1, 2, 1, 2], x_m=[0.0, 10.0, 0.0, 10.0], y_m=[0.0] * 4))
    perfect = evaluate_tracking(gt.reverse(), gt)
    assert perfect['id_swaps'] == 0 and perfect['idf1'] == perfect['mota'] == 1
    swapped = evaluate_tracking(gt.with_columns(track_id=pl.Series([7, 8, 8, 7])), gt)
    assert swapped['id_swaps'] == 2 and swapped['idf1'] == swapped['mota'] == 0.5
    miss = evaluate_tracking(gt.head(2), gt)
    assert miss['fn'] == 2 and miss['fp'] == 0 and miss['idf1'] == pytest.approx(0.6667)
    assert evaluate_tracking(gt.with_columns(x_m=pl.col('x_m') + 100), gt)['idf1'] == 0


def test_no_cycles_and_no_short_substitution():
    a = piece(1, 'A', 0.5, 0.8, (5, 5), (5, 5))
    for b in [piece(2, 'A', 0.1, 4, (5, 5), (5, 5)), piece(2, 'A', 0.6, 0.9, (5, 5), (5, 5))]:
        assert link_tracks(track_ends(state(a, b)), 20) == {}
    assert (
        link_tracks(
            track_ends(state(piece(1, 'A', 0, 1, (20, 0.2), (20, 0.2)), piece(2, 'A', 1.3, 3, (20, 0.2), (20, 0.2)))),
            20,
        )
        == {}
    )


def observations(*parts):
    return pl.DataFrame(sum(parts, []), schema=schemas.TRACKS)


def run(venue, rows, **kw):
    assert hasattr(stitch, 'associate_people')
    return stitch.associate_people(rows, venue, identity_version='v35', **kw)


@pytest.mark.parametrize(
    'change,reason',
    [
        ({'team': 'B'}, 'team'),
        ({'role': 'goalkeeper'}, 'role'),
        ({'role': 'referee'}, 'role'),
        ({'foot_x': 220.0}, 'speed'),
    ],
)
def test_gates_precede_cost(venue, change, reason):
    a, b = _track(1, 0), _track(2, 2)
    for r in b:
        r.update(change)
    result = run(venue, observations(a, b))
    assert result.rows['track_id'].n_unique() == 2
    assert any(e['reason'] == reason and 'cost' not in e for e in result.decisions)


def test_freeze_even_when_second_person_has_no_id(venue):
    a = _track(9, 0)
    obs = observations(a)
    for row in a[6:10]:
        row['torso_a'] = 210.0
    det = observations(a, _track(2, 0.6, 0.4, foot_x=101)).select(list(schemas.DETECTIONS))
    result = run(venue, observations(a), detections=det)
    states = result.rows.sort('frame_id')['visibility'].to_list()
    assert states[6:10] == ['occluded'] * 4
    assert states[10] == 'recovering' and states[-1] == 'clean'
    assert result.rows['track_id'].n_unique() == 1
    assert obs.height == result.rows.height


def test_order_independent_chain_and_journal(venue):
    rows = observations(_track(40, 0), _track(7, 2.1, foot_x=110), _track(2, 4.2, foot_x=120))
    a = run(venue, rows)
    b = run(venue, rows.reverse())
    assert a.rows.equals(b.rows) and a.decisions == b.decisions
    assert a.rows['track_id'].unique().to_list() == [40]
    assert [e['to'] for e in a.decisions if e['reason'] == 'accepted'] == [7, 2]
    assert all('motion' in e and 'distance_m' in e for e in a.decisions if e['reason'] == 'accepted')


def test_detect_in_track_change_without_team_change(venue):
    a = _track(10, 0, 4)
    for r in a[20:]:
        r['torso_l'] = 20
    out = run(venue, observations(a))
    assert out.rows['track_id'].n_unique() == 2
    assert out.rows['split_reason'].drop_nulls().to_list() == ['appearance']


def test_reid_excludes_contact_and_breaks_tie(venue):
    a, b, c = _track(1, 0), _track(2, 2.1, foot_x=98), _track(3, 2.1, foot_x=122)
    rows = observations(a, b, c)
    assert run(venue, rows).rows['track_id'].n_unique() == 3
    vectors = np.repeat(np.eye(2)[[0, 1, 0]], 20, axis=0)
    out = run(venue, rows, embeddings=vectors)
    assert out.rows.filter(pl.col('raw_track_id') == 3)['track_id'].unique().to_list() == [1]
    assert any(e['reason'] == 'accepted' and e['reid_cosine'] > 0.99 for e in out.decisions)


def test_uncalibrated_never_uses_pixel_shortcut(venue):
    rows = observations(_track(1, 0), _track(2, 2.1))
    out = run(replace(venue, H=None), rows)
    assert out.rows['track_id'].n_unique() == 2


def test_implausible_jump_not_hidden_by_clipping():
    from aifootball.analytics.checks import phase1_checks
    from aifootball.state.smooth import smooth_tracks

    a = state(piece(1, 'A', 0, 1, (5, 5), (5, 5)), piece(1, 'A', 1.1, 3, (15, 5), (15, 5))).with_row_index('frame_id')
    assert not phase1_checks(smooth_tracks(a), 40, 20)['speed_ok']


def test_suppress_duplicate_detections_before_tracking(venue):
    from aifootball.perception.identity_track import track_people

    people = observations(_track(1, 0), _track(2, 0, foot_x=100.25)).select(list(schemas.DETECTIONS))
    assert track_people(people, venue)['track_id'].n_unique() == 1


def test_project_original_foot_during_camera_shear(venue):
    from aifootball.perception.identity_track import track_people
    from test_camera_motion import _registration

    people = observations(_track(1, 0)).select(list(schemas.DETECTIONS))
    reg = _registration(20).with_columns(h1=pl.lit(0.5), ts=people['ts'])
    assert track_people(people, venue, reg)['foot_x'].to_list() == [150.0] * 19


def test_reid_uses_box_and_frame_not_track_number(tmp_path):
    from aifootball.perception import association

    rows = observations(_track(1, 0))
    path = tmp_path / 'bank.npz'
    np.savez(path, frame_id=[2], boxes=rows.select('x1', 'y1', 'x2', 'y2').to_numpy()[2:3], vectors=np.ones((1, 5)))
    assert hasattr(association, 'read_features')
    bank = association.read_features(path, rows.reverse())
    assert np.flatnonzero(bank.index >= 0).tolist() == [17]
    with pytest.raises(ValueError):
        association.read_features(path, rows.with_columns(x1=pl.col('x1') + 25))


def test_zero_quality_does_not_change_gallery_center():
    from aifootball.analytics.appearance_chains import pool_embeddings

    f = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    tags = np.array(['A', 'A'])
    assert np.allclose(
        pool_embeddings(f, np.array([0, 1, 0]), np.array([1.0, 1.0, 0.0]), tags),
        pool_embeddings(f[:2], np.array([0, 1]), np.ones(2), tags),
    )


def test_sustained_light_change_with_return_is_not_a_new_player(venue):
    a = _track(10, 0, 4)
    for r in a[15:22]:
        r['torso_l'] = 20
    assert run(venue, observations(a)).rows['track_id'].n_unique() == 1


def test_reid_change_across_contact_even_in_same_kit(venue):
    a = _track(10, 0, 4)
    bank = np.eye(2)[[0] * 20 + [1] * 20]
    det = observations(a, _track(2, 1.8, 0.4)).select(list(schemas.DETECTIONS))
    det = det.with_columns(x1=pl.when(pl.int_range(pl.len()) >= 40).then(pl.col('x1') + 4).otherwise(pl.col('x1')))
    assert run(venue, observations(a), embeddings=bank, detections=det).rows['track_id'].n_unique() == 2


def test_tracking_fragments_ignore_interpolation_and_singletons_do_not_match_many():
    rows = pl.DataFrame(dict(frame_id=[1, 2, 3], track_id=[1] * 3, x_m=[0.0] * 3, y_m=[0.0] * 3))
    pred = rows.with_columns(interpolated=pl.Series([False, True, False]))
    m = evaluate_tracking(pred, rows)
    assert (m['fragmentations'], m['tp'], m['id_swaps'], m['fn']) == (1, 2, 0, 1)
    with pytest.raises(ValueError):
        evaluate_tracking(pl.concat([rows, rows]), rows)
    bad = pl.concat([rows.with_columns(track_id=pl.lit(i), x_m=pl.lit(99.0)) for i in [3, 4]])
    assert evaluate_tracking(bad, rows)['mota'] == -2


def test_cli_journal_and_feature_bank(venue, tmp_path):
    import json

    from aifootball.cli import main
    from test_cli import _runner_detections

    det = _runner_detections()
    schemas.write(det, tmp_path / 'detections.parquet', 'detections')
    bank = tmp_path / 'bank.npz'
    np.savez(
        bank,
        frame_id=det['frame_id'].to_numpy(),
        boxes=det.select('x1', 'y1', 'x2', 'y2').to_numpy(),
        vectors=np.ones((len(det), 5)),
    )
    assert (
        main(
            [
                'track',
                '--identity-version',
                'v35',
                '--venue',
                str(venue.root),
                '--match',
                str(tmp_path),
                '--reid-features',
                str(bank),
            ]
        )
        == 0
    )
    data = json.loads((tmp_path / 'track-decisions.json').read_text())
    assert data['reid'] and data['visibility']['clean'] > 0 and 'pairs' in data


def test_review_does_not_restore_splits_or_shorten_track_lifetime():
    from aifootball.analytics.identity_links import track_groups

    data = state(
        piece(1, 'A', 0, 1, (5, 5), (5, 5)), piece(2, 'A', 3, 4, (5, 5), (5, 5)), piece(3, 'A', 6, 7, (5, 5), (5, 5))
    )
    provenance = [
        dict(track_id=i, raw_track_id=r, first_frame=i * 30, last_frame=i * 30 + 10)
        for i, r in [(1, 9), (2, 2), (3, 9)]
    ]
    assert track_groups(data, 20, fragments=provenance) == []
    clipped = [dict(track_id=1, raw_track_id=1, first_frame=0, last_frame=30, start_s=0, end_s=3)]
    assert track_groups(data.filter(pl.col('track_id') != 3), 20, fragments=clipped) == []


def test_named_bench_blocks_even_one_end_in_zone(venue):
    r = observations(_track(1, 0, foot_y=10), _track(2, 2.1, foot_y=20))
    out = run(replace(venue, bench=(8.0, 15.0, 0.0)), r)
    assert out.decisions[0]['reason'] == 'substitution'


def test_whole_path_verification_retains_an_impossible_endpoint_separately(venue):
    r = _track(1, 0, 0.4)
    r[-1]['foot_x'] += 20.0
    data = observations(r)
    result = run(venue, data)
    assert len(result.rows) == len(data)
    assert result.rows['track_id'].n_unique() == 2
    assert result.rows['split_reason'].drop_nulls().to_list() == ['path_speed']
    assert any(e['reason'] == 'path_speed' and e['distance_m'] > 1.65 for e in result.decisions)


def test_global_margin_accounts_for_another_players_only_continuation(monkeypatch):
    from aifootball.analytics import identity_links as tg

    tracks = track_ends(
        state(*(piece(i, 'A', a, a + 1, (5, 5), (5, 5)) for i, a in [(1, 0), (2, 0), (3, 1.3), (4, 1.3)]))
    )

    def score(a, b, *args, **kwargs):
        costs = {(1, 3): 0.1, (1, 4): 0.15, (2, 3): 0.12}
        event = {'from': a.track_id, 'to': b.track_id, 'reason': 'speed'}
        if (a.track_id, b.track_id) in costs:
            event.update(cost=costs[a.track_id, b.track_id], reason='candidate')
        return event

    monkeypatch.setattr(tg, 'evaluate_pair', score)
    links, journal = tg.solve(tracks, 20, automatic=True)
    assert links == {1: (4, 0.15), 2: (3, 0.12)}
    assert all(row['assignment_margin'] > 0.1 for row in journal if row['reason'] == 'accepted')
