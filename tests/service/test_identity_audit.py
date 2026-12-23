from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import polars as pl

from aifootball.service.analysis.hybrid import track_key
from aifootball.service.analysis.identity_audit import review_assignments, simultaneous

from .test_analysis_assignments import command, import_run, save_assignments
from .test_analysis_jobs import analytics_match  # noqa: F401


def test_only_sustained_different_boxes_in_the_selected_fragment(tmp_path):
    tracks = {i: dict(team='A', intervals=[[0, 2]]) for i in range(1, 9)}
    tracks[2].update(split_from=20, intervals=[[0.4, 1.0]])
    owners = {i: 'p' for i in tracks}
    owners.update({4: 'q', 5: None})
    rows = []
    for i, x in [(1, 0), (20, 50), (3, 2), (4, 95), (5, 110), (6, 200), (7, 300), (8, 400)]:
        for tick in range(15):
            if (i == 6 and tick >= 4) or (i == 7 and tick not in [0, 1, 2, 9, 10, 11]) or i == 8:
                continue
            rows.append(dict(track_id=i, ts=tick / 10, x1=x, x2=x + 12, y1=1, y2=30))
    path = tmp_path / 'tracks.parquet'
    pl.DataFrame(rows + rows).write_parquet(path)
    hits = simultaneous(path, tracks, owners)
    assert sorted(a['track_ids'] for a in hits) == [[1, 2], [2, 3]]
    assert all((a['start'], a['end'], a['frames']) == (0.4, 0.9, 6) for a in hits)


def test_separate_appearance_and_profile_evidence_excludes_stale_tracks(tmp_path):
    tracks = [dict(team='A', track_id=i, role='player', intervals=[[i * 5, i * 5 + 4]]) for i in range(11)]
    run = SimpleNamespace(tracks={'tracks': tracks}, side_map={'A': 'home', 'B': 'away'}, revision=5, absent_players=[])
    roster = [dict(player_id=p, side='home') for p in ('p', 'q')]
    owners = {i: ('q' if 3 <= i <= 5 else 'p') for i in range(11)}
    owners[9] = None
    keys = {track_key(t): i for i, t in enumerate(tracks)}
    tracks[10]['intervals'] = [[50, 52]]
    scores = np.zeros((11, 11), np.float32)
    scores[:3, :3] = scores[3:6, 3:6] = 0.99
    scores[6:, 3:6] = scores[3:6, 6:] = 0.96
    flags = np.array([''] * 7 + ['mixed', 'sparse', 'mixed', 'mixed'])
    result = review_assignments(run, roster, owners, tmp_path / 'missing', (keys, scores, flags))
    assert [(a['kind'], a['track_ids'], a['candidate_id']) for a in result['issues']] == [
        ('profile', [6], 'q'),
        ('mixed', [7], None),
    ]
    assert result['teams']['A'] == dict(assigned=10, comparable=9, references={'p': [0, 1, 2], 'q': [3, 4, 5]})
    assert not result['coordinates'] and result['teams']['B']['assigned'] == 0


def test_audit_read_only_including_confirmed_versions(admin_client, analytics_match):
    c = admin_client
    run = import_run(c, analytics_match)
    path = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}'

    def audit(revision):
        return c.get(path + '/identity-audit', params={'revision': revision}, headers={'X-CSRF-Token': ''})

    assert audit(run['revision']).status_code == 422
    saved = save_assignments(c, analytics_match, run).json()
    assert audit(run['revision']).status_code == 409
    for status in ('review', 'confirmed'):
        if status == 'confirmed':
            saved = command(c, analytics_match, saved, 'confirm').json()
        before = c.get(path).json()
        assert before['status'] == status
        response = audit(before['revision'])
        assert response.status_code == 200
        assert response.headers['Cache-Control'] == 'private, no-store'
        report = response.json()
        assert not report['similarity'] and not report['screening']
        assert report['teams']['A']['assigned'] == 2
        assert report['teams']['B']['assigned'] == 1
        assert report['issues'] == []
        assert audit(before['revision']).json() == report
        assert c.get(path).json() == before
    assert c.get(path.replace(analytics_match['id'], str(uuid4())) + '/identity-audit?revision=0').status_code == 404


def test_geometry_needs_common_frames_alignment_and_no_later_separation(tmp_path):
    from aifootball.service.analysis.identity_geometry import team_geometry

    path = tmp_path / 'tracks.parquet'
    tracks = {i: dict(team='A', intervals=[[0, 2]]) for i in range(1, 7)}
    tracks[6]['team'] = 'B'
    rows = []
    for tick in range(12):
        for i, x, y in [(1, 0, 0), (2, 2, 0), (3, 2, 7), (4, 1 if tick < 6 else 60, 0), (5, 0, 0), (6, 2, 0)]:
            rows.append(dict(track_id=i, ts=tick / 10, x1=x, x2=x + 30, y1=y, y2=y + 40))
    pl.DataFrame(rows + rows).write_parquet(path)
    space = team_geometry(path, tracks, {5: None})
    assert [a['track_ids'] for a in space.overlaps] == [[1, 2]]
    assert space.overlaps[0]['frames'] == 12
    assert (1, 4) in space.contacts
    assert (1, 4) in space.separate and (2, 4) in space.separate


def test_profile_requires_three_by_three_support_and_no_clear_separation():
    from aifootball.service.analysis.identity_audit import similar_profiles
    from aifootball.service.analysis.identity_geometry import Geometry

    examples = {'p': [1, 2, 3], 'q': [4, 5, 6]}
    pos = {i: i for i in range(7)}
    scores = np.full((7, 7), 0.91)
    manual = {i: p for p, ids in examples.items() for i in ids}

    def hits(separate):
        return list(similar_profiles(examples, pos, scores, manual, Geometry(separate, []), 'A'))

    assert len(hits({})) == 1
    assert hits({(1, 5): {}}) == []
    scores[2:4, 4:7] = 0.1
    assert hits({}) == []
