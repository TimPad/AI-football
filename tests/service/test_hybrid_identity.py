from types import SimpleNamespace
from uuid import UUID, uuid4

import numpy as np
import pytest
from sqlalchemy.orm import Session

from aifootball.service.analysis.hybrid import MODEL, bank_path, plan, rank_team, read_bank, track_key
from aifootball.service.analysis.models import AnalysisRun
from aifootball.service.errors import DomainError

from .test_analysis_assignments import import_run, save_assignments
from .test_analysis_jobs import analytics_match  # noqa: F401


def test_hybrid_preview_apply_guards_and_undo(admin_client, analytics_match, service_settings):
    c = admin_client
    run = import_run(c, analytics_match)
    path = f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{run["id"]}'
    with Session(c.app.state.engine) as db, db.begin():
        current = db.get(AnalysisRun, UUID(run['id']))
        tracks = [
            dict(
                track_id=i,
                team='A' if i != 14 else 'B',
                role='player',
                intervals=[[i * 5, i * 5 + 4]],
                thumb=None,
                has_metrics=False,
            )
            for i in range(1, 16)
        ]
        tracks[10]['intervals'] = tracks[0]['intervals']
        tracks[11]['intervals'] = tracks[6]['intervals']
        current.tracks = {'tracks': tracks}
        bank = bank_path(service_settings.attachment_root, current)
        bank.parent.mkdir(parents=True, exist_ok=True)
        scores = np.zeros((14, 14), np.float32)
        scores[6:, 0] = [0.98, 0.96, 0.89, 0.99, 0.97, 0.94, 0.95, 0.99]
        scores[6:, 1:3] = scores[6:, :1]
        scores[8, 1:3] = 0.1  # one strong, uncorroborated example
        scores[7, :3] = 1.0
        scores[7, 3:6] = 0.9
        for i in [0, 3]:
            scores[i : i + 3, i : i + 3] = np.tril(np.full((3, 3), 0.99), -1)
        source = current.manifest['source_video']['sha256']
        np.savez(bank, model=MODEL, keys=[track_key(t) for t in tracks[:-1]], source=source, scores=scores + scores.T)
    p, q = [t['player_id'] for t in run['context']['rosters'] if t['side'] == 'home']
    hand = [dict(track_id=i, player_id=p if i < 4 else q) for i in range(1, 7)] + [
        dict(track_id=10, excluded_reason='Не игрок')
    ]
    saved = save_assignments(c, analytics_match, run, hand).json()
    body = dict(team='A', expected_revision=saved['revision'])

    def preview(**kw):
        return c.post(path + '/hybrid-preview', json={**body, **kw})

    response = preview()
    assert response.status_code == 200, response.text[:300]
    result = response.json()
    assert {t['track_id'] for t in result['accepted']} == {7, 13}
    assert {t['track_id']: t['reason'] for t in result['review']} == {
        8: 'close',
        9: 'weak',
        11: 'time',
        12: 'time',
        15: 'missing',
    }
    assert preview(examples={p: [1, 2, 2]}).status_code == 422
    assert preview(examples={p: [1, 2, 4]}).status_code == 422
    assert preview(team='B', examples={p: [1, 2, 3]}).status_code == 422
    params = dict(**body, examples=result['examples'], token=result['token'], request_id=str(uuid4()))
    assert c.post(path + '/hybrid', json={**params, 'token': '0' * 64}).status_code == 422
    assert c.get(path).json()['assignments'] == saved['assignments']
    applied = c.post(path + '/hybrid', json=params)
    assert applied.status_code == 200, applied.text[:300]
    updated = applied.json()
    assert len(updated['assignments']) == len(hand) + 2
    assert all(t in updated['assignments'] for t in saved['assignments'])
    assert c.post(path + '/hybrid', json=params).json() == updated
    assert preview().status_code == 409
    manual = save_assignments(
        c, analytics_match, updated, [*hand, dict(track_id=7, player_id=q), dict(track_id=13, player_id=p)]
    ).json()
    body['expected_revision'] = manual['revision']
    following = preview().json()
    assert following['automatic'] == [13] and 13 not in following['available'][p]
    undo = c.post(
        path + '/hybrid',
        json=dict(**body, examples=following['examples'], undo=True, token=following['token'], request_id=str(uuid4())),
    )
    assert undo.status_code == 200
    assert [a for a in manual['assignments'] if a['track_id'] != 13] == undo.json()['assignments']
    body['expected_revision'] = undo.json()['revision']
    final = preview().json()
    excluded = c.post(
        path + '/hybrid',
        json=dict(**body, examples=final['examples'], defer=[13], token=final['token'], request_id=str(uuid4())),
    )
    assert excluded.status_code == 200
    assert {t['track_id'] for t in excluded.json()['assignments']} - {
        t['track_id'] for t in undo.json()['assignments']
    } == {12}
    body['expected_revision'] = excluded.json()['revision']
    assert {'track_id': 13, 'reason': 'manual'} in preview().json()['review']


def test_consensus_rejects_lone_match_and_excluded_or_foreign_evidence():
    scores = np.zeros((12, 12), dtype=np.float32)
    for i in (0, 3):
        scores[i : i + 3, i : i + 3] = np.tril(np.full((3, 3), 0.99), -1)
    scores[6, :3] = [0.84, 0.82, 0.80]  # stronger collectively than a single .99
    scores[7, :3] = [0.99, 0.08, 0.03]
    scores[8, :3] = 1.0
    scores[8, 3:6] = 0.9
    scores += scores.T
    examples = {'p': [0, 1, 2], 'q': [3, 4, 5]}
    owners = {i: p for p, ids in examples.items() for i in ids}
    owners[10] = None
    pos = {i: i for i in range(11)}
    before = scores.copy()
    ranked = rank_team(scores, pos, owners, examples)
    assert np.array_equal(scores, before)
    assert ranked[6][1:] == ('p', '')
    assert ranked[7][2] == 'weak'
    assert ranked[8][2] == 'close'
    assert ranked[9][0] == 0 and ranked[9][2] == 'weak'
    assert set(ranked) == {6, 7, 8, 9}
    scores[10:, :] = scores[:, 10:] = 1
    assert rank_team(scores, pos, owners, examples) == ranked
    assert rank_team(scores, pos, owners, {'p': examples['p']}) == {}


def test_moderate_direct_match_needs_a_clear_lead():
    # A third strongly linked group supports the candidate equally for both runs.
    scores = np.zeros((10, 10), dtype=np.float32)
    scores[:3, :3] = 0.96
    scores[3:6, 3:6] = 0.96
    scores[6:, :3] = 0.82
    scores[:3, 6:] = 0.82
    scores[6:, 6:] = 0.94
    np.fill_diagonal(scores, 0)
    examples = {'p': [0, 1, 2], 'q': [3, 4, 5]}
    owners = {i: p for p, ids in examples.items() for i in ids}
    pos = {i: i for i in range(len(scores))}
    assert rank_team(scores, pos, owners, examples)[6][1:] == ('p', '')
    scores[6:, 3:6] = scores[3:6, 6:] = 0.42
    assert rank_team(scores, pos, owners, examples)[6][1:] == ('p', 'close')
    scores[6:, :3] = scores[:3, 6:] = 0.90
    assert rank_team(scores, pos, owners, examples)[6][1:] == ('p', '')


def test_mixed_and_conflicting_references_never_vote_or_erase_hand_edits(tmp_path):
    tracks = [dict(track_id=i, team='A', role='player', intervals=[[10 * i, 10 * i + 9]]) for i in range(12)]
    history = {'A': {'examples': {'p': [0, 1, 2]}, 'auto': {'5': 'p'}, 'review': []}}
    run = SimpleNamespace(
        revision=1,
        tracks={'tracks': tracks, 'manual_hybrid': history},
        side_map={'A': 'home'},
        absent_players=[],
        storage_key='bank',
        manifest={'source_video': {'sha256': 'source'}},
    )
    roster = [dict(player_id=p, side='home') for p in ('p', 'q')]
    owners = {i: 'p' if i < 6 else 'q' for i in range(10)}
    owners[10] = None
    # The longest track has a switch, and another consistently matches q.
    scores = np.zeros((12, 12), dtype=np.float32)
    scores[1, 6:9] = scores[6:9, 1] = 0.97
    path = bank_path(tmp_path, run)
    path.parent.mkdir(parents=True)
    pack = dict(source='source', model=MODEL, keys=[track_key(t) for t in tracks], scores=scores)
    np.savez(path, **pack, seed_check=['mixed'] + [''] * 8 + ['sparse', '', ''])
    bank = read_bank(tmp_path, run)
    before = owners.copy()
    p = plan(run, roster, owners, 'A', None, bank)
    assert p['screened']
    assert p['examples'] == {'p': [2, 3, 4], 'q': [6, 7, 8]}
    assert p['available'] == p['examples']
    assert {x['track_id']: x['reason'] for x in p['blocked_examples']} == {0: 'mixed', 1: 'profile', 9: 'sparse'}
    assert p['automatic'] == [5]
    assert p['saved'] == {'p': [0, 1, 2]}
    assert owners == before
    assert plan(run, roster, owners, 'A', p['examples'], bank)['token'] == p['token']
    for tid in (0, 1, 5):
        with pytest.raises(DomainError):
            plan(run, roster, owners, 'A', {'p': [tid, 2, 3]}, bank)
    del owners[4]
    insufficient = plan(run, roster, owners, 'A', None, bank)
    assert 'p' not in insufficient['examples'] and insufficient['accepted'] == []
    np.savez(path, **pack, seed_check=['mixed'])
    with pytest.raises(DomainError):
        read_bank(tmp_path, run)


def test_mixed_target_and_confirmed_geometry_never_promote_the_runner_up():
    from aifootball.service.analysis.identity_geometry import Geometry

    tracks = [dict(team='A', track_id=i, role='player', intervals=[[i * 5, i * 5 + 4]]) for i in range(10)]
    run = SimpleNamespace(tracks={'tracks': tracks}, side_map={'A': 'home'}, revision=5, absent_players=[])
    roster = [dict(player_id=p, side='home') for p in ('p', 'q')]
    examples = {'p': [0, 1, 2], 'q': [3, 4, 5]}
    owners = {i: p for p, ids in examples.items() for i in ids}
    scores = np.zeros((10, 10), np.float32)
    scores[:3, :3] = scores[3:6, 3:6] = 0.99
    scores[6:, :3] = 1
    scores[7:, 3:6] = 0.9
    scores[:6, 6:] = scores[6:, :6].T
    checks = np.array([''] * 6 + ['mixed', '', '', 'sparse'])
    bank = ({track_key(t): i for i, t in enumerate(tracks)}, scores, checks)
    space = Geometry({(3, 7): {}, (0, 8): {}, (4, 9): {}}, [])

    def run_plan():
        return plan(run, roster, owners, 'A', examples, bank, space=space)

    outcome = run_plan()
    assert [r['track_id'] for r in outcome['accepted']] == [7]
    assert outcome['accepted'][0]['evidence'] == [3]
    assert {r['track_id']: r['reason'] for r in outcome['review']} == {6: 'mixed', 8: 'close', 9: 'close'}
    space.contacts = frozenset({(3, 7)})
    assert not run_plan()['accepted']
    space.contacts = frozenset()
    space.overlaps.append({'track_ids': [7, 1]})
    assert not run_plan()['accepted']
    space.overlaps.clear()
    owners[10] = 'q'
    tracks.append(dict(team='A', track_id=10, role='player', intervals=[[55, 60]]))
    run.tracks['manual_hybrid'] = {'A': {'auto': {'10': 'q'}}}
    space.separate = {(7, 10): {}}
    assert not run_plan()['accepted']


def test_recommended_triples_preserve_confirmed_choices_and_avoid_suspect_tracks():
    from aifootball.service.analysis.hybrid import representative_examples

    tracks = {i: dict(intervals=[[i * 120, i * 120 + 8]]) for i in range(8)}
    eligible = {'p': [1, 2, 3, 4], 'q': [5, 6, 7]}
    result = representative_examples(eligible, tracks, {i: i for i in tracks}, np.ones((8, 8)), {1}, {'q': [5, 6, 7]})
    assert set(result) == {'p'} and set(result['p']) == {2, 3, 4}
