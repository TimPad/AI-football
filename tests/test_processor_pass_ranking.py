"""The second pass is an opt-in, private suggestion channel on processor jobs."""

import json

import pytest

pytest.importorskip('sqlalchemy')
from aifootball import cli  # noqa: E402
from aifootball.analytics import pass_author_proposals  # noqa: E402
from aifootball.processor import pass_authors  # noqa: E402
from test_processor_opponents import case  # noqa: E402,F401


def test_processor_never_imports_a_ranked_choice_into_the_ledger(tmp_path, case, monkeypatch):
    job, video, work, cfg = case
    out = tmp_path / 'result.zip'
    training = tmp_path / 'examples.json'
    training.write_text(json.dumps(dict(schema='pass-ranking-v2', collect=True, rows=[])))
    cfg.write_text(json.dumps(json.loads(cfg.read_bytes()) | dict(ranking=str(training))))
    monkeypatch.setattr(pass_authors, '_cohort', lambda *args: ([], [dict(player_id='temporary')]))

    def simulated_proposal(rows, *, ranking, **kwargs):
        assert ranking.collect and ranking.pending('pass', 'review')
        choice = dict(player_id='temporary', stage='high', tid=1, side='home')
        return [
            dict(
                id='pass',
                stage='skip',
                player_id=None,
                replay=False,
                ranking=dict(consensus=True, model=choice, rule=choice | dict(stage='strict')),
            )
        ]

    monkeypatch.setattr(pass_author_proposals, 'propose_pass_authors', simulated_proposal)
    assert (
        cli.main(
            [
                'process-job',
                '--job',
                str(job),
                '--video',
                str(video),
                '--output',
                str(out),
                '--artifacts',
                str(work),
                '--pass-author-config',
                str(cfg),
            ]
        )
        == 0
    )
    private = out.with_suffix('.pass-authors.json')
    report = json.loads(private.read_bytes())
    assert report['automatic'] == [] and report['proposals'][0]['ranking']['consensus']
    assert 'temporary' not in json.dumps(report['preview'])
    assert private.stat().st_mode & 0o077 == 0


def test_ranking_cache_siblings_must_not_collide_with_private_inputs(tmp_path):
    cfg = tmp_path / 'cfg.json'
    args = dict(
        source='zip',
        snapshot='frozen',
        players_on_pitch=5,
        ranking=str(tmp_path / 'training.json'),
        cache=str(tmp_path / 'kit.npz'),
    )

    def check(**updates):
        cfg.write_text(json.dumps(args | updates))
        return pass_authors.PassAuthorRequest.load(cfg, tmp_path / 'out.json', package=tmp_path / 'new.zip')

    assert check().config == args
    with pytest.raises(ValueError, match='feature cache'):
        check(job=str(tmp_path / 'kit.additional.npz'))
    with pytest.raises(ValueError, match='private input'):
        check(job=5)
    with pytest.raises(ValueError, match='публичной'):
        check(ranking=str(tmp_path / 'public' / 'examples.json'))
    (tmp_path / 'kit.dense.npz').symlink_to(tmp_path / 'unrelated.npz')
    with pytest.raises(ValueError, match='feature cache'):
        check()


def test_track_review_only_uses_physical_tracks_in_the_frozen_match(tmp_path):
    from types import SimpleNamespace

    path = tmp_path / 'refs.json'
    context = dict(match_id='m', snapshot_sha256='frozen', opponents_sha256=None)
    samples = SimpleNamespace(players={'p': {}, 'other': {}}, assigned={2: [(10, 100, 'p')]})
    ref = dict(track_id=2, player_id='p')

    def load(tracks, **changes):
        path.write_text(json.dumps(dict(context, schema='pass-references-v1', tracks=tracks) | changes))
        return pass_authors._read_references(path, context, samples)

    assert load([ref]) == {2: 'p'}
    for update in (dict(snapshot_sha256='different'), dict(match_id='different'), dict(opponents_sha256='new')):
        with pytest.raises(ValueError):
            load([ref], **update)
    for rows in ([ref, ref], [ref | dict(player_id='other')], [ref | dict(track_id=True)], [ref | dict(track_id=9)]):
        with pytest.raises(ValueError):
            load(rows)


def test_residual_rechecks_partial_reviews_and_keeps_off_map_passes_private(monkeypatch):
    from types import SimpleNamespace

    from aifootball.analytics import pass_author_evidence, pass_author_residual

    samples = SimpleNamespace(passes=[], tracks=None, assigned={}, players={}, gallery=None)
    event = dict(
        id='unmapped', kind='pass', start_ms=1200, period=1, skip=None, player_id=None, start_xy=None, end_xy=[4, 5]
    )
    fixed = event | dict(id='corrected', start_xy=[1, 1], recipient_id='checked', identity='reviewed_pass')
    rows = [
        event,
        fixed,
        fixed | dict(id='rejected', skip='reviewed_no_pass'),
        fixed | dict(id='assigned', player_id='p'),
        event | dict(id='outside', start_ms=4000),
    ]

    def suggest(events, **kwargs):
        assert events == [event, fixed]
        assert kwargs['repeats'] == {'unmapped'}
        return {'unmapped': dict(state='hold'), 'corrected': dict(state='suggest', player_id='p')}

    monkeypatch.setattr(pass_author_evidence, 'replays', lambda *args: {'unmapped'})
    monkeypatch.setattr(pass_author_residual, 'residual_proposals', suggest)

    def run(venues):
        return pass_authors._residual(
            rows,
            samples,
            None,
            {},
            result=None,
            job=None,
            venues=venues,
            periods=[dict(key='h1', spans=[[0, 2]])],
            video=None,
            artifacts=None,
            models=None,
            cache=None,
        )

    assert {q['state'] for q in run([])} == {'hold'}
    checked = run([SimpleNamespace(replay_badge=object(), replay_badge_xy=(1, 1))])
    assert [(r['id'], r['state']) for r in checked] == [
        ('unmapped', 'hold'),
        ('corrected', 'suggest'),
        ('outside', 'hold'),
    ]
    assert fixed['player_id'] is None and event['skip'] is None


def test_residual_features_cannot_overwrite_reference_files(tmp_path):
    cfg = tmp_path / 'config.json'
    args = dict(
        source='zip',
        snapshot='frozen',
        players_on_pitch=5,
        ranking=str(tmp_path / 'rank.json'),
        cache=str(tmp_path / 'kits.npz'),
    )
    for tag in ('off', 'whole', 'dense', 'additional'):
        cfg.write_text(json.dumps(args | dict(track_review=str(tmp_path / f'kits.residual.{tag}.npz'))))
        with pytest.raises(ValueError, match='feature cache'):
            pass_authors.PassAuthorRequest.load(cfg, tmp_path / 'out.json', package=tmp_path / 'new.zip')


def test_complete_ledger_needs_no_frame_or_embedding_access():
    from types import SimpleNamespace

    rows = [dict(kind='pass', player_id='known', start_xy=None, end_xy=[4, 5])]
    samples = pass_author_proposals.prepare_pass_samples(
        rows, dict(tracks=[], assigned={}), None, [], None, None, None, None, SimpleNamespace(collect=False)
    )
    assert samples.events == [] and samples.gallery is None
