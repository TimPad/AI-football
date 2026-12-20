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
