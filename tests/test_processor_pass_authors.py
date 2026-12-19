"""End-to-end packaging with a synthetic match and no downloaded models."""

import json

import pytest

pytest.importorskip('sqlalchemy')
from aifootball import cli  # noqa: E402
from aifootball.analytics import pass_author_proposals  # noqa: E402
from aifootball.analytics.exchange import validate_result  # noqa: E402
from aifootball.processor import pass_authors  # noqa: E402
from aifootball.processor.job import process_job  # noqa: E402
from test_processor_opponents import case  # noqa: E402,F401


def test_staged_processor_and_replay_write_only_private_results(tmp_path, case, monkeypatch):
    job, video, work, cfg = case
    out = tmp_path / 'verified.zip'
    private = out.with_suffix('.pass-authors.json')
    # The synthetic video has no identified participants. Supply a gallery
    # and stop at the model boundary, leaving packaging and replay intact.
    calls = []

    def propose(rows, **options):
        assert options['artifacts'] == work and options['video'] == video
        calls.append(len(rows))
        return [dict(id='possible-replay', stage='core', player_id='fake', replay=False)]

    monkeypatch.setattr(pass_author_proposals, 'propose_pass_authors', propose)
    monkeypatch.setattr(
        pass_authors,
        '_cohort',
        lambda result, snapshot, context, view, opponents: (view['rows'], [{'player_id': 'fake'}]),
    )
    args = [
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
    assert cli.main(args) == 0
    data = json.loads(private.read_bytes())
    result = validate_result(out)
    assert 'ledger' in result.events
    assert data['context']['content_hash'] == result.content_hash
    assert data['mode'] == 'automatic' and data['automatic'] == []
    assert not data['replay_check'] and data['counts'] == {'review': 1}
    assert data['preview']['run_id'] == data['context']['run_id']
    assert private.stat().st_mode & 0o077 == 0
    cfg.write_text(
        json.dumps(json.loads(cfg.read_bytes()) | dict(video=str(video), artifacts=str(work), result=str(out)))
    )
    second = tmp_path / 'again.json'
    repeat = ['pass-authors', '--config', str(cfg), '--out', str(second)]
    assert cli.main(repeat) == 0
    assert json.loads(second.read_bytes()) == data
    assert cli.main(repeat) == 1 and len(calls) == 2
    cfg.write_text(json.dumps(json.loads(cfg.read_bytes()) | dict(review='old.json')))
    with pytest.raises(ValueError, match='pass-authors'):
        pass_authors.PassAuthorRequest.load(cfg, tmp_path / 'new.json', package=out)
    assert cli.main(repeat[:-1] + [str(tmp_path / 'static-api' / 'leak.json')]) == 1


def test_failed_pass_recovery_preserves_previous_zip_and_cleans_new_opponent_result(case, tmp_path, monkeypatch):
    from aifootball.processor.opponents import OpponentRequest

    job, video, work, cfg = case
    out = tmp_path / 'saved.zip'
    out.write_bytes(b'old')

    def fail(*args, **kwargs):
        raise ValueError('no gallery')

    def other(self, **kwargs):
        self.output.write_text('{}')

    monkeypatch.setattr(OpponentRequest, 'save', other)
    monkeypatch.setattr(pass_authors.PassAuthorRequest, 'save', fail)
    with pytest.raises(ValueError, match='no gallery'):
        process_job(job, video, out, artifacts=work, opponent_config=cfg, pass_author_config=cfg)
    assert out.read_bytes() == b'old'
    assert not out.with_suffix('.opponents.json').exists()
    assert not out.with_suffix('.pass-authors.json').exists()


def test_refuse_public_cache_even_when_file_already_exists(case, tmp_path):
    cfg = case[-1]
    cache = tmp_path / 'public' / 'features.npz'
    cache.parent.mkdir()
    cache.write_bytes(b'old')
    cfg.write_text(json.dumps(json.loads(cfg.read_bytes()) | {'cache': str(cache)}))
    with pytest.raises(ValueError, match='публичной'):
        pass_authors.PassAuthorRequest.load(cfg, tmp_path / 'review.json')
