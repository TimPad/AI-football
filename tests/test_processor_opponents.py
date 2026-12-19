"""Private opponent processing on a real synthetic ZIP. No external weights, service or DB."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from aifootball import cli, schemas
from aifootball.analytics.exchange import validate_result
from aifootball.processor import cv, opponents
from aifootball.processor.job import package_result, process_job
from conftest import write_video
from report_fixtures import synthetic_match
from test_processor_events import _artifacts, _pass
from test_processor_job import job_package


@pytest.fixture
def case(tmp_path, venue, monkeypatch):
    # The movement check rejects missing frames, so positions and detections need the same cadence.
    monkeypatch.setattr('report_fixtures.FPS', 15.0)
    job, contract = job_package(venue, tmp_path)
    video = write_video(tmp_path / 'clip.mp4', n_frames=1050, fps=15, size=(400, 200))
    state, tracks = synthetic_match(seconds=65, sprint=False)
    work = _artifacts(tmp_path, _pass, seconds=65, fps=15)
    schemas.write(state, work / 'state.parquet', 'state')
    schemas.write(tracks, work / 'tracks.parquet', 'tracks')
    meta = json.loads((work / 'meta.json').read_bytes())
    meta.update(
        frame_height=200,
        video_s=70,
        camera_profile_id=contract['context']['camera']['id'],
        source_sha256=sha256(video.read_bytes()).hexdigest(),
        context_hash=contract['context_hash'],
    )
    (work / 'meta.json').write_text(json.dumps(meta))
    source = package_result(job, video, work, tmp_path / 'original.zip')
    package = validate_result(source)
    snapshot = tmp_path / 'frozen.json'
    snapshot.write_text(
        json.dumps(
            dict(
                match_id=contract['match_id'],
                video=package.manifest['source_video'],
                side_map={'A': 'home', 'B': 'away'},
                tracks=package.tracks['tracks'],
                splits=[],
                assigned={},
                lineup=[],
                protocol=[],
            )
        )
    )
    weights = tmp_path / 'ocr.onnx'
    weights.write_bytes(b'fake')
    cfg = tmp_path / 'config.json'
    cfg.write_text(
        json.dumps(
            dict(
                match='A-B',
                team='B',
                side='away',
                players_on_pitch=5,
                snapshot=str(snapshot),
                source=str(source),
                ocr_model=str(weights),
                hf_cache=str(tmp_path),
                result='stale.zip',
                video='stale.mp4',
                artifacts='stale',
            )
        )
    )
    return job, video, work, cfg


@pytest.mark.parametrize('reuse', [True, False])
def test_processor_binds_private_ids_to_the_staged_zip_and_replays_identically(case, tmp_path, monkeypatch, reuse):
    job, video, work, cfg = case
    out = tmp_path / 'package.zip'
    private = tmp_path / ('elsewhere/players.json' if reuse else 'package.opponents.json')
    calls = []

    def cv_run(path, recording, workspace, **kw):
        assert (path, recording) == (job, video)
        calls.append('tracking')
        return work

    def fake_features(config, source):
        assert Path(config['video']) == video and Path(config['artifacts']) == work
        calls.append('features')
        return opponents.analyse(config, source, (), None, [])

    def windows(tracks, **kw):
        assert {1, 2, 3} <= tracks.keys()
        return [dict(track_id=i, start_ms=i * 1000, end_ms=i * 1000 + 900, mode=1) for i in [1, 2, 3]], {}

    monkeypatch.setattr(cv, 'run_cv', cv_run)
    monkeypatch.setattr(opponents, '_infer', fake_features)
    monkeypatch.setattr(opponents, 'propose', windows)
    args = [
        'process-job',
        '--job',
        str(job),
        '--video',
        str(video),
        '--output',
        str(out),
        '--opponent-config',
        str(cfg),
    ]
    if reuse:
        args += ['--artifacts', str(work), '--opponent-output', str(private)]
    assert cli.main(args) == 0
    assert calls == (['features'] if reuse else ['tracking', 'features'])
    result = validate_result(out)
    assert 'ledger' in result.events
    doc = json.loads(private.read_bytes())
    for key in ('match_id', 'run_id'):
        assert doc[key] == result.manifest[key]
    assert doc['content_hash'] == result.content_hash
    assert doc['diagnostics']['source_sha256'] == result.manifest['source_video']['sha256']
    assert doc['snapshot_sha256'] == sha256((tmp_path / 'frozen.json').read_bytes()).hexdigest()
    assert doc['players_on_pitch'] == 5
    assert doc['view']['run_id'] == doc['evidence']['run_id'] == doc['run_id']
    [alias] = doc['evidence']['aliases']
    assert doc['movement']['state_sha256'] == sha256((work / 'state.parquet').read_bytes()).hexdigest()
    movement = doc['movement']['players'][alias['player_id']]
    assert movement['metrics']['observed_s'] == pytest.approx(2.6, abs=0.005)
    assert movement['period_metrics']['1']['distance_m'] > 0
    assert alias['side'] == 'away' and alias['display_name'].startswith('Игрок ID-')
    assert all(alias['player_id'].encode() not in raw for raw in result.files.values())
    assert private.stat().st_mode & 0o077 == 0
    old_zip = out.read_bytes()
    cfg.write_text(
        json.dumps(json.loads(cfg.read_bytes()) | dict(result=str(out), video=str(video), artifacts=str(work)))
    )
    second = tmp_path / 'replay.json'
    repeat = ['opponent-ids', '--config', str(cfg), '--out', str(second)]
    assert cli.main(repeat) == 0
    assert json.loads(second.read_bytes()) == doc
    assert cli.main(repeat) == 1
    assert calls.count('features') == 2 and out.read_bytes() == old_zip
    meta = work / 'meta.json'
    meta.write_text(json.dumps(json.loads(meta.read_bytes()) | {'camera_profile_id': 'other'}))
    with pytest.raises(ValueError, match='Mismatched artifacts'):
        opponents.inputs(json.loads(cfg.read_bytes()))


def test_private_failure_does_not_replace_valid_inputs_or_leave_sidecar(case, tmp_path, monkeypatch):
    job, video, work, cfg = case
    out = tmp_path / 'previous.zip'
    out.write_bytes(b'owned-by-user')

    def failed(*args):
        raise ValueError('failed-inference')

    monkeypatch.setattr(opponents, '_infer', failed)
    with pytest.raises(ValueError, match='failed-inference'):
        process_job(job, video, out, artifacts=work, opponent_config=cfg)
    assert out.read_bytes() == b'owned-by-user'
    assert not list(tmp_path.glob('*.tmp')) and not (tmp_path / 'previous.opponents.json').exists()
    source = tmp_path / 'original.zip'
    with pytest.raises(ValueError, match='разные пути'):
        process_job(job, video, source, artifacts=work, opponent_config=cfg)
    config = json.loads(cfg.read_bytes()) | dict(result=str(source), video=str(video), artifacts=str(work))
    with pytest.raises(ValueError, match='журнал'):
        opponents.inputs(config)


@pytest.mark.parametrize(
    'folder', ['public', 'static-site', 'static-api/20260101', 'dist', 'dist-static', 'release/assets']
)
def test_private_json_cannot_be_written_under_public_roots_or_aliases(folder, tmp_path):
    root = tmp_path / folder
    root.mkdir(parents=True)
    (tmp_path / 'release/static-api').mkdir(parents=True)
    alias = tmp_path / 'alias'
    alias.symlink_to(root, target_is_directory=True)
    for path in (root, alias):
        with pytest.raises(ValueError, match='публичной'):
            opponents.write_private(path / 'private.json', {'private': True})
    assert not (root / 'private.json').exists()


def test_sidecar_is_exclusive_and_never_partially_visible(tmp_path):
    out = tmp_path / 'stats.json'
    with pytest.raises(ValueError):
        opponents.write_private(out, {'invalid': float('nan')})
    assert not list(tmp_path.iterdir())
    opponents.write_private(out, {'ok': True})
    with pytest.raises(FileExistsError):
        opponents.write_private(out, {'ok': False})
    assert json.loads(out.read_bytes()) == {'ok': True}
    with pytest.raises(ValueError, match='--opponent-config'):
        process_job('job.zip', 'game.mp4', 'result.zip', opponent_output='private.json')
