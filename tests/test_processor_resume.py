import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from aifootball import schemas
from conftest import decoded_times, write_vfr_video, write_video
from test_processor_job import job_package


class Array:
    def __init__(self, values):
        self.values = np.array(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class Predictor:
    calls = 0
    empty = False

    def __init__(self, path):
        pass

    def predict(self, frames, **kwargs):
        type(self).calls += len(frames)
        result = []
        for frame in frames:
            boxes = SimpleNamespace(
                xyxy=Array([] if self.empty else [[80, 30, 105, 90]]),
                cls=Array([] if self.empty else [0]),
                conf=Array([] if self.empty else [0.95]),
            )
            result.append(SimpleNamespace(boxes=boxes))
        return result


def mock_identity_model(monkeypatch):
    import torch

    from aifootball.perception import detect, sports_appearance

    class Encoder(torch.nn.Module):
        def forward(self, batch):
            return batch.new_ones((len(batch), sports_appearance.DIM))

    monkeypatch.setattr(sports_appearance, 'checked_model', lambda models: models / sports_appearance.MODEL_NAME)
    monkeypatch.setattr(sports_appearance, '_load_model', lambda checkpoint: Encoder())
    monkeypatch.setattr(detect, 'pick_device', lambda: 'cpu')


@pytest.fixture
def cv_case(venue, tmp_path, monkeypatch):
    mock_identity_model(monkeypatch)
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=Predictor))
    Predictor.calls = 0
    Predictor.empty = False
    job, _ = job_package(venue, tmp_path)
    video = write_video(tmp_path / 'video.mp4', n_frames=125, fps=1, size=(400, 200))
    models = tmp_path / 'models'
    models.mkdir()
    (models / venue.model).write_bytes(b'synthetic weights')
    from aifootball.processor.workspace import Workspace

    return job, video, models, lambda name: Workspace(tmp_path / name, {'test': 'resume'})


def test_resume_replays_same_tracks_and_skips_completed_yolo(cv_case, monkeypatch):
    from aifootball.processor.cv import run_cv
    from aifootball.processor.workspace import Workspace

    job, video, models, ws = cv_case
    full = run_cv(job, video, ws('full'), models=models)
    decisions = json.loads((full / 'track-decisions.json').read_text())
    assert decisions['identity_version'] == 'v54' and 'motion_repairs' in decisions
    assert (decisions['reid_source'], decisions['kit_source']) == ('sports_osnet', 'video')
    assert decisions['witness_passes'] == ['rev_local']
    assert json.loads((full / 'meta.json').read_text())['identity_version'] == 'v54'
    Predictor.calls = 0
    original = Workspace.put_json

    def interrupt(self, key, value):
        original(self, key, value)
        if key == 'cv:chunk:0':
            raise RuntimeError('power loss')

    monkeypatch.setattr(Workspace, 'put_json', interrupt)
    with pytest.raises(RuntimeError, match='power loss'):
        run_cv(job, video, ws('resumed'), models=models)
    before = Predictor.calls
    monkeypatch.setattr(Workspace, 'put_json', original)
    resumed = run_cv(job, video, ws('resumed'), models=models)
    assert Predictor.calls - before == 65  # frames [60,125); saved first minute is not predicted again
    for name in ('detections', 'tracks', 'state'):
        assert pl.read_parquet(full / f'{name}.parquet').equals(pl.read_parquet(resumed / f'{name}.parquet'))
    assert pl.read_parquet(resumed / 'detections.parquet')['ts'].max() == 124
    assert pl.read_parquet(resumed / 'tracks.parquet')['track_id'].n_unique() == 1
    before = Predictor.calls
    run_cv(job, video, ws('resumed'), models=models)
    assert Predictor.calls == before


def test_empty_detection_chunks_are_completed_not_predicted_again(cv_case):
    from aifootball.processor.cv import run_cv

    job, video, models, ws = cv_case
    Predictor.empty = True
    root = run_cv(job, video, ws('empty'), models=models)
    assert schemas.read(root / 'detections.parquet', 'detections').is_empty()
    assert ws('empty').get_json('cv:chunk:1')['sample_count'] == 60
    assert ws('empty').get_json('cv:chunk:2')['sample_count'] == 5
    # Задание разрешает 10 кадров/с, видео — 1 кадр/с: обработка и проверки идут на частоте видео
    assert json.loads((root / 'meta.json').read_text())['target_fps'] == 1.0
    before = Predictor.calls
    run_cv(job, video, ws('empty'), models=models)
    assert Predictor.calls == before


def test_resumed_cv_rejects_changed_weights(cv_case):
    from aifootball.processor.cv import run_cv

    job, video, models, ws = cv_case
    run_cv(job, video, ws('weights'), models=models)
    next(models.glob('*.pt')).write_bytes(b'different weights')
    with pytest.raises(ValueError, match='fingerprint'):
        run_cv(job, video, ws('weights'), models=models)


def test_corrupted_chunk_is_not_reused(cv_case):
    from aifootball.processor.cv import run_cv

    job, video, models, ws = cv_case
    run_cv(job, video, ws('corrupt'), models=models)
    chunk = next((ws('corrupt').root / 'detections').glob('*.parquet'))
    chunk.write_bytes(b'bad')
    with pytest.raises(ValueError, match='chunk'):
        run_cv(job, video, ws('corrupt'), models=models)


def test_vfr_recording_with_dropped_leading_frames_completes_and_resumes_identically(cv_case, tmp_path, monkeypatch):
    """Загрузка трансляции: шаг кадров плавает, в начале файла кадры с отрицательной меткой.

    Детекция доходит до конца записи, время кадров — метки декодированных кадров, а продолжение после сбоя
    даёт те же номера и время, что проход от начала.
    """
    from aifootball.processor.cv import run_cv
    from aifootball.processor.workspace import Workspace

    job, _, models, ws = cv_case
    video = write_vfr_video(tmp_path / 'vfr.mp4')
    times = decoded_times(video)
    full = run_cv(job, video, ws('full'), models=models)
    detections = pl.read_parquet(full / 'detections.parquet').sort('frame_id')
    assert detections['frame_id'].to_list() == list(range(len(times)))
    assert detections['ts'].to_list() == pytest.approx(times, abs=1e-6)
    original = Workspace.put_json

    def interrupt(self, key, value):
        original(self, key, value)
        if key == 'cv:chunk:0':
            raise RuntimeError('power loss')

    monkeypatch.setattr(Workspace, 'put_json', interrupt)
    with pytest.raises(RuntimeError, match='power loss'):
        run_cv(job, video, ws('resumed'), models=models)
    monkeypatch.setattr(Workspace, 'put_json', original)
    Predictor.calls = 0
    resumed = run_cv(job, video, ws('resumed'), models=models)
    assert Predictor.calls == sum(t >= 60 for t in times)
    for name in ('detections', 'tracks'):
        assert pl.read_parquet(full / f'{name}.parquet').equals(pl.read_parquet(resumed / f'{name}.parquet'))


def test_range_sampler_keeps_global_ids_and_original_grid(tmp_path):
    from aifootball.perception.frames import iter_frames

    video = write_video(tmp_path / 'fps.mp4', n_frames=253, fps=25)
    full = [(fid, ts) for fid, ts, _ in iter_frames(video, 10)]
    ranged = [(fid, ts) for fid, ts, _ in iter_frames(video, 10, start_ms=1234, end_ms=9001)]
    assert ranged == [(fid, ts) for fid, ts in full if 1.234 <= ts < 9.001]


def test_batches_record_empty_frames_and_preserve_time(cv_case):
    from aifootball.perception.detect import detect_batches
    from aifootball.processor.job import read_job
    from aifootball.venue import load_venue

    job, video, models, ws = cv_case
    Predictor.empty = True
    venue_root = ws('venue').root
    for name, raw in read_job(job).files.items():
        (venue_root / name).write_bytes(raw)
    venue = load_venue(venue_root)
    batches = list(detect_batches(video, venue, models / venue.model, batch_size=16, start_ms=60000))
    assert sum(len(batch.frame_ids) for batch in batches) == 65
    assert batches[0].frame_ids[0] == 60 and batches[0].timestamps[0] == 60
    assert all(batch.detections.is_empty() for batch in batches)


def test_real_process_exit_releases_lock_and_keeps_committed_chunk(cv_case):
    from aifootball.processor.cv import run_cv

    job, video, models, ws = cv_case
    root = ws('process-exit').root
    script = """
import sys,os
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path('tests').resolve()))
from test_processor_resume import Predictor
from aifootball.perception import sports_appearance
sports_appearance.checked_model=lambda models: models/sports_appearance.MODEL_NAME
sys.modules['ultralytics']=SimpleNamespace(YOLO=Predictor)
from aifootball.processor.workspace import Workspace
from aifootball.processor.cv import run_cv
original=Workspace.put_json
def interrupted(self,key,value):
    original(self,key,value)
    if key=='cv:chunk:0':os._exit(23)
Workspace.put_json=interrupted
run_cv(Path(sys.argv[1]),Path(sys.argv[2]),Workspace(Path(sys.argv[4]),{'test':'resume'}),models=Path(sys.argv[3]))
"""
    result = subprocess.run(
        [sys.executable, '-c', script, str(job), str(video), str(models), str(root)], capture_output=True, text=True
    )
    assert result.returncode == 23, result.stderr
    assert ws('process-exit').get_json('cv:chunk:0')['sample_count'] == 60
    Predictor.calls = 0
    output = run_cv(job, video, ws('process-exit'), models=models)
    assert Predictor.calls == 65
    assert schemas.read(output / 'tracks.parquet', 'tracks')['track_id'].n_unique() == 1


def test_existing_process_job_still_packages_contract_v1(cv_case, tmp_path):
    from aifootball.analytics.exchange import validate_result
    from aifootball.processor.job import process_job

    job, video, models, _ = cv_case
    output = process_job(job, video, tmp_path / 'result.zip', models=models)
    result = validate_result(output)
    assert result.manifest['contract_version'] == '1'
    assert result.manifest['source_video']['duration_s'] == 125
    assert Predictor.calls == 125


@pytest.mark.parametrize('requested', [f'v{generation}' for generation in range(44, 55)])
def test_identity_opt_in_reuses_only_detections_and_keeps_version_on_repackage(cv_case, tmp_path, requested):
    from aifootball.cli import main

    job, video, models, _ = cv_case
    work = tmp_path / 'work'
    artifacts = work / 'artifacts'
    common = ['process-job', '--job', str(job), '--video', str(video), '--models', str(models)]
    default = tmp_path / 'default.zip'
    upgraded = tmp_path / f'{requested}.zip'
    repacked = tmp_path / 'repacked.zip'
    assert main([*common, '--work-dir', str(work), '--output', str(default)]) == 0
    assert Predictor.calls == 125
    assert (
        main([*common, '--work-dir', str(work), '--resume', '--identity-version', requested, '--output', str(upgraded)])
        == 0
    )
    journal = json.loads((artifacts / 'track-decisions.json').read_text())
    assert journal['identity_version'] == requested
    assert (journal['reid_source'], journal['kit_source']) == ('sports_osnet', 'video')
    assert journal['witness_passes'] == ['rev_local']
    assert 'motion_repairs' in journal and 'keeper_repairs' in journal and 'keeper_reasons' in journal
    generation = int(requested[1:])
    assert ('keeper_roles' in journal) == (generation >= 45)
    assert ('keeper_recovery' in journal) == (generation >= 46)
    assert ('keeper_intervals' in journal) == (generation >= 47)
    assert ('keeper_edges' in journal) == (generation >= 48)
    assert ('keeper_context' in journal) == (generation >= 49)
    assert ('keeper_paths' in journal) == (generation >= 50)
    assert ('keeper_crossings' in journal) == (generation >= 51)
    assert ('keeper_sequences' in journal) == (generation >= 52)
    assert ('keeper_sequence_reasons' in journal) == (generation >= 52)
    assert ('field_exchanges' in journal) == (generation >= 53)
    assert ('field_exchange_reasons' in journal) == (generation >= 53)
    assert ('contact_recoveries' in journal) == (generation >= 54)
    assert ('contact_recovery_reasons' in journal) == (generation >= 54)
    for name in ('meta.json', 'track-sources.json'):
        assert json.loads((artifacts / name).read_text())['identity_version'] == requested
    assert main([*common, '--artifacts', str(artifacts), '--output', str(repacked)]) == 0
    for package, version in ((default, 'v54'), (upgraded, requested), (repacked, requested)):
        sidecar = package.with_name(package.name + '.track-groups.json')
        assert json.loads(sidecar.read_text())['identity_version'] == version
    assert Predictor.calls == 125


def test_understand_cli_packages_v2_and_scope_change_reuses_cv(cv_case, tmp_path, monkeypatch):
    import aifootball.processor.qwen as qwen
    from aifootball.analytics.exchange import validate_result
    from aifootball.processor.job import process_job
    from test_understanding_processor import Client

    job, video, models, _ = cv_case
    client = Client()
    monkeypatch.setattr(qwen.QwenConfig, 'from_env', classmethod(lambda cls: client.config))
    monkeypatch.setattr(qwen, 'QwenClient', lambda config: client)
    work = tmp_path / 'cli-work'
    first = validate_result(
        process_job(
            job,
            video,
            tmp_path / 'first.zip',
            models=models,
            understand=True,
            work_dir=work,
            vlm_mode='frames',
            analysis_scope='unknown',
        )
    )
    assert first.manifest['contract_version'] == '2'
    assert first.understanding['source']['analysis_scope'] == 'unknown'
    predictions = Predictor.calls
    requests = sum(client.calls.values())
    second = validate_result(
        process_job(
            job,
            video,
            tmp_path / 'second.zip',
            models=models,
            understand=True,
            work_dir=work,
            resume=True,
            vlm_mode='frames',
            analysis_scope='unknown',
        )
    )
    assert sum(client.calls.values()) == requests and Predictor.calls == predictions
    third = validate_result(
        process_job(
            job,
            video,
            tmp_path / 'third.zip',
            models=models,
            understand=True,
            work_dir=work,
            resume=True,
            vlm_mode='frames',
            analysis_scope='highlights',
        )
    )
    assert third.understanding['source']['analysis_scope'] == 'highlights'
    assert sum(client.calls.values()) > requests and Predictor.calls == predictions
    assert second.report == third.report


def test_understand_off_does_not_read_api_configuration(cv_case, tmp_path, monkeypatch):
    import aifootball.processor.qwen as qwen
    from aifootball.processor.job import process_job

    def forbidden(cls):
        raise AssertionError('API configuration must stay unused')

    monkeypatch.setattr(qwen.QwenConfig, 'from_env', classmethod(forbidden))
    job, video, models, _ = cv_case
    assert process_job(job, video, tmp_path / 'plain.zip', models=models).exists()
