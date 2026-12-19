"""Queue uploaded videos and process them with the same exchange contract as external ZIPs."""

import logging
import os
import shutil
import time
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from aifootball.analytics.exchange import ExchangeError, validate_result
from aifootball.service.analysis.imports import import_result
from aifootball.service.analysis.jobs import create_job, export_job
from aifootball.service.analysis.models import AnalysisJob, AnalysisRun, AnalysisVideoTask
from aifootball.service.analysis.review_frames import review_folder
from aifootball.service.analysis.storage import limits
from aifootball.service.common import get_entity
from aifootball.service.errors import DomainError
from aifootball.service.matches.models import Match

WORKER_LOCK = 0x4149464F4F545649
ACTIVE = ('queued', 'processing')
logger = logging.getLogger(__name__)


def spool(settings):
    return settings.attachment_root / 'video-queue'


def latest_video(db, mid):
    return db.scalar(
        select(AnalysisVideoTask)
        .where(AnalysisVideoTask.match_id == mid)
        .order_by(AnalysisVideoTask.created_at.desc(), AnalysisVideoTask.id.desc())
        .limit(1)
    )


def queue_video(db, settings, mid, actor_id, request_id, file):
    root = spool(settings)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = None
    try:
        with TemporaryDirectory(dir=root) as temp:
            staged = Path(temp) / 'recording.mp4'
            digest, size = sha256(), 0
            with staged.open('wb') as destination:
                for block in iter(lambda: file.read(1024 * 1024), b''):
                    if size == 0 and block[4:8] != b'ftyp':
                        raise DomainError('video_format', 'Выберите запись в формате MP4')
                    size += len(block)
                    if size > settings.analysis_video_limit:
                        raise DomainError('size', 'Видео превышает допустимый размер', status=413)
                    digest.update(block)
                    destination.write(block)
            if not size:
                raise DomainError('video_format', 'Файл пуст')
            with db.begin():
                get_entity(db, Match, mid, lock=True)
                old = db.scalar(
                    select(AnalysisVideoTask).where(
                        AnalysisVideoTask.match_id == mid, AnalysisVideoTask.request_id == request_id
                    )
                )
                if old:
                    if old.video_hash != digest.hexdigest() or old.actor_id != actor_id:
                        raise DomainError(
                            'idempotency_conflict', 'Ключ уже использован для другой загрузки', status=409
                        )
                    return old.id
                latest = latest_video(db, mid)
                if latest is not None and latest.status in ACTIVE:
                    raise DomainError('video_processing', 'Запись этого матча уже обрабатывается', status=409)
                task_id = uuid4()
                job = create_job(db, mid, actor_id, uuid5(NAMESPACE_URL, f'aifootball:video-job:{task_id}'))
                target = root / str(task_id)
                target.mkdir(mode=0o700)
                staged.replace(target / staged.name)
                db.add(
                    AnalysisVideoTask(
                        id=task_id,
                        match_id=mid,
                        job_id=UUID(job['id']),
                        actor_id=actor_id,
                        request_id=request_id,
                        video_hash=digest.hexdigest(),
                        status='queued',
                    )
                )
            return task_id
    except Exception:
        if target is not None:
            shutil.rmtree(target, ignore_errors=True)
        raise


def process_next_video(engine, settings, process):
    """Run one job. A restarted worker restarts the interrupted job from its staged upload."""
    with engine.connect().execution_options(isolation_level='AUTOCOMMIT') as lock:
        # Two int keys use a separate PostgreSQL advisory-lock namespace from request UUIDs.
        acquire = select(func.pg_try_advisory_lock(WORKER_LOCK >> 32, WORKER_LOCK & 0xFFFFFFFF))
        if not lock.scalar(acquire):
            return False
        try:
            return _process_next(engine, settings, process)
        finally:
            lock.execute(select(func.pg_advisory_unlock(WORKER_LOCK >> 32, WORKER_LOCK & 0xFFFFFFFF)))


def _process_next(engine, settings, process):
    with Session(engine, expire_on_commit=False) as db, db.begin():
        task = db.scalar(
            select(AnalysisVideoTask)
            .where(AnalysisVideoTask.status.in_(ACTIVE))
            .order_by(AnalysisVideoTask.created_at, AnalysisVideoTask.id)
            .limit(1)
        )
        if task is None:
            return False
        task.status = 'processing'
        job = get_entity(db, AnalysisJob, task.job_id)
    folder = spool(settings) / str(task.id)
    work = folder / 'work'
    created = []
    try:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(mode=0o700)
        package, output = work / 'job.zip', work / 'result.zip'
        package.write_bytes(export_job(job, settings.attachment_root))
        process(package, folder / 'recording.mp4', output)
        result = validate_result(output, limits(settings))
        with Session(engine) as db, db.begin():
            row = get_entity(db, AnalysisVideoTask, task.id)
            imported = import_result(
                db, task.match_id, task.actor_id, task.id, result, settings.attachment_root, created
            )
            row.run_id = UUID(imported['id'])
            coordinates = work / 'processor' / 'artifacts' / 'tracks.parquet'
            if coordinates.is_file():
                run = get_entity(db, AnalysisRun, row.run_id)
                review = review_folder(settings.attachment_root, run.storage_key)
                review.mkdir(parents=True, exist_ok=True, mode=0o700)
                for origin, target in (
                    (coordinates, review / 'tracks.parquet'),
                    (coordinates.with_name('state.parquet'), review / 'state.parquet'),
                    (folder / 'recording.mp4', review / f'{row.video_hash}.mp4'),
                ):
                    if origin.is_file() and not target.exists():
                        os.link(origin, target)
                        created.append(target)
            row.status = 'ready'
    except Exception as exc:
        for path in created:
            path.unlink(missing_ok=True)
        logger.exception('Video processing failed for task %s', task.id)
        with Session(engine) as db, db.begin():
            row = get_entity(db, AnalysisVideoTask, task.id)
            row.status = 'failed'
            row.error = (
                exc.message
                if isinstance(exc, DomainError)
                else str(exc)
                if isinstance(exc, ExchangeError)
                else 'Не удалось обработать запись. Проверьте файл, камеру и настройки процессора.'
            )[:500]
    shutil.rmtree(folder, ignore_errors=True)
    return True


def cleanup_finished_videos(engine, settings):
    root = spool(settings)
    if not root.is_dir():
        return
    tasks = {}
    for folder in root.iterdir():
        if folder.is_dir():
            try:
                tasks[UUID(folder.name)] = folder
            except ValueError:
                continue
    if not tasks:
        return
    with Session(engine) as db:
        finished = list(
            db.scalars(
                select(AnalysisVideoTask.id).where(
                    AnalysisVideoTask.id.in_(tasks), AnalysisVideoTask.status.in_(('ready', 'failed'))
                )
            )
        )
    for tid in finished:
        shutil.rmtree(tasks[tid], ignore_errors=True)


def main():
    from aifootball.processor.job import process_job
    from aifootball.service.config import Settings
    from aifootball.service.db import make_engine

    settings = Settings()
    if not settings.analysis_video_enabled:
        raise SystemExit('Установите ANALYSIS_VIDEO_ENABLED=true для запуска обработчика.')
    logging.basicConfig(level=logging.INFO)
    engine = make_engine(settings.database_url)
    cleanup_finished_videos(engine, settings)

    def process(job, video, output):
        process_job(
            job,
            video,
            output,
            work_dir=output.parent / 'processor',
            models=settings.analysis_video_models,
            tracker=settings.analysis_video_tracker,
            ball_model=settings.analysis_ball_model,
            scoreboard=settings.analysis_scoreboard,
            goal_ball_model=settings.analysis_goal_ball_model,
            experimental_possession=settings.analysis_video_action_ledger,
        )

    while True:
        if not process_next_video(engine, settings, process):
            time.sleep(3)


if __name__ == '__main__':
    main()
