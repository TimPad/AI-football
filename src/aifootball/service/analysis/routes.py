from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, File, Header, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile as MultipartFile

from aifootball.analytics.exchange import ExchangeError, validate_result
from aifootball.service.analysis.commands import mutate
from aifootball.service.analysis.imports import import_result
from aifootball.service.analysis.jobs import create_job, export_job
from aifootball.service.analysis.models import AnalysisJob, AnalysisRun, AnalysisVideoTask
from aifootball.service.analysis.queries import (
    get_player_history,
    get_public_analysis,
    match_analysis,
    run_moments,
    run_view,
)
from aifootball.service.analysis.review_frames import (
    PAINT_FRAMES,
    read_action_frames,
    read_moment_frames,
    read_paint_frames,
    read_review_frames,
    read_review_thumb,
    read_track_boxes,
    read_track_glimpse,
    source_for_review,
)
from aifootball.service.analysis.schemas import (
    AssignmentsUpdate,
    HybridPreview,
    HybridUpdate,
    IdentityAuditView,
    JobCreate,
    JobView,
    MomentFrames,
    Overview,
    PaintFrames,
    PlayerHistoryView,
    PointerMutation,
    PublicAnalysis,
    ReviewFramePage,
    ReviewTrackBoxes,
    RunMoments,
    RunView,
    TrackGlimpse,
    TrackGroupUpdate,
    TrackJoinUpdate,
    TrackPaintUpdate,
    TrackSplitUpdate,
    VideoQueueView,
    VideoTaskView,
)
from aifootball.service.analysis.storage import limits, read_file, read_storyboard, read_upload
from aifootball.service.analysis.video import latest_video, queue_video
from aifootball.service.auth.security import require_admin, require_analytics_admin, require_analytics_reader
from aifootball.service.common import get_entity
from aifootball.service.db import get_session
from aifootball.service.errors import DomainError
from aifootball.service.matches.models import Match

router = APIRouter()

from aifootball.service.analysis.queue import AnalysisQueueItem, QueueStage, analysis_queue  # noqa: E402
from aifootball.service.views import Page  # noqa: E402


@router.get(
    '/tournaments/{tid}/analysis-queue',
    response_model=Page[AnalysisQueueItem],
    dependencies=[Depends(require_analytics_reader)],
)
def tournament_queue(
    tid: UUID,
    status: QueueStage | None = None,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_session),
):
    return analysis_queue(db, tid, status, offset, limit)


@router.post('/matches/{mid}/analysis/jobs', response_model=JobView)
def job(mid: UUID, data: JobCreate, admin=Depends(require_analytics_admin), db: Session = Depends(get_session)):
    with db.begin():
        return create_job(db, mid, admin.id, data.request_id)


@router.get('/matches/{mid}/analysis/jobs/{jid}/package', dependencies=[Depends(require_admin)])
def package(mid: UUID, jid: UUID, request: Request, db: Session = Depends(get_session)):
    job = get_entity(db, AnalysisJob, jid)
    if job.match_id != mid:
        raise DomainError('not_found', 'Задание не найдено', status=404)
    return Response(
        export_job(job, request.app.state.settings.attachment_root),
        media_type='application/zip',
        headers={'Content-Disposition': f'attachment; filename="job-{jid}.zip"', 'Cache-Control': 'private, no-store'},
    )


@router.get(
    '/matches/{mid}/analysis/videos', response_model=VideoQueueView, dependencies=[Depends(require_analytics_reader)]
)
def video_queue(mid: UUID, request: Request, db: Session = Depends(get_session)):
    get_entity(db, Match, mid)
    settings = request.app.state.settings
    return {
        'enabled': settings.analysis_video_enabled,
        'max_bytes': settings.analysis_video_limit,
        'task': latest_video(db, mid),
    }


@router.post(
    '/matches/{mid}/analysis/videos',
    response_model=VideoTaskView,
    status_code=202,
    openapi_extra={
        'requestBody': {
            'required': True,
            'content': {
                'multipart/form-data': {
                    'schema': {
                        'type': 'object',
                        'required': ['file'],
                        'properties': {'file': {'type': 'string', 'format': 'binary'}},
                    }
                }
            },
        }
    },
)
async def video_upload(
    mid: UUID,
    request: Request,
    request_id: UUID = Header(alias='X-Request-ID'),
    admin=Depends(require_analytics_admin),
    db: Session = Depends(get_session),
):
    settings = request.app.state.settings
    if not settings.analysis_video_enabled:
        raise DomainError('video_disabled', 'Загрузка видео недоступна. Можно импортировать ZIP.', status=503)

    # Authorize the request before starting to spool a large recording.
    async with request.form(max_files=1, max_fields=0) as form:
        recording = form.get('file')
        if not isinstance(recording, MultipartFile):
            raise DomainError('video_format', 'Выберите запись в формате MP4')
        task_id = await run_in_threadpool(queue_video, db, settings, mid, admin.id, request_id, recording.file)
    return await run_in_threadpool(get_entity, db, AnalysisVideoTask, task_id)


@router.post('/matches/{mid}/analysis/imports', response_model=RunView)
def upload(
    mid: UUID,
    request: Request,
    file: UploadFile = File(),
    request_id: UUID = Header(alias='X-Request-ID'),
    admin=Depends(require_analytics_admin),
    db: Session = Depends(get_session),
):
    settings = request.app.state.settings
    try:
        result = validate_result(read_upload(file.file, settings), limits(settings))
    except ExchangeError as exc:
        raise DomainError('analysis_package', str(exc)) from exc
    created = []
    with db.begin():
        try:
            return import_result(db, mid, admin.id, request_id, result, settings.attachment_root, created)
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise


@router.get('/matches/{mid}/analysis', response_model=Overview, dependencies=[Depends(require_admin)])
def overview(mid: UUID, db: Session = Depends(get_session)):
    return match_analysis(db, mid)


def scoped_run(db, mid, rid, *, lock=False):
    run = get_entity(db, AnalysisRun, rid, lock=lock)
    if run.match_id != mid:
        raise DomainError('not_found', 'Отчёт не найден', status=404)
    return run


def review_track(run, tid):
    track = next((item for item in run.tracks['tracks'] if item['track_id'] == tid), None)
    if track is None:
        raise DomainError('not_found', 'Трек не найден', status=404)
    return track


@router.get('/matches/{mid}/analysis/runs/{rid}', response_model=RunView, dependencies=[Depends(require_admin)])
def detail(mid: UUID, rid: UUID, request: Request, db: Session = Depends(get_session)):
    return run_view(db, scoped_run(db, mid, rid), request.app.state.settings.attachment_root)


@router.get(
    '/matches/{mid}/analysis/runs/{rid}/moments', response_model=RunMoments, dependencies=[Depends(require_admin)]
)
def moments(mid: UUID, rid: UUID, db: Session = Depends(get_session)):
    return run_moments(db, scoped_run(db, mid, rid))


@router.get('/matches/{mid}/analysis/runs/{rid}/thumbs/{tid}', dependencies=[Depends(require_admin)])
def thumbnail(mid: UUID, rid: UUID, tid: int, request: Request, db: Session = Depends(get_session)):
    run = scoped_run(db, mid, rid)
    settings = request.app.state.settings
    track = next((t for t in run.tracks['tracks'] if t['track_id'] == tid), None)
    if track and track.get('thumb'):
        image = read_file(settings.attachment_root, run.storage_key, track['thumb'])
    elif track and track.get('split_from') is not None:
        # У частей разреза кадра в пакете нет: вырезать из записи по рамкам исходного трека.
        image = read_review_thumb(settings, run, track)
    else:
        image = None
    if image is None:
        raise DomainError('not_found', 'Миниатюра не найдена', status=404)
    return Response(
        image,
        media_type='image/jpeg',
        headers={'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff'},
    )


@router.get('/matches/{mid}/analysis/runs/{rid}/track-storyboards/{tid}', dependencies=[Depends(require_admin)])
def storyboard(mid: UUID, rid: UUID, tid: int, request: Request, db: Session = Depends(get_session)):
    run = scoped_run(db, mid, rid)
    if not any(track['track_id'] == tid for track in run.tracks['tracks']):
        raise DomainError('not_found', 'Трек не найден', status=404)
    image = read_storyboard(request.app.state.settings.attachment_root, run.storage_key, tid)
    headers = {'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff'}
    return (
        Response(image, media_type='image/jpeg', headers=headers)
        if image
        else Response(status_code=204, headers=headers)
    )


@router.get(
    '/matches/{mid}/analysis/runs/{rid}/action-frames/{action_id}',
    response_model=MomentFrames | None,
    dependencies=[Depends(require_analytics_reader)],
)
def action_frames(
    mid: UUID, rid: UUID, action_id: UUID, request: Request, response: Response, db: Session = Depends(get_session)
):
    run = scoped_run(db, mid, rid)
    response.headers['Cache-Control'] = 'private, no-store'
    return read_action_frames(request.app.state.settings, run, str(action_id))


@router.get(
    '/matches/{mid}/analysis/runs/{rid}/moment-frames',
    response_model=MomentFrames | None,
    dependencies=[Depends(require_analytics_reader)],
)
def moment_frames(
    mid: UUID,
    rid: UUID,
    request: Request,
    response: Response,
    t: float = Query(ge=0, le=86400),
    db: Session = Depends(get_session),
):
    run = scoped_run(db, mid, rid)
    response.headers['Cache-Control'] = 'private, no-store'
    return read_moment_frames(request.app.state.settings, run, t)


@router.get(
    '/matches/{mid}/analysis/runs/{rid}/track-glimpse/{tid}',
    response_model=TrackGlimpse | None,
    dependencies=[Depends(require_analytics_reader)],
)
def track_glimpse(
    mid: UUID, rid: UUID, tid: int, request: Request, response: Response, db: Session = Depends(get_session)
):
    run = scoped_run(db, mid, rid)
    response.headers['Cache-Control'] = 'private, no-store'
    return read_track_glimpse(request.app.state.settings, run, review_track(run, tid))


@router.get(
    '/matches/{mid}/analysis/runs/{rid}/track-frames/{tid}',
    response_model=ReviewFramePage | None,
    dependencies=[Depends(require_analytics_reader)],
)
def track_frames(
    mid: UUID,
    rid: UUID,
    tid: int,
    request: Request,
    response: Response,
    page: int = Query(default=1, ge=1),
    dense: bool = False,
    near_s: float | None = Query(default=None, ge=0, le=86400),
    db: Session = Depends(get_session),
):
    run = scoped_run(db, mid, rid)
    response.headers['Cache-Control'] = 'private, no-store'
    return read_review_frames(request.app.state.settings, run, review_track(run, tid), page, dense, near_s)


@router.get(
    '/matches/{mid}/analysis/runs/{rid}/track-paint-frames/{tid}',
    response_model=PaintFrames | None,
    dependencies=[Depends(require_analytics_reader)],
)
def track_paint_frames(
    mid: UUID,
    rid: UUID,
    tid: int,
    request: Request,
    response: Response,
    limit: int = Query(default=PAINT_FRAMES, ge=12, le=PAINT_FRAMES),
    db: Session = Depends(get_session),
):
    # limit меньше 96 — для длинной цепочки склейки: кадров всей цепочки на экране не больше нескольких сотен.
    run = scoped_run(db, mid, rid)
    response.headers['Cache-Control'] = 'private, no-store'
    return read_paint_frames(request.app.state.settings, run, review_track(run, tid), limit)


@router.get(
    '/matches/{mid}/analysis/runs/{rid}/track-boxes/{tid}',
    response_model=ReviewTrackBoxes | None,
    dependencies=[Depends(require_analytics_reader)],
)
def track_boxes(
    mid: UUID, rid: UUID, tid: int, request: Request, response: Response, db: Session = Depends(get_session)
):
    run = scoped_run(db, mid, rid)
    response.headers['Cache-Control'] = 'private, no-store'
    return read_track_boxes(request.app.state.settings, run, review_track(run, tid))


@router.get(
    '/matches/{mid}/analysis/runs/{rid}/source-video',
    dependencies=[Depends(require_analytics_reader)],
    response_class=FileResponse,
)
def source_video(mid: UUID, rid: UUID, request: Request, db: Session = Depends(get_session)):
    run = scoped_run(db, mid, rid)
    path = source_for_review(request.app.state.settings, run)
    if path is None:
        raise DomainError('not_found', 'Откройте исходную запись матча с компьютера', status=404)
    return FileResponse(
        path,
        media_type='video/mp4',
        headers={'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff'},
    )


@router.get(
    '/matches/{mid}/analysis/runs/{rid}/identity-audit',
    response_model=IdentityAuditView,
    dependencies=[Depends(require_analytics_reader)],
)
def identity_audit(
    mid: UUID,
    rid: UUID,
    request: Request,
    response: Response,
    revision: int = Query(ge=0),
    db: Session = Depends(get_session),
):
    from aifootball.service.analysis.identity_audit import audit

    run = scoped_run(db, mid, rid)
    response.headers['Cache-Control'] = 'private, no-store'
    return audit(db, run, get_entity(db, AnalysisJob, run.job_id), revision, request.app.state.settings.attachment_root)


@router.post('/matches/{mid}/analysis/runs/{rid}/hybrid-preview', dependencies=[Depends(require_analytics_admin)])
def hybrid_preview(
    mid: UUID, rid: UUID, data: HybridPreview, request: Request, response: Response, db: Session = Depends(get_session)
):
    from aifootball.service.analysis.hybrid import preview

    run = scoped_run(db, mid, rid)
    response.headers['Cache-Control'] = 'private, no-store'
    return preview(db, run, get_entity(db, AnalysisJob, run.job_id), data, request.app.state.settings.attachment_root)


@router.post('/matches/{mid}/analysis/runs/{rid}/hybrid', response_model=RunView)
def apply_hybrid(
    mid: UUID,
    rid: UUID,
    data: HybridUpdate,
    request: Request,
    admin=Depends(require_analytics_admin),
    db: Session = Depends(get_session),
):
    with db.begin():
        return mutate(
            db, mid, rid, admin.id, data, 'hybrid', attachment_root=request.app.state.settings.attachment_root
        )


@router.put('/matches/{mid}/analysis/runs/{rid}/assignments', response_model=RunView)
def assign(
    mid: UUID,
    rid: UUID,
    data: AssignmentsUpdate,
    admin=Depends(require_analytics_admin),
    db: Session = Depends(get_session),
):
    with db.begin():
        return mutate(db, mid, rid, admin.id, data, 'assignments')


@router.post('/matches/{mid}/analysis/runs/{rid}/track-group', response_model=RunView)
def break_group(
    mid: UUID,
    rid: UUID,
    data: TrackGroupUpdate,
    admin=Depends(require_analytics_admin),
    db: Session = Depends(get_session),
):
    with db.begin():
        return mutate(db, mid, rid, admin.id, data, 'track-group')


@router.post('/matches/{mid}/analysis/runs/{rid}/track-join', response_model=RunView)
def join_group(
    mid: UUID,
    rid: UUID,
    data: TrackJoinUpdate,
    admin=Depends(require_analytics_admin),
    db: Session = Depends(get_session),
):
    with db.begin():
        return mutate(db, mid, rid, admin.id, data, 'track-join')


@router.post('/matches/{mid}/analysis/runs/{rid}/track-split', response_model=RunView)
def split(
    mid: UUID,
    rid: UUID,
    data: TrackSplitUpdate,
    request: Request,
    admin=Depends(require_analytics_admin),
    db: Session = Depends(get_session),
):
    with db.begin():
        return mutate(
            db, mid, rid, admin.id, data, 'track-split', attachment_root=request.app.state.settings.attachment_root
        )


@router.post('/matches/{mid}/analysis/runs/{rid}/track-paint', response_model=RunView)
def paint(
    mid: UUID,
    rid: UUID,
    data: TrackPaintUpdate,
    request: Request,
    admin=Depends(require_analytics_admin),
    db: Session = Depends(get_session),
):
    with db.begin():
        return mutate(
            db, mid, rid, admin.id, data, 'track-paint', attachment_root=request.app.state.settings.attachment_root
        )


@router.post('/matches/{mid}/analysis/runs/{rid}/{kind}', response_model=RunView)
def action(
    mid: UUID,
    rid: UUID,
    kind: Literal['confirm', 'activate', 'publish', 'reviews'],
    data: PointerMutation,
    request: Request,
    admin=Depends(require_analytics_admin),
    db: Session = Depends(get_session),
):
    if kind not in ('confirm', 'activate', 'publish', 'reviews'):
        raise DomainError('not_found', 'Команда не найдена', status=404)
    with db.begin():
        return mutate(db, mid, rid, admin.id, data, kind, attachment_root=request.app.state.settings.attachment_root)


@router.get('/players/{pid}/analysis', response_model=PlayerHistoryView, dependencies=[Depends(require_admin)])
def history(pid: UUID, db: Session = Depends(get_session)):
    return get_player_history(db, pid)


@router.get('/public/matches/{mid}/analysis', response_model=PublicAnalysis)
def public(mid: UUID, request: Request, db: Session = Depends(get_session)):
    return get_public_analysis(db, mid, request.app.state.settings.attachment_root)


from aifootball.service.analysis.schemas import UnderstandingReviewUpdate, UnderstandingView  # noqa: E402
from aifootball.service.analysis.understanding import get_understanding, review_understanding  # noqa: E402


@router.get('/matches/{mid}/analysis/runs/{rid}/understanding', response_model=UnderstandingView)
def understanding_detail(
    mid: UUID, rid: UUID, admin=Depends(require_analytics_reader), db: Session = Depends(get_session)
):
    return get_understanding(db, scoped_run(db, mid, rid))


@router.get('/matches/{mid}/analysis/runs/{rid}/understanding/evidence/{eid}')
def understanding_evidence(
    mid: UUID,
    rid: UUID,
    eid: str,
    request: Request,
    admin=Depends(require_analytics_reader),
    db: Session = Depends(get_session),
):
    run = scoped_run(db, mid, rid)
    evidence = next((item for item in (run.understanding or {}).get('evidence', []) if item['id'] == eid), None)
    if evidence is None:
        raise DomainError('not_found', 'Доказательство не найдено', status=404)
    return Response(
        read_file(request.app.state.settings.attachment_root, run.storage_key, evidence['path']),
        media_type='image/jpeg',
        headers={'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff'},
    )


@router.put('/matches/{mid}/analysis/runs/{rid}/understanding/reviews', response_model=UnderstandingView)
def understanding_review(
    mid: UUID,
    rid: UUID,
    data: UnderstandingReviewUpdate,
    admin=Depends(require_analytics_admin),
    db: Session = Depends(get_session),
):
    with db.begin():
        return review_understanding(db, mid, rid, admin.id, data)
