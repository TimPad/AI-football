"""Private V20 review. Verdicts are separate from assignments and publication."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from aifootball.service.analysis.routes import scoped_run
from aifootball.service.auth.security import require_analytics_admin, require_analytics_reader
from aifootball.service.db import get_session, utcnow
from aifootball.service.errors import DomainError

router = APIRouter(prefix='/matches/{mid}/analysis/runs/{rid}/contacts-v20')
Verdict = Literal['correct', 'wrong', 'unsure']
PRIVATE = {'Cache-Control': 'private, no-store'}


class ContactEpisode(BaseModel):
    # The raw IDs on the recording may have been split into different review IDs.
    key: str = Field(pattern=r'^[0-9]+-[0-9]+$')
    team: Literal['A', 'B']
    at: float
    source: int
    candidate: int
    source_review: int
    candidate_review: int
    kind: Literal['previous', 'short', 'gap', 'temporary', 'delayed']
    support: list[int]
    focus: float
    fps: float


class ContactReport(BaseModel):
    fingerprint: str
    windows: dict[Literal['A', 'B'], int]
    protected: int
    episodes: list[ContactEpisode]


class ContactResults(ContactReport):
    revision: int
    decisions: dict[str, Verdict]


class ContactVote(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: int = Field(ge=0)
    fingerprint: str
    verdict: Verdict | None


def folder(root: Path, mid: UUID, rid: UUID) -> Path:
    return root / 'contacts-v20' / str(mid) / str(rid)


def fingerprint(run) -> str:
    """Changing assignments alone does not affect the evidence. Re-cutting tracks does."""
    tracks = [(x['track_id'], x.get('split_from'), x['team'], x['intervals']) for x in run.tracks['tracks']]
    data = [str(run.id), run.content_hash, run.side_map, run.tracks.get('manual_splits', []), tracks]
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def missing():
    return DomainError('contact_not_found', 'Эпизод проверки не найден', status=404)


def load(path: Path, run, key: str | None = None):
    report = ContactReport.model_validate_json((path / 'report.json').read_bytes())
    if report.fingerprint != fingerprint(run):
        raise DomainError(
            'contact_outdated', 'Фрагменты изменились. Нужно повторно подготовить проверку V20.', status=409
        )
    if key is not None and not any(e.key == key for e in report.episodes):
        raise missing()
    marks = path / 'verdicts.json'
    state = json.loads(marks.read_bytes()) if marks.is_file() else {'revision': 0, 'items': {}}
    return report, state


def results(report, state):
    return ContactResults(
        **report.model_dump(),
        revision=state['revision'],
        decisions={k: v['verdict'] for k, v in state['items'].items() if v['verdict'] is not None},
    )


@router.get('', response_model=ContactResults | None, dependencies=[Depends(require_analytics_reader)])
def contacts(mid: UUID, rid: UUID, request: Request, response: Response, db: Session = Depends(get_session)):
    response.headers.update(PRIVATE)
    path = folder(request.app.state.settings.attachment_root, mid, rid)
    if not (path / 'report.json').is_file():
        return None
    return results(*load(path, scoped_run(db, mid, rid)))


@router.get('/{key}/clip', response_class=FileResponse, dependencies=[Depends(require_analytics_reader)])
def clip(mid: UUID, rid: UUID, key: str, request: Request, db: Session = Depends(get_session)):
    path = folder(request.app.state.settings.attachment_root, mid, rid)
    if not (path / 'report.json').is_file():
        raise missing()
    load(path, scoped_run(db, mid, rid), key)
    video = path / f'{key}.mp4'
    if not video.is_file():
        raise missing()
    return FileResponse(video, media_type='video/mp4', headers=PRIVATE)


@router.put('/{key}', response_model=ContactResults)
def vote(
    mid: UUID,
    rid: UUID,
    key: str,
    data: ContactVote,
    request: Request,
    response: Response,
    admin=Depends(require_analytics_admin),
    db: Session = Depends(get_session),
):
    response.headers.update(PRIVATE)
    path = folder(request.app.state.settings.attachment_root, mid, rid)
    if not (path / 'report.json').is_file():
        raise missing()
    # Serialize writers across workers with the existing run lock. No run fields are changed.
    report, state = load(path, scoped_run(db, mid, rid, lock=True), key)
    if data.fingerprint != report.fingerprint:
        raise DomainError('contact_outdated', 'Проверка обновилась. Загрузите её заново.', status=409)
    if state['items'].get(key, {}).get('verdict') == data.verdict:
        return results(report, state)
    if state['revision'] != data.revision:
        raise DomainError('contact_changed', 'Оценки изменились в другом окне. Обновите список.', status=409)
    state['items'][key] = dict(verdict=data.verdict, actor=str(admin.id), at=utcnow().isoformat())
    state['revision'] += 1
    with NamedTemporaryFile(dir=path, delete=False) as f:
        f.write(json.dumps(state).encode())
    Path(f.name).replace(path / 'verdicts.json')
    return results(report, state)
