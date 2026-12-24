"""Private V30 suggestions. Votes live outside analysis runs, assignments and earlier reviews."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from aifootball.service.analysis.models import AnalysisAssignment
from aifootball.service.analysis.routes import scoped_run
from aifootball.service.auth.security import require_analytics_admin, require_analytics_reader
from aifootball.service.db import get_session, utcnow
from aifootball.service.errors import DomainError

router = APIRouter(prefix='/matches/{mid}/analysis/runs/{rid}/identity-v30')
Verdict = Literal['correct', 'wrong', 'unsure']


class ConsensusRow(BaseModel):
    track_id: int
    team: Literal['A', 'B']
    kind: Literal['free', 'different', 'same']
    # Unnamed visual samples never acquire an invented player ID.
    player_id: UUID | None
    label: str
    current: str | None
    examples: tuple[int, int, int]
    votes: int
    tested: int
    alternatives: int
    overlap: bool


class ConsensusReport(BaseModel):
    source: str
    trials: int
    rows: list[ConsensusRow]


class ConsensusState(BaseModel):
    revision: int
    decisions: dict[str, Verdict]


class ConsensusView(ConsensusReport, ConsensusState):
    fingerprint: str


class ConsensusVote(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: int = Field(ge=0)
    fingerprint: str
    verdict: Verdict | None


def folder(root: Path, mid: UUID, rid: UUID):
    return root / 'identity-v30' / str(mid) / str(rid)


def source(run, owners):
    tracks = [(t['track_id'], t.get('split_from'), t['role'], t['team'], t['intervals']) for t in run.tracks['tracks']]
    content = [
        str(run.match_id),
        str(run.id),
        run.content_hash,
        run.revision,
        run.side_map,
        run.side_map_verified,
        run.identity_workflow,
        run.absent_players,
        tracks,
        sorted(owners.items()),
    ]
    return sha256(json.dumps(content, sort_keys=True, default=str).encode()).hexdigest()


def assignments(db, rid):
    return {
        i: str(p) if p is not None else None
        for i, p in db.execute(
            select(AnalysisAssignment.track_id, AnalysisAssignment.player_id).where(AnalysisAssignment.run_id == rid)
        )
    }


def outdated():
    return DomainError('consensus_stale', 'Версия или разметка изменилась. Обновите проверку V30.', status=409)


def load(path, db, run):
    raw = (path / 'report.json').read_bytes()
    report = ConsensusReport.model_validate_json(raw)
    if report.source != source(run, assignments(db, run.id)):
        raise outdated()
    fingerprint = sha256(raw).hexdigest()
    marks = path / 'verdicts.json'
    ledger = json.loads(marks.read_bytes()) if marks.exists() else {'fingerprint': fingerprint, 'history': []}
    if ledger['fingerprint'] != fingerprint:
        raise outdated()
    latest = {e['track']: e['verdict'] for e in ledger['history']}
    state = ConsensusState(
        revision=len(ledger['history']), decisions={k: v for k, v in latest.items() if v is not None}
    )
    return report, fingerprint, ledger, state


@router.get('', response_model=ConsensusView | None, dependencies=[Depends(require_analytics_reader)])
def review(mid: UUID, rid: UUID, request: Request, response: Response, db: Session = Depends(get_session)):
    response.headers['Cache-Control'] = 'private, no-store'
    path = folder(request.app.state.settings.attachment_root, mid, rid)
    if not (path / 'report.json').is_file():
        return None
    report, fingerprint, _, state = load(path, db, scoped_run(db, mid, rid))
    return ConsensusView(**report.model_dump(), **state.model_dump(), fingerprint=fingerprint)


@router.put('/{tid}', response_model=ConsensusState)
def vote(
    mid: UUID,
    rid: UUID,
    tid: int,
    data: ConsensusVote,
    request: Request,
    response: Response,
    admin=Depends(require_analytics_admin),
    db: Session = Depends(get_session),
):
    response.headers['Cache-Control'] = 'private, no-store'
    path = folder(request.app.state.settings.attachment_root, mid, rid)
    missing = DomainError('consensus_missing', 'Предложение V30 не найдено.', status=404)
    if not (path / 'report.json').is_file():
        raise missing
    report, fingerprint, ledger, state = load(path, db, scoped_run(db, mid, rid, lock=True))
    if fingerprint != data.fingerprint:
        raise outdated()
    if not any(row.track_id == tid for row in report.rows):
        raise missing
    key = str(tid)
    if state.decisions.get(key) == data.verdict:
        return state
    if data.revision != state.revision:
        raise DomainError('consensus_changed', 'Оценки изменились в другом окне. Обновите список.', status=409)
    ledger['history'].append(dict(track=key, verdict=data.verdict, actor=str(admin.id), at=utcnow().isoformat()))
    with NamedTemporaryFile(dir=path, delete=False) as tmp:
        tmp.write(json.dumps(ledger).encode())
    Path(tmp.name).replace(path / 'verdicts.json')
    if data.verdict is None:
        state.decisions.pop(key)
    else:
        state.decisions[key] = data.verdict
    state.revision += 1
    return state
