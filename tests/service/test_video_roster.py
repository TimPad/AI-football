from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from aifootball.service.analysis.models import AnalysisJob, AnalysisRun
from aifootball.service.auth.models import Admin
from aifootball.service.catalog.models import EntryPlayer, Player
from aifootball.service.errors import DomainError
from aifootball.service.matches.models import LineupMember, Match

from .test_analysis_assignments import command, import_run, save_assignments
from .test_analysis_jobs import analytics_match  # noqa: F401


def test_extra_video_player_is_assignable_without_changing_protocol_or_job(admin_client, analytics_match):
    first = import_run(admin_client, analytics_match)
    run_id = UUID(first['id'])
    mid = UUID(analytics_match['id'])
    assigned = save_assignments(admin_client, analytics_match, first).json()
    with Session(admin_client.app.state.engine) as db, db.begin():
        from aifootball.service.analysis.video_roster import extend_video_roster

        match = db.get(Match, mid)
        actor = db.scalar(select(Admin).where(Admin.login == 'admin'))
        person = Player(name='Другой игрок')
        db.add(person)
        db.flush()
        ep = EntryPlayer(entry_id=match.home_entry_id, player_id=person.id, shirt_number='45')
        db.add(ep)
        db.flush()
        pid = str(person.id)

        def add(request, revision=assigned['revision']):
            return extend_video_roster(db, mid, run_id, actor, request, revision, [ep.id])

        req = uuid4()
        with pytest.raises(DomainError):
            add(uuid4(), revision=0)
        ep.active = False
        db.flush()
        with pytest.raises(DomainError):
            add(uuid4())
        ep.active = True
        db.flush()
        result = add(req)
        db.flush()
        assert add(req) == result
        assert db.get(AnalysisRun, run_id).revision == assigned['revision'] + 1
        assert not db.scalar(
            select(LineupMember).where(LineupMember.match_id == mid, LineupMember.player_id == person.id)
        )
        assert len(db.get(AnalysisJob, UUID(first['job_id'])).context['rosters']) == 4
    path = f'/api/v1/matches/{mid}/analysis/runs/{run_id}'
    run = admin_client.get(path).json()
    assert run['assignments'] == assigned['assignments']
    assert len(run['context']['rosters']) == 5
    assert {'player_id': pid, 'side': 'home', 'display_name': 'Другой игрок', 'shirt_number': '45'} in run['context'][
        'rosters'
    ]
    invalid = save_assignments(admin_client, analytics_match, run, [{'track_id': 3, 'player_id': pid}])
    assert invalid.status_code >= 400
    saved = save_assignments(admin_client, analytics_match, run, [{'track_id': 1, 'player_id': pid}])
    assert saved.status_code == 200
    confirmed = command(admin_client, analytics_match, saved.json(), 'confirm')
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()['players'][0]['player_id'] == pid
    with Session(admin_client.app.state.engine) as db:
        with pytest.raises(DomainError):
            extend_video_roster(
                db,
                mid,
                run_id,
                db.scalar(select(Admin).where(Admin.login == 'admin')),
                uuid4(),
                confirmed.json()['revision'],
                [uuid4()],
            )
    next_run = import_run(admin_client, analytics_match)
    assert next_run['assignments'] == saved.json()['assignments']
    assert next_run['context']['rosters'] == run['context']['rosters']
