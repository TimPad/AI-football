from fastapi.testclient import TestClient

from .test_analysis_assignments import command, import_run, save_assignments
from .test_analysis_jobs import analytics_match  # noqa: F401


def confirm(client, match, run):
    saved = save_assignments(client, match, run)
    assert saved.status_code == 200, saved.text
    response = command(client, match, saved.json(), 'confirm')
    assert response.status_code == 200, response.text
    return response.json()


def test_new_version_one_match_and_separate_publication(admin_client, analytics_match):
    old = confirm(admin_client, analytics_match, import_run(admin_client, analytics_match))
    pub = command(admin_client, analytics_match, old, 'publish')
    assert pub.status_code == 200, pub.text
    public_path = f'/api/v1/public/matches/{analytics_match["id"]}/analysis'
    with TestClient(admin_client.app) as guest:
        visible = guest.get(public_path)
        assert visible.status_code == 200
        assert visible.json()['run_id'] == old['id']
        assert 'tracks' not in visible.json() and 'manifest' not in visible.json()

        def change(m, r, t, c):
            r['periods'][0]['players'][0]['distance_m'] = 150

        new = confirm(admin_client, analytics_match, import_run(admin_client, analytics_match, change))
        assert guest.get(public_path).json()['run_id'] == old['id']
        pid = new['players'][0]['player_id']
        history = admin_client.get(f'/api/v1/players/{pid}/analysis').json()
        assert history['match_count'] == 1 and history['matches'][0]['run_id'] == new['id']
        assert command(admin_client, analytics_match, new, 'publish').status_code == 200
        assert guest.get(public_path).json()['run_id'] == new['id']
        assert guest.get(f'/api/v1/matches/{analytics_match["id"]}/analysis').status_code == 401


def test_stale_pointer_command_and_manual_review_clone(admin_client, analytics_match):
    old = confirm(admin_client, analytics_match, import_run(admin_client, analytics_match))
    before = admin_client.get(f'/api/v1/matches/{analytics_match["id"]}/analysis').json()['analysis_revision']
    newer = confirm(admin_client, analytics_match, import_run(admin_client, analytics_match))
    assert command(admin_client, analytics_match, old, 'publish', analysis_revision=before).status_code == 409
    response = command(admin_client, analytics_match, old, 'reviews')
    assert response.status_code == 200, response.text
    review = response.json()
    assert review['id'] != old['id'] and review['source_run_id'] == old['id']
    assert review['status'] == 'review' and len(review['assignments']) == 3
    assert review['players'] == []
    assert (
        admin_client.get(f'/api/v1/matches/{analytics_match["id"]}/analysis/runs/{old["id"]}').json()['status']
        == 'confirmed'
    )
    runs = admin_client.get(f'/api/v1/matches/{analytics_match["id"]}/analysis').json()['runs']
    forked = {row['id']: row for row in runs}
    assert forked[review['id']]['job_id'] == forked[old['id']]['job_id'] == old['job_id']
    assert all('understanding' not in row and 'evidence' not in row for row in runs)
    assert command(admin_client, analytics_match, newer, 'activate').status_code == 200


def test_public_team_missing_data_retains_quality(admin_client, analytics_match):
    def missing(m, r, t, c):
        r['pitch']['private_path'] = 'Приватная папка обработчика'
        r['periods'][0]['teams'] = {
            'B': {
                'distance_m': None,
                'observed_s': None,
                'hsr_m': None,
                'sprints': None,
                'heatmap_s': None,
                'low_data': True,
                'metric_notes': {'distance_m': 'Приватная служебная заметка'},
            }
        }
        r['periods'][0]['thirds'] = {'A': [30, 60, 10], 'B': ['Приватная', 1, 2], 'C': [1, 2, 3]}
        team = {'observed_s': 50.0, 'attack_share': 0.4}
        r['periods'][0]['flow'] = {
            'bin_s': 60,
            'bins': [{'half': 1, 'minute': 0, 'start_s': 0.0, 'A': team, 'B': team}],
        }
        r['scoreboard'] = {
            'source': 'broadcast',
            'overlay': 'Мяч ТВ',
            'final': {'left': 1, 'right': 0},
            'goals': [{'t_s': 70.0, 'side': 'left', 'period': 1, 'elapsed_s': 70.0}],
        }

    run = import_run(admin_client, analytics_match, missing)
    run = save_assignments(admin_client, analytics_match, run).json()
    run = command(admin_client, analytics_match, run, 'confirm').json()
    assert command(admin_client, analytics_match, run, 'publish').status_code == 200
    public = admin_client.get(f'/api/v1/public/matches/{analytics_match["id"]}/analysis').json()
    team = public['periods'][0]['teams']['B']
    assert team['distance_m'] is None and team['low_data'] is True
    assert team['metric_notes']['distance_m'] == 'Нет наблюдений команды'
    assert 'Приватная' not in str(public)
    assert public['periods'][0]['thirds'] == {'A': [30, 60, 10], 'B': None}
    # Ход матча и интервалы периода — для графика по минутам на странице матча.
    assert public['periods'][0]['flow']['bins'][0]['A']['attack_share'] == 0.4
    assert public['periods'][0]['spans'] == [[0, 240]]
    # Голы с табло трансляции — как в пакете, стороны плашек сопоставляет сайт по счёту протокола.
    assert public['scoreboard']['final'] == {'left': 1, 'right': 0}
    assert public['scoreboard']['goals'] == [{'side': 'left', 'period': 1, 'elapsed_s': 70.0}]


def test_player_maps_use_only_assigned_fragments_from_the_selected_half(admin_client, analytics_match):
    from test_analysis_exchange import _with_fragment

    from .test_analysis_assignments import assignments

    def halves(m, r, t, c):
        _with_fragment()(m, r, t, c)
        full = r['periods'][0]
        first, second, other = full['players']
        first['heatmap_s'][5][5] = 60.0
        second['heatmap_s'][32][6] = 120.0
        other['heatmap_s'][32][6] = 100.0
        r['periods'].extend(
            [
                {**full, 'key': 'h1', 'spans': [[0, 120]], 'duration_s': 120, 'players': [first]},
                {
                    **full,
                    'key': 'h2',
                    'spans': [[120, 240]],
                    'duration_s': 120,
                    'players': [second, other],
                    'fragments': [],
                },
            ]
        )

    run = import_run(admin_client, analytics_match, halves)
    values = assignments(run)
    values.append({'track_id': 4, 'player_id': values[0]['player_id']})
    saved = save_assignments(admin_client, analytics_match, run, values).json()
    confirmed = command(admin_client, analytics_match, saved, 'confirm').json()
    assert command(admin_client, analytics_match, confirmed, 'publish').is_success
    with TestClient(admin_client.app) as guest:
        players = guest.get(f'/api/v1/public/matches/{analytics_match["id"]}/analysis').json()['players']
    home = next(p for p in players if p['side'] == 'home')
    preview = next(p for p in confirmed['players'] if p['side'] == 'home')
    assert home['period_metrics'] == preview['period_metrics']
    assert home['metrics']['distance_m'] == 230
    first, second = home['period_metrics']['1'], home['period_metrics']['2']
    assert first['distance_m'] == 140 and first['observed_s'] == 69
    assert first['heatmap_s'][5][5] == 69 and first['heatmap_s'][32][6] == 0
    assert second['distance_m'] == 90 and second['observed_s'] == 120
    assert second['heatmap_s'][5][5] == 0 and second['heatmap_s'][32][6] == 120
    assert 'track_id' not in str(players) and 'metric_notes' not in str(players)
    away = next(p for p in players if p['side'] == 'away')
    assert set(away['period_metrics']) == {'2'}


def _review_after(client, match, change):
    """Подтверждённая версия → правка матча после импорта → новая проверка из неё; ответ на подтверждение проверки."""
    from sqlalchemy.orm import Session

    old = confirm(client, match, import_run(client, match))
    with Session(client.app.state.engine) as db:
        change(db, old)
        db.commit()
    review = command(client, match, old, 'reviews')
    assert review.status_code == 200, review.text
    return command(client, match, review.json(), 'confirm')


def test_review_confirms_after_player_name_is_completed(admin_client, analytics_match):
    from aifootball.service.matches.models import LineupMember

    def rename(db, run):
        member = db.query(LineupMember).filter_by(match_id=analytics_match['id']).first()
        member.display_name = f'{member.display_name} Дмитрий Георгиевич'

    response = _review_after(admin_client, analytics_match, rename)
    assert response.status_code == 200, response.text


def test_review_confirms_when_job_sum_was_written_by_older_code(admin_client, analytics_match):
    from aifootball.service.analysis.models import AnalysisJob

    def older_sum(db, run):
        db.get(AnalysisJob, run['job_id']).context_hash = 'f' * 64  # снимок тот же, сумма — прежним кодом

    response = _review_after(admin_client, analytics_match, older_sum)
    assert response.status_code == 200, response.text


def test_review_still_blocked_by_changed_shirt_number(admin_client, analytics_match):
    from aifootball.service.matches.models import LineupMember

    def renumber(db, run):
        db.query(LineupMember).filter_by(match_id=analytics_match['id']).first().shirt_number = '99'

    response = _review_after(admin_client, analytics_match, renumber)
    assert response.status_code == 422, response.text
    assert response.json()['error']['code'] == 'analysis_context'
