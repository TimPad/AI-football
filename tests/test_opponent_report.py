"""Tests for the private, standalone opponent report."""

import json
import re
from copy import deepcopy
from uuid import UUID

import pytest
from scripts.opponent_report import main, render_report

PID, OTHER, EMPTY, GUEST = [str(UUID(int=n)) for n in range(1, 5)]


@pytest.fixture
def match():
    alias = dict(player_id=PID, side='away', display_name='Игрок ID-7F9C', shirt_number='03')
    aliases = [
        alias,
        alias | dict(player_id=OTHER, display_name='Игрок ID-02F4', shirt_number=None),
        alias | dict(player_id=EMPTY, display_name='Игрок ID-0000'),
        alias | dict(player_id=GUEST, side='home', display_name='Игрок ID-4444'),
    ]
    score = dict(player_id=PID, side='away', rating=7.1, parts=[dict(key='goal', count=1, points=1)])
    rating = dict(
        items=[score, score | dict(player_id=GUEST, side='home', rating=9.9)],
        ready_sides=['away', 'home'],
        missing=dict(goals_by_side=dict(away=dict(total=5, without_author=1))),
        policy=dict(goal_authors_min=0.8, base=6),
    )
    row = dict(kind='pass', side='away', period=1, start_ms=65500, player_id=PID, success=True)
    stats = {'pass': 3, 'completed': 2, 'goals': 1}
    view = dict(
        rating=rating,
        players={PID: stats, OTHER: {'pass': 1, 'completed': 0}, GUEST: {'pass': 333}, EMPTY: {'pass': 0}},
        period_players={'1': {PID: {'pass': 1, 'completed': 1}}, '2': {OTHER: {'pass': 1, 'completed': 0}}},
        rows=[row, row | dict(skip='same_player', start_ms=99000), row | dict(side='home', start_ms=100000)],
        finishes=[dict(side='away', period=2, player_id=PID, at_ms=125100, assist_player_id=OTHER, assist_ms=122800)],
        private_field='NO-EXPORT',
    )
    return dict(team='РЕХАБ', match='ВШЭ Ю — РЕХАБ', side='away', view=view, evidence=dict(aliases=aliases))


def pages(doc):
    return re.findall(r'<section [^>]+>(.*?)</section>', doc, re.S)


def test_exports_only_target_aliases_with_actions_and_no_private_evidence(match):
    html = render_report([match])
    assert 'Игрок ID-7F9C' in html and 'Кандидат №03' in html and 'Игрок ID-02F4' in html
    for private in [PID, OTHER, EMPTY, GUEST, 'ID-0000', 'ID-4444', 'NO-EXPORT', '9,9', '333', 'same_player']:
        assert private not in html
    assert 'одного игрока может быть несколько ID' in html and 'не подтверждает имя' in html
    assert '<script src' not in html and 'https://' not in html and '<link ' not in html
    assert html.count('aria-controls=') == html.count('<dialog ') == 4
    assert 'scope="row"' in html and 'scope="col"' in html


def test_periods_and_breakdown_use_only_local_observations(match):
    whole, first, second = pages(render_report([match]))
    assert 'Предварительная оценка · 7,1' in whole and 'Гол × 1' in whole and '+1,00' in whole
    assert '01:05' in whole and '02:05' in whole and '02:02' in whole
    assert '01:39' not in whole and '01:40' not in whole
    assert '01:05' in first and '02:05' not in first and '02:02' not in first
    assert 'ID-02F4' not in first and 'ID-7F9C' not in second
    assert '02:02' in second and '01:05' not in second
    assert '7,1' not in first + second and 'Гол ×' not in first + second
    assert '<td data-label="Пасы / точные">1 / 0</td>' in whole
    assert '<td data-label="Голы" data-empty>—</td>' in whole
    del match['view']['period_players']['2']
    empty = pages(render_report([match]))[-1]
    assert 'нет действий' in empty and '<table>' not in empty


@pytest.mark.parametrize('limited', ['goal_authors', 'no_team_rating'])
def test_hides_ineligible_scores_and_preserves_known_actions(match, limited):
    rating = match['view']['rating']
    if limited == 'goal_authors':
        rating['missing']['goals_by_side']['away']['without_author'] = 2
    else:
        rating['ready_sides'] = ['home']
    whole = pages(render_report([match]))[0]
    assert 'Оценка<' not in whole and '7,1' not in whole
    assert 'Голы' in whole and 'Игрок ID-7F9C' in whole
    if limited == 'goal_authors':
        assert '3 из 5' in whole and 'минимум 4' in whole


def test_cli_combines_matches_without_embedding_source_html(tmp_path, match):
    paths = []
    for i in range(3):
        source = tmp_path / f'{i}.json'
        data = deepcopy(match)
        data['team'] = f'Гости <{i}>'
        data['match'] = 'Гости </script><script>unexpected()</script>'
        source.write_text(json.dumps(data), encoding='utf-8')
        paths.append(str(source))
    out = tmp_path / 'matches.html'
    main(['--out', str(out), *paths])
    html = out.read_text(encoding='utf-8')
    assert len(pages(html)) == 9
    assert 'Гости &lt;2&gt;' in html and html.count('<script>') == 1
    assert len(set(re.findall(r'<dialog id="(.*?)"', html))) == 12


@pytest.mark.parametrize(
    ('field', 'value'), [('shirt_number', '<img>'), ('display_name', 'Скрытое имя'), ('display_name', 'Игрок ID-<img>')]
)
def test_rejects_non_pseudonym_fields(match, field, value):
    match['evidence']['aliases'][0][field] = value
    with pytest.raises(ValueError):
        render_report([match])


def test_roster_candidates_keep_anonymous_statistics_and_never_export_names(match):
    match['evidence']['aliases'] = match['evidence']['aliases'][1:]
    match['evidence']['roster_candidates'] = [dict(player_id=PID, shirt_number='03', display_name='private name')]
    html = render_report([match])
    assert 'Кандидат №03 · заявка' in html and 'private name' not in html and PID not in html
    assert 'Предварительная оценка · 7,1' in html
