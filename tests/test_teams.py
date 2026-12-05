import polars as pl

from aifootball import schemas
from aifootball.perception.teams import assign_teams, team_colors


def _track(track_id, a, n, in_pitch=True, lightness=120.0, b=140.0):
    return [
        {
            'frame_id': f,
            'ts': f / 10,
            'cls': 'person',
            'x1': 0.0,
            'y1': 0.0,
            'x2': 10.0,
            'y2': 30.0,
            'conf': 0.9,
            'torso_l': lightness + (f % 3),
            'torso_a': a + (f % 3),
            'torso_b': b,
            'track_id': track_id,
            'foot_x': 5.0,
            'foot_y': 30.0,
            'in_pitch': in_pitch,
            'role': 'unknown',
            'team': None,
        }
        for f in range(n)
    ]


def _tracks(*groups):
    return pl.DataFrame([row for group in groups for row in group], schema=schemas.TRACKS)


def _team_of(result, track_id):
    return result.filter(pl.col('track_id') == track_id)['team'].unique().to_list()


def test_splits_red_and_green_into_two_teams():
    tracks = _tracks(
        _track(1, a=200, n=12),
        _track(2, a=195, n=15),
        _track(3, a=205, n=11),  # красные
        _track(4, a=60, n=12),
        _track(5, a=70, n=20),  # зелёные
    )

    result = assign_teams(tracks)

    assert _team_of(result, 4) == _team_of(result, 5) == ['A']  # зеленее — «A»
    assert _team_of(result, 1) == _team_of(result, 2) == _team_of(result, 3) == ['B']
    assert set(result['role']) == {'player'}


def test_white_and_dark_kits_split_by_lightness():
    # Белая форма против тёмной одежды: по цветности (a, b) они почти одинаковы, и k-means отрезал бы
    # жёлтого вратаря с салатовым судьёй (меньше четверти наблюдений). Тогда делит яркость.
    tracks = _tracks(
        _track(1, a=133, b=125, n=30, lightness=200),
        _track(2, a=134, b=124, n=30, lightness=190),
        _track(3, a=132, b=126, n=30, lightness=210),  # белые
        _track(4, a=128, b=128, n=30, lightness=10),
        _track(5, a=129, b=127, n=30, lightness=25),
        _track(6, a=124, b=128, n=30, lightness=20),  # тёмные
        _track(7, a=128, b=180, n=30, lightness=180),  # жёлтый вратарь
        _track(8, a=110, b=170, n=20, lightness=150),  # салатовый судья
    )

    result = assign_teams(tracks)

    white, dark = _team_of(result, 1), _team_of(result, 4)
    assert white != dark
    assert _team_of(result, 2) == _team_of(result, 3) == white
    assert _team_of(result, 5) == _team_of(result, 6) == dark
    assert team_colors(tracks).l_weight > 0


def test_coloured_kits_ignore_lightness():
    # Красные в тени и на свету — одна команда: при ровном делении по цветности яркость не участвует
    tracks = _tracks(
        _track(1, a=200, n=12, lightness=40),
        _track(2, a=195, n=15, lightness=220),
        _track(3, a=60, n=12, lightness=40),
        _track(4, a=70, n=20, lightness=220),
    )

    result = assign_teams(tracks)

    assert _team_of(result, 1) == _team_of(result, 2) == ['B']
    assert _team_of(result, 3) == _team_of(result, 4) == ['A']
    assert team_colors(tracks).l_weight == 0


def test_short_and_off_pitch_tracks_stay_unknown():
    tracks = _tracks(
        _track(1, a=200, n=12),
        _track(2, a=60, n=12),
        _track(3, a=200, n=4),  # слишком короткий
        _track(4, a=60, n=30, in_pitch=False),  # зритель на балконе
    )

    result = assign_teams(tracks)

    for track_id in (3, 4):
        rows = result.filter(pl.col('track_id') == track_id)
        assert rows['role'].unique().to_list() == ['unknown']
        assert rows['team'].unique().to_list() == [None]


def test_not_enough_tracks_leaves_everyone_unknown():
    result = assign_teams(_tracks(_track(1, a=200, n=12)))

    assert result['role'].unique().to_list() == ['unknown']


def test_keeps_tracks_schema():
    result = assign_teams(_tracks(_track(1, a=200, n=12), _track(2, a=60, n=12)))
    assert result.columns == list(schemas.TRACKS)


def _role_rows(track_id, foot_x, foot_y, seconds, team='A', a=60.0):
    """Трек, стоящий в точке (foot_x, foot_y) px seconds секунд при 10 fps (venue: 10 px = 1 м)."""
    return [
        {
            'frame_id': f,
            'ts': f / 10,
            'cls': 'person',
            'x1': 0.0,
            'y1': 0.0,
            'x2': 10.0,
            'y2': 30.0,
            'conf': 0.9,
            'torso_l': 120.0,
            'torso_a': a,
            'torso_b': 140.0,
            'track_id': track_id,
            'foot_x': foot_x,
            'foot_y': foot_y,
            'in_pitch': True,
            'role': 'player',
            'team': team,
        }
        for f in range(int(seconds * 10))
    ]


def _roles(res, track_id):
    return res.filter(pl.col('track_id') == track_id).select('role', 'team').unique().rows()


def test_assign_roles_goalkeeper_and_referee(venue):
    from aifootball.perception.teams import assign_roles

    rows = (
        _role_rows(1, 200.0, 100.0, 30)  # центр поля
        + _role_rows(2, 20.0, 100.0, 30)  # у левых ворот: x = 2 м
        + _role_rows(3, 200.0, 2.0, 30, a=150.0)
    )  # у бровки: y = 0.2 м
    res = assign_roles(pl.DataFrame(rows, schema=schemas.TRACKS), venue)

    assert _roles(res, 1) == [('player', 'A')]
    assert _roles(res, 2)[0][0] == 'goalkeeper'
    assert _roles(res, 3) == [('referee', None)]


def test_short_track_at_goal_is_not_goalkeeper(venue):
    # Атакующий полевой игрок 5 с у чужих ворот — не вратарь
    from aifootball.perception.teams import assign_roles

    res = assign_roles(pl.DataFrame(_role_rows(1, 20.0, 100.0, 5), schema=schemas.TRACKS), venue)

    assert _roles(res, 1) == [('player', 'A')]


def test_goalkeeper_belongs_to_team_defending_that_goal(venue):
    # Полевые B держатся слева (x = 10 м), A — справа (x = 30 м): левые ворота защищает B
    from aifootball.perception.teams import assign_roles

    rows = (
        _role_rows(1, 100.0, 100.0, 30, team='B')
        + _role_rows(2, 300.0, 100.0, 30, team='A')
        + _role_rows(3, 20.0, 100.0, 30, team='A')  # у левых ворот, цвет формы ошибочно дал A
        + _role_rows(4, 380.0, 100.0, 30, team='B')
    )  # у правых ворот
    res = assign_roles(pl.DataFrame(rows, schema=schemas.TRACKS), venue)

    assert _roles(res, 3) == [('goalkeeper', 'B')]
    assert _roles(res, 4) == [('goalkeeper', 'A')]


def test_goalkeeper_time_excludes_long_gaps(venue):
    from aifootball.perception.teams import assign_roles

    rows = _role_rows(1, 20.0, 100.0, 5)
    later = _role_rows(1, 20.0, 100.0, 5)
    for r in later:
        r['ts'] += 30
        r['frame_id'] += 300
    res = assign_roles(pl.DataFrame(rows + later, schema=schemas.TRACKS), venue)
    assert _roles(res, 1) == [('player', 'A')]


def test_goalkeeper_team_not_guessed_when_direction_unknown(venue):
    from aifootball.perception.teams import assign_roles

    rows = _role_rows(1, 380.0, 100.0, 30, team='A')
    res = assign_roles(pl.DataFrame(rows, schema=schemas.TRACKS), venue)
    assert _roles(res, 1) == [('goalkeeper', 'A')]


def test_goalkeeper_role_survives_change_of_ends(venue):
    from aifootball.perception.teams import assign_roles

    rows = []
    for offset, flip in [(0, False), (200, True)]:
        for tid, x, team in [(1, 100.0, 'B'), (2, 300.0, 'A'), (3, 20.0, 'A'), (4, 380.0, 'B')]:
            part = _role_rows(tid, 400 - x if flip else x, 100.0, 30, team)
            for r in part:
                r['ts'] += offset
                r['frame_id'] += offset * 10
            rows.extend(part)
    res = assign_roles(pl.DataFrame(rows, schema=schemas.TRACKS), venue)
    assert _roles(res, 3) == [('goalkeeper', 'B')]
    assert _roles(res, 4) == [('goalkeeper', 'A')]


def _kit_rows(track_id, start_s, seconds, at, a, b, team):
    """Трек start_s..start_s+seconds при 10 fps; at(t) -> (x, y) в метрах (venue: 10 px = 1 м)."""
    rows = _role_rows(track_id, 0.0, 0.0, seconds, team=team, a=a)
    for r in rows:
        r['ts'] += start_s
        r['frame_id'] += int(start_s * 10)
        x, y = at(r['ts'])
        r['foot_x'], r['foot_y'], r['torso_b'] = x * 10, y * 10, b
    return rows


def _field(seconds):
    """Полевые: зелёные A справа (x 25–35 м), красные B слева (x 5–15 м), по три в кадре весь отрезок."""
    rows = []
    for k in range(3):
        rows += _kit_rows(10 + k, 0, seconds, lambda t, k=k: (25 + 3 * k + (t % 7), 6 + 4 * k), 100.0, 130.0, 'A')
        rows += _kit_rows(20 + k, 0, seconds, lambda t, k=k: (5 + 3 * k + (t % 7), 6 + 4 * k), 160.0, 130.0, 'B')
    return rows


def test_goalkeeper_kit_gives_role_to_short_fragments(venue):
    # Жёлтый вратарь у левых ворот рваными обрывками по 8 с (меньше GOALKEEPER_MIN_S): роль по форме,
    # команда — защищающая левые ворота (B).
    from aifootball.perception.teams import assign_roles

    rows = _field(80)
    for k in range(8):
        rows += _kit_rows(100 + k, k * 10, 8, lambda t: (1.5, 10.0), 128.0, 190.0, 'B')
    res = assign_roles(pl.DataFrame(rows, schema=schemas.TRACKS), venue)
    assert all(_roles(res, 100 + k) == [('goalkeeper', 'B')] for k in range(8))
    assert _roles(res, 10) == [('player', 'A')]


def test_referee_kit_along_one_touchline(venue):
    # Салатовый судья ходит вдоль дальней бровки (y = 18 м, в 2 м от линии) по всему полю
    from aifootball.perception.teams import assign_roles

    rows = _field(60) + _kit_rows(200, 0, 60, lambda t: (5 + (t * 0.5) % 30, 18.0), 105.0, 175.0, 'B')
    res = assign_roles(pl.DataFrame(rows, schema=schemas.TRACKS), venue)
    assert _roles(res, 200) == [('referee', None)]


def test_team_colour_worn_by_three_at_once_is_not_a_kit(venue):
    # Трое в оранжевом одновременно у бровки — манишки команды, а не судья
    from aifootball.perception.teams import assign_roles

    rows = _field(60)
    for k in range(3):
        rows += _kit_rows(300 + k, 0, 60, lambda t, k=k: (5 + 8 * k + (t * 0.5) % 5, 18.0), 175.0, 175.0, 'B')
    res = assign_roles(pl.DataFrame(rows, schema=schemas.TRACKS), venue)
    assert all(_roles(res, 300 + k) == [('player', 'B')] for k in range(3))


def test_one_goalkeeper_per_goal_at_a_time(venue):
    # В затяжной атаке у левых ворот двое по 30 с; вратарь — тот, кто стоит в самих воротах (x = 1 м)
    from aifootball.perception.teams import assign_roles

    rows = (
        _field(40)
        + _kit_rows(400, 0, 30, lambda t: (1.0, 10.0), 160.0, 130.0, 'B')
        + _kit_rows(401, 0, 30, lambda t: (5.5, 11.0), 100.0, 130.0, 'A')
    )
    res = assign_roles(pl.DataFrame(rows, schema=schemas.TRACKS), venue)
    assert _roles(res, 400) == [('goalkeeper', 'B')]
    assert _roles(res, 401) == [('player', 'A')]
