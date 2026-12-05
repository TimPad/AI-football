"""Базовое деление треков на две команды по цвету формы.

Это заведомо простая версия для фазы 1: вратари и судьи попадут в одну из
двух команд. Роли разделяются в фазе 3, после замера качества на валидации.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import polars as pl

# Трек участвует в кластеризации, только если он достаточно долго был на поле:
# по короткому обрывку цвет формы определяется ненадёжно.
MIN_OBSERVATIONS = 10
# Короткая атака у ворот не должна превращать полевого игрока во вратаря.
GOALKEEPER_MIN_S = 20.0
GOAL_ZONE_M = 7.0  # зона у ворот с запасом относительно штрафной
GOAL_CENTER_M = 5.0  # ширина зоны относительно центра ворот
GOAL_DEEP_M = 3.0  # «в самих воротах»: ближе 3 м к линии ворот и к центру ворот
GOALKEEPER_OVERLAP_S = 1.0  # одновременность кандидатов во вратари — дольше передачи между треками
# Белая форма против тёмной одежды почти не различается по цветности (a, b): деление по ней отрезает
# жёлтых вратарей и судью (ВШЭ Ю — «Мархур»: 7 % наблюдений). Тогда в признаки входит яркость L.
# В футзале команды на поле 5 на 5, у меньшей команды должно быть около половины наблюдений.
MIN_TEAM_SHARE = 0.25
# L (0..255) разбросан втрое шире a и b, с весом 1 свет зала перебивает цвет формы
# (на пяти прошлых записях деление с весом 1/3 совпадает с прежним на 86–100 % треков, с весом 1 — на 76–93 %).
L_WEIGHT = 1 / 3
# Чужая форма — вратарь или судья, одетые не как полевые обеих команд (ВШЭ Ю — «Мархур»: жёлтый вратарь
# и салатовый судья при белой и тёмной командах; у жёлтых и салатовых треков до цветности команд 25–60, у полевых
# — до 15). Ищется по цветности (a, b): яркость в зале скачет, а цвет формы — нет. Треки одной чужой формы
# собираются в группу; группа, которая больше KIT_GOAL_SHARE времени стоит у ворот, — вратарь.
# Так роль получают и короткие обрывки трека вратаря, которым не хватает GOALKEEPER_MIN_S (у вратаря ВШЭ Ю
# вратарём был ~1 трек из 10).
KIT_OUTLIER_AB = 20.0
KIT_RADIUS_AB = 10.0  # жёлтый и салатовый — в 20 единицах друг от друга, разброс внутри формы ±4–8
# Форма, которую видели меньше 30 с, сама роль не получает (синий вратарь «Мархура» в конце матча — 49 с),
# а присоединяется к ближайшей заметной форме с тем же поведением (у ворот или нет) не дальше KIT_JOIN_AB:
# в тени жёлтый темнеет, и его цветность растягивается по b на 30 единиц.
KIT_MIN_S = 30.0
KIT_JOIN_AB = 30.0
KIT_GOAL_SHARE = 0.5
# Вратаря или судью в этой форме и похожих цветах одновременно видно не больше двух. Если трое и больше
# в KIT_CROWD_SHARE кадров — это цвет команды: манишки или команда без формы, где у каждого игрока своя
# одежда (ВШЭ Ю — JWH: игрок в оранжевой манишке №22 отдельной «формой», рядом по цвету — его партнёры;
# у жёлтого вратаря и салатового судьи «Мархура» таких кадров 0–0,2 %).
KIT_NEIGHBOUR_AB = 15.0
KIT_CROWD = 3
KIT_CROWD_SHARE = 0.02
# Судью по одной форме от игрока команды без формы не отличить (игрок РЕХАБ в тёмно-синей олимпийке —
# тоже «одна чужая форма»). Судья в футзале весь матч ходит вдоль своей бровки: форма — судья, только если
# больше половины времени в KIT_TOUCHLINE_M от боковой линии и 80 % времени по одну сторону поля
# (салатовый судья «Мархура»: 55 % и 86 %; манишки и олимпийки РЕХАБ и JWH: 12–58 % и 58–73 %).
# Иначе форма роли не даёт, и судью ищет прежнее правило бровки.
KIT_TOUCHLINE_M = 3.0
KIT_TOUCHLINE_SHARE = 0.5
KIT_SIDE_SHARE = 0.8


@dataclass(frozen=True)
class TeamColors:
    """Цвета формы команд в признаках features(): строка 0 — A, строка 1 — B."""

    centers: np.ndarray
    l_weight: float = 0.0  # 0 — только цветность (a, b)

    def features(self, l, a, b) -> np.ndarray:
        a = np.asarray(a, dtype=np.float64)
        lightness = np.asarray(l, dtype=np.float64) * self.l_weight if self.l_weight else np.zeros_like(a)
        return np.column_stack([lightness, a, np.asarray(b, dtype=np.float64)])


def assign_teams(tracks: pl.DataFrame, min_observations: int = MIN_OBSERVATIONS) -> pl.DataFrame:
    """Заполняет role и team. Длинные треки на поле — player A/B, остальные — unknown."""
    per_track = _track_colors(tracks, min_observations)
    if len(per_track) < 2:
        return tracks.with_columns(role=pl.lit('unknown'), team=pl.lit(None, dtype=pl.Utf8))

    labels, _ = _fit(per_track)
    teams = pl.DataFrame(
        {'track_id': per_track['track_id'], 'team_new': labels},
        schema={'track_id': pl.Int32, 'team_new': pl.Utf8},
    )
    return (
        tracks.drop('role', 'team')
        .join(teams, on='track_id', how='left')
        .rename({'team_new': 'team'})
        .with_columns(role=pl.when(pl.col('team').is_null()).then(pl.lit('unknown')).otherwise(pl.lit('player')))
        .select(tracks.columns)
    )


def team_colors(tracks: pl.DataFrame, min_observations: int = MIN_OBSERVATIONS) -> TeamColors | None:
    """Цвета формы команд, как в assign_teams. None — треков меньше двух."""
    per_track = _track_colors(tracks, min_observations)
    if len(per_track) < 2:
        return None
    return _fit(per_track)[1]


def _track_colors(tracks: pl.DataFrame, min_observations: int) -> pl.DataFrame:
    """Медианный цвет торса (L, a, b) каждого трека, достаточно долго бывшего на поле."""
    return (
        tracks.filter(pl.col('in_pitch') & pl.col('torso_a').is_not_nan())
        .group_by('track_id')
        .agg(
            n=pl.len(),
            l=pl.col('torso_l').median(),
            a=pl.col('torso_a').median(),
            b=pl.col('torso_b').median(),
        )
        .filter(pl.col('n') >= min_observations)
        .sort('track_id')
    )


def _fit(per_track: pl.DataFrame) -> tuple[list[str], TeamColors]:
    """Деление по цветности (a, b); если меньшей команде досталось меньше MIN_TEAM_SHARE наблюдений —
    с яркостью, и из двух берётся более ровное.

    Цветность — основной признак: освещение в зале неровное, а цвет формы от него почти не зависит.
    """
    weights = per_track['n'].to_numpy()
    best = None
    for l_weight in (0.0, L_WEIGHT):
        space = TeamColors(np.zeros((2, 3)), l_weight)
        labels, centers = _two_clusters(space.features(per_track['l'], per_track['a'], per_track['b']))
        share_a = weights[np.array(labels) == 'A'].sum() / weights.sum()
        smaller = min(share_a, 1.0 - share_a)
        if best is None or smaller > best[0]:
            best = (smaller, labels, TeamColors(centers, l_weight))
        if smaller >= MIN_TEAM_SHARE:
            break
    return best[1], best[2]


def assign_roles(tracks: pl.DataFrame, venue) -> pl.DataFrame:
    """Выделяет роли 'goalkeeper' и 'referee' по форме, позиции и поведению на поле.

    - Чужая форма (не похожая на обе команды): вратарь, если её треки в основном стоят у ворот, иначе судья.
    - Вратарь в форме команды: трек, удерживающийся у своих ворот не меньше GOALKEEPER_MIN_S, — если у этих
      ворот в тайме нет вратаря в своей форме.
    - Судья: объект, передвигающийся вдоль бровки без захода в игровую зону.
    Команда вратаря — защищающая его ворота в тайме; таймы — по перерыву или по смене ворот.
    """
    if tracks.is_empty() or venue.H is None:
        return tracks

    from aifootball.geometry.homography import apply_homography
    from aifootball.geometry.undistort import undistort_points

    on_pitch = tracks.filter(pl.col('in_pitch'))
    if on_pitch.is_empty():
        return tracks

    pixels = on_pitch.select('foot_x', 'foot_y').to_numpy()
    meters = apply_homography(venue.H, undistort_points(pixels, venue.calib))

    pos_df = on_pitch.select('frame_id', 'ts', 'track_id', 'team', 'role', 'in_pitch').with_columns(
        x_m=pl.Series(meters[:, 0]),
        y_m=pl.Series(meters[:, 1]),
    )

    from aifootball.analytics.periods import find_halves, in_period
    from aifootball.state.smooth import MAX_GAP_S

    kits = find_kits(on_pitch, pos_df, venue)
    kit_role = {tid: kit.role for kit in kits if kit.role for tid in kit.track_ids}
    kit_of = {tid: k for k, kit in enumerate(kits) if kit.role == 'goalkeeper' for tid in kit.track_ids}
    spans = find_halves(tracks, pos_df)
    if not spans:
        spans = [(float(tracks['ts'].min()), float(tracks['ts'].max()) + 1e-6)]
    # Роль одна на трек; направление и команда вратаря определяются по каждому тайму.
    gk_tracks = {}
    ref_tracks = {tid for tid, role in kit_role.items() if role == 'referee'}
    for span in spans:
        part = in_period(pos_df, [span])
        candidates = {}
        spans_of = {}  # трек -> (начало, конец) в тайме
        by_position = {}  # кандидаты в форме команды -> секунд в самих воротах
        kit_sides = {}  # форма вратаря -> {сторона: наблюдений}
        at_goal = {}  # трек вратарской формы -> доля наблюдений у ворот
        for (tid,), g in part.sort('track_id', 'ts').group_by('track_id', maintain_order=True):
            x, y, ts = (g[c].to_numpy() for c in ('x_m', 'y_m', 'ts'))
            spans_of[tid] = (float(ts[0]), float(ts[-1]))
            if kit_role.get(tid) == 'referee':
                continue
            if tid in kit_of:
                side = 'left' if np.median(x) < venue.length_m / 2 else 'right'
                candidates[tid] = side
                sides = kit_sides.setdefault(kit_of[tid], {'left': 0, 'right': 0})
                sides[side] += len(ts)
                at_goal[tid] = float(np.mean(np.minimum(x, venue.length_m - x) < GOAL_ZONE_M))
                continue
            if len(ts) < 5:
                continue
            y_med = float(np.median(y))
            if y_med < 0.4 or y_med > venue.width_m - 0.4:
                ref_tracks.add(tid)
                continue
            dt = np.diff(ts)
            continuous = (dt > 0) & (dt <= MAX_GAP_S)
            for side, near in (
                ('left', (x < GOAL_ZONE_M) & (abs(y - venue.width_m / 2) < GOAL_CENTER_M)),
                ('right', (x > venue.length_m - GOAL_ZONE_M) & (abs(y - venue.width_m / 2) < GOAL_CENTER_M)),
            ):
                observed = float(dt[continuous & near[:-1] & near[1:]].sum())
                stays_on_side = np.all(x < venue.length_m / 2) if side == 'left' else np.all(x > venue.length_m / 2)
                if observed >= GOALKEEPER_MIN_S and stays_on_side:
                    goal_x = 0.0 if side == 'left' else venue.length_m
                    deep = (abs(x - goal_x) < GOAL_DEEP_M) & (abs(y - venue.width_m / 2) < GOAL_DEEP_M)
                    candidates[tid] = side
                    by_position[tid] = float(dt[continuous & deep[:-1] & deep[1:]].sum())
        # Вратарь в своей форме весь тайм у одних ворот: его обрывки в середине поля и крупные планы трансляции
        # (позиция по ним неверна) получают сторону формы, если на ней KIT_SIDE_SHARE наблюдений.
        for tid in [t for t in candidates if t in kit_of]:
            sides = kit_sides[kit_of[tid]]
            main = max(sides, key=sides.get)
            if sides[main] >= KIT_SIDE_SHARE * sum(sides.values()):
                candidates[tid] = main
        # Вратарь у ворот один: сначала треки вратарской формы, стоящие у ворот, затем кандидаты в форме команды
        # по времени в самих воротах; одновременный с уже принятым у тех же ворот — не вратарь (ВШЭ Ю — «Мархур»,
        # 23-я минута: в затяжной атаке вратарями стали 5 треков сразу; полевые у ворот ВШЭ Ю). Обрывок формы
        # в середине поля (крупный план трансляции, РЕХАБ) вратаря у других ворот не вытесняет.
        kept = [(t, spans_of[t]) for t in candidates if t in kit_of and at_goal[t] >= KIT_GOAL_SHARE]
        for tid in sorted(by_position, key=lambda t: -by_position[t]):
            start, end = spans_of[tid]
            if any(
                candidates[other] == candidates[tid] and min(end, b) - max(start, a) > GOALKEEPER_OVERLAP_S
                for other, (a, b) in kept
            ):
                del candidates[tid]
            else:
                kept.append((tid, (start, end)))
        field = part.filter(~pl.col('track_id').is_in([*candidates, *ref_tracks]))
        sides = defending_sides(field)
        counts = dict(part.group_by('track_id').len().iter_rows())
        for tid, side in candidates.items():
            # Трек через перерыв — команда по тайму, где его больше.
            if tid in gk_tracks and gk_tracks[tid][0] >= counts[tid]:
                continue
            original = part.filter(pl.col('track_id') == tid)['team'].mode().first()
            gk_tracks[tid] = (counts[tid], sides[0 if side == 'left' else 1] if sides else original)
    gk_tracks = {tid: team for tid, (_, team) in gk_tracks.items()}

    if not gk_tracks and not ref_tracks:
        return tracks
    return tracks.with_columns(
        role=pl.Series(
            [
                'referee' if tid in ref_tracks else 'goalkeeper' if tid in gk_tracks else role
                for tid, role in tracks.select('track_id', 'role').iter_rows()
            ],
            dtype=pl.Utf8,
        ),
        team=pl.Series(
            [
                None if tid in ref_tracks else gk_tracks.get(tid, team)
                for tid, team in tracks.select('track_id', 'team').iter_rows()
            ],
            dtype=pl.Utf8,
        ),
    )


@dataclass(frozen=True)
class Kit:
    """Чужая форма: центр цветности (a, b), сколько секунд её видели, доля времени у ворот, её треки и роль
    (None — слишком редкая и не похожая на заметные формы)."""

    center: tuple[float, float]
    seconds: float
    goal_share: float
    track_ids: tuple[int, ...]
    role: str | None


def find_kits(on_pitch: pl.DataFrame, positions: pl.DataFrame, venue) -> list[Kit]:
    """Формы, не похожие на обе команды, от самой заметной.

    on_pitch — наблюдения на поле с цветом торса и командой по цвету; positions — те же наблюдения в метрах.
    """
    near_goal = ((pl.col('x_m') < GOAL_ZONE_M) | (pl.col('x_m') > venue.length_m - GOAL_ZONE_M)) & (
        (pl.col('y_m') - venue.width_m / 2).abs() < GOAL_CENTER_M
    )
    touchline = pl.min_horizontal(pl.col('y_m'), venue.width_m - pl.col('y_m')) < KIT_TOUCHLINE_M
    goal = positions.group_by('track_id').agg(
        goal=near_goal.mean(), touch=touchline.mean(), far=(pl.col('y_m') > venue.width_m / 2).mean()
    )
    per_track = (
        on_pitch.filter(pl.col('torso_a').is_not_nan())
        .group_by('track_id')
        .agg(n=pl.len(), a=pl.col('torso_a').median(), b=pl.col('torso_b').median(), team=pl.col('team').mode().first())
        .filter(pl.col('n') >= venue.min_team_observations)
        .join(goal, on='track_id', how='left')
        .sort('track_id')
    )
    players = per_track.filter(pl.col('team').is_in(['A', 'B']))
    if players['team'].n_unique() < 2:
        return []
    centers = np.array(
        [
            [np.average(g[c].to_numpy(), weights=g['n'].to_numpy()) for c in ('a', 'b')]
            for g in (players.filter(pl.col('team') == team) for team in ('A', 'B'))
        ]
    )
    ab = per_track.select('a', 'b').to_numpy().astype(np.float64)
    all_ab, all_ids = ab, per_track['track_id'].to_numpy()
    outlier = np.min(np.linalg.norm(ab[:, None, :] - centers[None], axis=2), axis=1) >= KIT_OUTLIER_AB
    if not outlier.any():
        return []
    ids, n = per_track['track_id'].to_numpy()[outlier], per_track['n'].to_numpy()[outlier]
    goal_share, touch, far = (
        np.nan_to_num(per_track[c].to_numpy()[outlier].astype(np.float64)) for c in ('goal', 'touch', 'far')
    )
    ab = ab[outlier]
    groups = _kit_groups(ab, n.astype(np.float64))
    times = on_pitch['ts'].unique().sort().to_numpy()
    steps = np.diff(times)
    step = float(np.median(steps[steps > 0])) if np.any(steps > 0) else 0.0
    present = on_pitch.select('frame_id', 'track_id').unique()

    def crowded(center) -> bool:
        similar = all_ids[np.linalg.norm(all_ab - center, axis=1) <= KIT_NEIGHBOUR_AB]
        together = present.filter(pl.col('track_id').is_in(similar.tolist())).group_by('frame_id').len()['len']
        return together.is_empty() or float((together >= KIT_CROWD).mean()) > KIT_CROWD_SHARE

    stats, behaviour = [], []
    for g in groups:
        w = n[g]
        share, side = np.average(goal_share[g], weights=w), np.average(far[g], weights=w)
        stats.append((np.average(ab[g], axis=0, weights=w), float(w.sum() * step), float(share)))
        if share >= KIT_GOAL_SHARE:
            behaviour.append('goalkeeper')
        elif np.average(touch[g], weights=w) >= KIT_TOUCHLINE_SHARE and max(side, 1 - side) >= KIT_SIDE_SHARE:
            behaviour.append('referee')
        else:
            behaviour.append(None)
    roles = [
        role if role and seconds >= KIT_MIN_S and not crowded(center) else None
        for (center, seconds, _), role in zip(stats, behaviour)
    ]
    final = list(roles)
    for k, (center, _, _) in enumerate(stats):
        if roles[k] is not None or behaviour[k] is None:
            continue
        near = [(np.linalg.norm(center - stats[j][0]), j) for j, role in enumerate(roles) if role == behaviour[k]]
        if near and min(near)[0] <= KIT_JOIN_AB and not crowded(center):
            final[k] = behaviour[k]
    kits = [
        Kit((float(c[0]), float(c[1])), seconds, share, tuple(int(t) for t in ids[g]), role)
        for g, (c, seconds, share), role in zip(groups, stats, final)
    ]
    return sorted(kits, key=lambda kit: -kit.seconds)


def _kit_groups(ab: np.ndarray, weights: np.ndarray) -> list[np.ndarray]:
    """Индексы треков по формам: жадно от самых длинных треков в радиусе KIT_RADIUS_AB, затем слияние форм,
    чьи центры ближе KIT_RADIUS_AB (тёмный и светлый жёлтый вратаря)."""
    member = np.full(len(ab), -1)
    centers = []
    for i in np.argsort(-weights, kind='stable'):
        dist = [np.linalg.norm(ab[i] - c) for c in centers]
        k = int(np.argmin(dist)) if dist else -1
        if k < 0 or dist[k] > KIT_RADIUS_AB:
            centers.append(ab[i].copy())
            k = len(centers) - 1
        member[i] = k
        inside = member == k
        centers[k] = np.average(ab[inside], axis=0, weights=weights[inside])
    merged = True
    while merged:
        merged = False
        labels = sorted(set(member.tolist()))
        for x in labels:
            for y in labels:
                if x < y and np.linalg.norm(centers[x] - centers[y]) <= KIT_RADIUS_AB:
                    member[member == y] = x
                    inside = member == x
                    centers[x] = np.average(ab[inside], axis=0, weights=weights[inside])
                    merged = True
                    break
            if merged:
                break
    return [np.flatnonzero(member == k) for k in sorted(set(member.tolist()))]


def defending_sides(positions: pl.DataFrame) -> tuple[str, str] | None:
    """Команды у левых и правых ворот по медиане полевых игроков; None — данных недостаточно."""
    med = (
        positions.filter(pl.col('team').is_in(['A', 'B']) & (pl.col('role') == 'player'))
        .group_by('team')
        .agg(pl.col('x_m').median())
        .sort('x_m')
    )
    if med.height != 2 or abs(med['x_m'][0] - med['x_m'][1]) < 1e-6:
        return None
    left = med['team'][0]
    return left, 'B' if left == 'A' else 'A'


def _two_clusters(features: np.ndarray) -> tuple[list[str], np.ndarray]:
    """k-means на 2 кластера: метки и центры (A, B). Имена стабильны: «A» — кластер с меньшим a (зеленее)."""
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    _, labels, centers = cv2.kmeans(features.astype(np.float32), 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    first = int(np.argmin(centers[:, 1]))
    names = ['A' if label == first else 'B' for label in labels.ravel()]
    return names, centers[[first, 1 - first]].astype(float)
