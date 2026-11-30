"""Команда части разрезанного трека по цвету формы на её собственных кадрах.

Режут трек, в котором смешались люди, а часть наследовала команду всего трека: игроки соперника оставались в списке
чужой команды (ВШЭ Ю — «Мархур», 30.11: у 16 из 18 неразмеченных частей ВШЭ на 85–100% кадров тёмная форма соперника).
Образцы формы — медианы цвета торса (Lab обработчика) по кадрам треков каждой команды и роли. Кадр части голосует
за ближайший образец в единицах разброса цвета внутри формы. Команда меняется, только когда за другую голосует не
меньше KIT_SHARE кадров; иначе остаётся команда исходного трека.
"""

from collections import Counter
from pathlib import Path

COLOUR = ('torso_l', 'torso_a', 'torso_b')
KIT_SHARE = 0.7  # «Мархур»: части однозначны — до 0,15 или от 0,85 кадров за ВШЭ
MIN_FRAMES = 10
MIN_KIT_FRAMES = 50
DISTINCT_KIT = 2.0  # форма вратаря отличима от полевой: расстояние образцов в разбросах цвета (ВШЭ — 7, «Мархур» — 0,4)
TEAMS = ('A', 'B')
ROLES = ('player', 'goalkeeper')


def _kits(frames):
    """Образцы формы (команда, роль, медиана цвета) и общий разброс цвета внутри формы по каждому каналу."""
    import numpy as np
    import polars as pl

    kits = (
        frames.group_by('team', 'role')
        .agg(
            pl.len().alias('n'),
            *[pl.col(c).median() for c in COLOUR],
            *[pl.col(c).var().alias(f'v_{c}') for c in COLOUR],
        )
        .filter(pl.col('n') >= MIN_KIT_FRAMES)
        .sort('team', 'role')
        .collect()
    )
    if set(kits['team']) != set(TEAMS):
        return None
    weights = (kits['n'] - 1).to_numpy()
    variance = kits.select([f'v_{c}' for c in COLOUR]).to_numpy()
    spread = np.maximum(np.sqrt((variance * weights[:, None]).sum(axis=0) / weights.sum()), 1.0)
    return kits['team'].to_list(), kits['role'].to_list(), kits.select(COLOUR).to_numpy(), spread


def kit_teams(coordinates: Path, parts: list[dict]) -> dict[int, tuple[str, str]]:
    """Номер части → (команда, роль) по форме, только для частей, чья форма уверенно другой команды.

    coordinates — tracks.parquet обработчика с цветом торса; без файла или без цвета ничего не меняется.
    """
    import numpy as np
    import polars as pl

    if not parts or not coordinates.is_file():
        return {}
    names = pl.scan_parquet(coordinates).collect_schema().names()
    if not {'track_id', 'ts', 'team', 'role', *COLOUR} <= set(names):
        return {}
    frames = pl.scan_parquet(coordinates).filter(
        pl.col('team').is_in(TEAMS)
        & pl.col('role').is_in(ROLES)
        & pl.all_horizontal([pl.col(c).is_finite() for c in COLOUR])
    )
    found = _kits(frames)
    if found is None:
        return {}
    kit_team, kit_role, centre, spread = found
    # Вратарь — только по своей форме: у «Мархура» она почти как у полевых (L 18 против 7), голоса делятся случайно.
    index = {(t, r): k for k, (t, r) in enumerate(zip(kit_team, kit_role))}
    goalkeeper_kits = {
        team: index[team, 'goalkeeper']
        for team in TEAMS
        if (team, 'goalkeeper') in index
        and (team, 'player') in index
        and np.sqrt((((centre[index[team, 'goalkeeper']] - centre[index[team, 'player']]) / spread) ** 2).sum())
        >= DISTINCT_KIT
    }
    sources = {part.get('split_from', part['track_id']) for part in parts}
    own = (
        pl.scan_parquet(coordinates)
        .filter(pl.col('track_id').is_in(sources) & pl.all_horizontal([pl.col(c).is_finite() for c in COLOUR]))
        .select('track_id', 'ts', *COLOUR)
        .collect()
    )
    changes = {}
    for part in parts:
        source = part.get('split_from', part['track_id'])
        rows = own.filter(
            (pl.col('track_id') == source)
            & pl.any_horizontal([pl.col('ts').is_between(a, b, closed='left') for a, b in part['intervals']])
        )
        if rows.height < MIN_FRAMES:
            continue
        colour = rows.select(COLOUR).to_numpy()
        nearest = (((colour[:, None, :] - centre[None]) / spread) ** 2).sum(axis=2).argmin(axis=1)
        votes = Counter(kit_team[k] for k in nearest)
        team, count = votes.most_common(1)[0]
        if team == part['team'] or count < KIT_SHARE * rows.height:
            continue
        keeper = goalkeeper_kits.get(team)
        role = 'goalkeeper' if keeper is not None and (nearest == keeper).sum() >= KIT_SHARE * rows.height else 'player'
        changes[part['track_id']] = (team, role)
    return changes


def apply_kit_teams(coordinates: Path, parts: list[dict]) -> int:
    """Переставить команду и роль частям в форме другой команды; вернуть число изменённых частей."""
    changes = kit_teams(coordinates, parts)
    for part in parts:
        if part['track_id'] in changes:
            part['team'], part['role'] = changes[part['track_id']]
    return len(changes)
