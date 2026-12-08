"""Группы похожих по внешности фрагментов матча для разметки игроков решением на группу.

Признак — SigLIP 2 по кадрам фрагмента. Каждый кадр нормируется, из него вычитается среднее всех кадров собираемых
фрагментов матча (обе команды), результат снова нормируется; вектор фрагмента — нормированное среднее его кадров.
Вычитание убирает общие для всех кадров зал, свет и ракурс: у сырого SigLIP косинус почти любой пары выше 0,8.

Внутри команды — средняя связь по косинусу: на каждом шаге сливается пара групп с наибольшим средним сходством,
пока оно не ниже THRESHOLD. Группы, где есть фрагменты, видные одновременно дольше OVERLAP_S, не сливаются. Номера
групп сквозные: сначала команда A, затем B, внутри — по убыванию общего времени, началу и меньшему треку.

Замер на исправленной разметке JWH, «Мархура» и РЕХАБа (openspec/changes/add-track-clusters/design.md): 75–188
решений до 90–97% времени матча, чистота групп 89–97%; scripts/eval_track_clusters.py повторяет его этим модулем.
"""

import numpy as np

THRESHOLD = 0.45
OVERLAP_S = 0.3


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)


def fragment_vectors(frames: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """{трек: единичный вектор фрагмента} по кадрам (k, 768), центрированным на общее среднее всех кадров."""
    units = {tid: _unit(np.asarray(f, dtype=np.float64)) for tid, f in frames.items() if len(f)}
    if not units:
        return {}
    mean = np.concatenate(list(units.values())).mean(0)
    return {tid: _unit(_unit(u - mean).mean(0)) for tid, u in units.items()}


def clash_matrix(intervals: list[list[list[float]]], overlap_s: float = OVERLAP_S) -> np.ndarray:
    """Матрица n×n: фрагменты i и j видны одновременно дольше overlap_s хотя бы на одной паре отрезков."""
    n = len(intervals)
    owner = np.array([i for i, spans in enumerate(intervals) for _ in spans], dtype=int)
    if not len(owner):
        return np.zeros((n, n), bool)
    spans = np.array([span for spans in intervals for span in spans], dtype=np.float64)
    start, end = spans[:, 0], spans[:, 1]
    touching = (np.minimum(end[:, None], end[None, :]) - np.maximum(start[:, None], start[None, :])) > overlap_s
    one_hot = np.zeros((len(owner), n), dtype=np.int64)
    one_hot[np.arange(len(owner)), owner] = 1
    out = (one_hot.T @ touching.astype(np.int64) @ one_hot) > 0
    np.fill_diagonal(out, False)
    return out


def average_linkage(vectors: np.ndarray, banned: np.ndarray, threshold: float = THRESHOLD) -> list[list[int]]:
    """Группы индексов: средняя связь по косинусу единичных векторов с запретом banned, пока среднее ≥ threshold."""
    n = len(vectors)
    if n == 0:
        return []
    total = (vectors @ vectors.T).astype(np.float64)
    banned = np.array(banned, dtype=bool)
    np.fill_diagonal(banned, True)
    size = np.ones(n)
    alive = np.ones(n, bool)
    groups = {i: [i] for i in range(n)}
    while True:
        avg = total / (size[:, None] * size[None, :])
        avg[banned | ~alive[:, None] | ~alive[None, :]] = -np.inf
        i, j = divmod(int(np.argmax(avg)), n)
        if avg[i, j] < threshold:
            return list(groups.values())
        groups[i] += groups.pop(j)
        total[i, :] += total[j, :]
        total[:, i] += total[:, j]
        banned[i, :] |= banned[j, :]
        banned[:, i] |= banned[:, j]
        banned[i, i] = True
        size[i] += size[j]
        alive[j] = False


def _seconds(fragment: dict) -> float:
    return sum(end - start for start, end in fragment['intervals'])


def cluster_fragments(
    fragments: list[dict], frames: dict[int, np.ndarray], threshold: float = THRESHOLD
) -> dict[int, tuple[int, float]]:
    """{трек: (номер группы, сходство с группой)} для фрагментов команды A/B с кадрами.

    fragments — элементы индекса пакета (track_id, team, intervals); frames — {трек: векторы кадров (k, 768)}.
    Сходство — косинус вектора фрагмента с нормированным средним его группы, до 0,001.
    """
    usable = [f for f in fragments if f['team'] in ('A', 'B') and len(frames.get(f['track_id'], ()))]
    vectors = fragment_vectors({f['track_id']: frames[f['track_id']] for f in usable})
    out: dict[int, tuple[int, float]] = {}
    number = 0
    for team in ('A', 'B'):
        members = [f for f in usable if f['team'] == team]
        if not members:
            continue
        v = np.stack([vectors[f['track_id']] for f in members])
        groups = average_linkage(v, clash_matrix([f['intervals'] for f in members]), threshold)

        def order(group: list[int], members: list[dict] = members) -> tuple[float, float, int]:
            return (
                -sum(_seconds(members[i]) for i in group),
                min(start for i in group for start, _ in members[i]['intervals']),
                min(members[i]['track_id'] for i in group),
            )

        for group in sorted(groups, key=order):
            centre = _unit(v[group].mean(0))
            for i in group:
                fit = float(np.clip(v[i] @ centre, -1.0, 1.0))
                out[int(members[i]['track_id'])] = (number, round(fit, 3))
            number += 1
    return out
