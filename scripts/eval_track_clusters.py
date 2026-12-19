"""Замер групп похожих фрагментов модулем обработчика (analytics/track_clusters) на исправленной разметке.

Данные — data/people-reid: clean-final/<матч>.parquet (вырезка → фрагмент, игрок, команда процессора, время) и
emb/base.npz (SigLIP 2 по вырезкам). На фрагмент берутся до 12 вырезок равномерно по времени: резкость в разметке
не сохранена, обработчик же берёт самые резкие. Пользователь проходит группы от 20 с по убыванию времени: «назвать
группу» — 1 решение, «убрать чужой фрагмент» — 1 решение; затем галереи по модели «игрок против всех» на
названных фрагментах (p ≥ 0,9): 1 решение на галерею и по 1 на чужой фрагмент. Итог — решения и доля времени
команды, назначенная верно, и чистота групп по времени. У «Мархура» и РЕХАБа размечена только ВШЭ Ю.

Среднее для центрирования — по выбранным кадрам, как в обработчике. Замер 8.12 (188 / 75 / 82 решения) брал среднее
по всем вырезкам матча и только вырезки, общие с emb/tuned-<матч>.npz; в тех же условиях модуль даёт 187 / 75 / 83.

Запуск: .venv/bin/python scripts/eval_track_clusters.py --data data/people-reid
"""

import argparse
import collections
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aifootball.analytics.track_clusters import THRESHOLD, cluster_fragments, fragment_vectors

MATCHES = ['jwh', 'markhur', 'rehab']
MIN_FRAGMENTS = 20  # команда с меньшим числом размеченных фрагментов не размечалась и в замер не входит
GALLERY_P = 0.9


def fragments(data: Path, match: str, base_index: dict[str, int], count: int) -> list[dict]:
    rows = pl.read_parquet(data / 'clean-final' / f'{match}.parquet').sort('ts')
    out: dict = {}
    for r in rows.iter_rows(named=True):
        key = f'{match}/{r["key"]}.jpg'
        if key not in base_index:
            continue
        f = out.setdefault(
            r['fragment'],
            {'track_id': len(out), 'team': r['team'], 'player': r['player'], 'seconds': r['seconds'], 'crops': []},
        )
        f['crops'].append((r['ts'], base_index[key]))
    result = []
    for f in out.values():
        ts = [t for t, _ in f['crops']]
        pick = np.unique(np.linspace(0, len(f['crops']) - 1, min(count, len(f['crops']))).round().astype(int))
        result.append({**f, 'intervals': [[min(ts), max(ts)]], 'rows': [f['crops'][i][1] for i in pick]})
    return result


def simulate(frags: list[dict], vectors: np.ndarray, groups: list[list[int]], min_group_s: float) -> dict:
    sec = np.array([f['seconds'] for f in frags])
    truth = [f['player'] for f in frags]
    assigned: dict[int, str] = {}
    decisions = 0
    mixed = shown = wrong = 0
    for g in sorted(groups, key=lambda g: -sec[g].sum()):
        if sec[g].sum() < min_group_s:
            continue
        counts: collections.Counter = collections.Counter()
        for i in g:
            counts[truth[i]] += sec[i]
        name = counts.most_common(1)[0][0]
        shown += len(g)
        mixed += len(counts) > 1
        decisions += 1
        for i in g:
            if truth[i] == name:
                assigned[i] = name
            else:
                wrong += 1
                decisions += 1
    first = (decisions, sec[list(assigned)].sum() / sec.sum())
    gallery_wrong = 0
    players = sorted(set(assigned.values()))
    rest = [i for i in range(len(frags)) if i not in assigned]
    if len(players) >= 2 and rest:
        x = vectors[list(assigned)]
        y = np.array([assigned[i] for i in assigned])
        probs = {}
        for p in players:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(x, y == p)
            probs[p] = model.predict_proba(vectors[rest])[:, 1]
        galleries = collections.defaultdict(list)
        for k, i in enumerate(rest):
            p = max(players, key=lambda q: probs[q][k])
            if probs[p][k] >= GALLERY_P:
                galleries[p].append(i)
        for p, items in galleries.items():
            decisions += 1
            for i in items:
                if truth[i] == p:
                    assigned[i] = p
                else:
                    gallery_wrong += 1
                    decisions += 1
    # Для полного покрытия учитываем и остаток, который оператору придётся разобрать по одному.
    return {
        'first': first,
        'shown': shown,
        'mixed': mixed,
        'wrong': wrong,
        'gallery_wrong': gallery_wrong,
        'decisions': decisions,
        'remaining': len(frags) - len(assigned),
        'share': sec[list(assigned)].sum() / sec.sum(),
    }


def purity(frags: list[dict], groups: list[list[int]]) -> float:
    sec = np.array([f['seconds'] for f in frags])
    good = 0.0
    for g in groups:
        counts: collections.Counter = collections.Counter()
        for i in g:
            counts[frags[i]['player']] += sec[i]
        good += counts.most_common(1)[0][1]
    return good / sec.sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, default=Path('data/people-reid'))
    parser.add_argument('--threshold', type=float, default=THRESHOLD)
    parser.add_argument('--frames', type=int, default=12)
    parser.add_argument('--min-group-s', type=float, default=20.0)
    args = parser.parse_args()
    with np.load(args.data / 'emb' / 'base.npz') as base:
        base_index = {str(k): i for i, k in enumerate(base['keys'])}
        embeddings = base['emb']  # NpzFile распаковывает массив заново при каждом доступе.
    for match in MATCHES:
        frags = fragments(args.data, match, base_index, args.frames)
        frames = {f['track_id']: embeddings[f['rows']] for f in frags}
        clusters = cluster_fragments(frags, frames, args.threshold)
        vectors_by_id = fragment_vectors(frames)
        total, lines = 0, []
        for team in sorted({f['team'] for f in frags}):
            sub = [f for f in frags if f['team'] == team]
            if len(sub) < MIN_FRAGMENTS:
                continue
            by_cluster = collections.defaultdict(list)
            for i, f in enumerate(sub):
                by_cluster[clusters[f['track_id']][0]].append(i)
            groups = list(by_cluster.values())
            vectors = np.stack([vectors_by_id[f['track_id']] for f in sub])
            result = simulate(sub, vectors, groups, args.min_group_s)
            total += result['decisions']
            big = sum(1 for g in groups if sum(sub[i]['seconds'] for i in g) >= args.min_group_s)
            lines.append(
                f'{team}: фрагментов {len(sub)}, людей {len({f["player"] for f in sub})}, групп от '
                f'{args.min_group_s:.0f} с {big}, чистота {purity(sub, groups):.0%} | группы {result["first"][0]} реш '
                f'→ {result["first"][1]:.0%} | с галереями {result["decisions"]} реш → {result["share"]:.0%}'
                f' | смешанных групп {result["mixed"]}/{big}, чужих фрагментов {result["wrong"]}/{result["shown"]}'
                f' | в галереях снято {result["gallery_wrong"]}, остаток {result["remaining"]}, '
                f'до 100% {result["decisions"] + result["remaining"]} реш'
            )
        print(f'{match}: {total} решений', *lines, sep='\n  ', flush=True)


if __name__ == '__main__':
    main()
