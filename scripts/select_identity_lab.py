"""Select hyperparameters without using the target match for tuning or training."""

import argparse
import json
from pathlib import Path

import polars as pl

CURRENT = {'edges': 'current', 'groups': 'siglip/average/0.45'}


def tables(folder, games, kind):
    rows = []
    for seg in ('raw', 'gap'):
        for game in games:
            other = ''.join(g for g in games if g != game)
            for letter in 'AB':
                alias = game + letter
                meta = json.loads((folder / f'{seg}-{alias}.json').read_text())
                meta['mixed_fragments'] = meta.pop('mixed')
                for omitted in ['fixed', '*', *other]:
                    train = 'fixed' if omitted == 'fixed' else other.replace(omitted, '')
                    base = folder / f'{seg}-{alias}-{train}'
                    if not base.with_suffix('.done').is_file():
                        raise ValueError(f'Incomplete sweep {base}')
                    tab = pl.read_csv(base.with_suffix(f'.{kind}.csv'))
                    rows.append(
                        tab.with_columns(
                            **{k: pl.lit(v) for k, v in meta.items()},
                            seg=pl.lit(seg),
                            side=pl.lit(alias),
                            game=pl.lit(game),
                            holdout=pl.lit(omitted),
                        )
                    )
    return pl.concat(rows).with_columns(eligible=pl.col('known') >= 0.25 * pl.col('rows'))


def rank(tab, kind, mode):
    if mode == 'workload':
        # Compare exactly the same track boundaries as the baseline.
        tab = tab.filter(pl.col('seg') == 'raw')
        prev = tab.filter(pl.col('config') == CURRENT[kind])
        if kind == 'edges':
            return (
                tab.group_by('seg', 'config')
                .agg(pl.col('tp', 'fp').sum())
                .with_columns(pass_gate=pl.col('fp') * 2 <= prev['fp'].sum())
                .sort(['pass_gate', 'tp', 'fp', 'config'], descending=[True, True, False, False])
            )
        return (
            tab.group_by('seg', 'config')
            .agg(pl.col('groups', 'wrong').sum(), pl.col('recall').mean())
            .with_columns(
                pass_gate=(pl.col('groups') <= prev['groups'].sum()) & (pl.col('recall') >= 0.9 * prev['recall'].mean())
            )
            .sort(['pass_gate', 'wrong', 'groups', 'config'], descending=[True, False, False, False])
        )
    if kind == 'edges':
        grouped = (
            tab.with_columns(hit=pl.col('tp') / (pl.col('tp') + pl.col('fp')).clip(1))
            .group_by('seg', 'config')
            .agg(pl.col('tp', 'fp', 'unverified').sum(), pl.col('hit').min().alias('worst'))
        )
        grouped = grouped.with_columns(precision=pl.col('tp') / (pl.col('tp') + pl.col('fp')).clip(1))
        floor, worst = {'safe': (0.98, 0.95), 'balanced': (0.95, 0.90), 'strict': (0.995, 0.98)}[mode]
        ok = (pl.col('precision') >= floor) & (pl.col('worst') >= worst)
        return grouped.with_columns(pass_gate=ok).sort(
            ['pass_gate', 'tp', 'fp', 'config', 'seg'], descending=[True, True, False, False, False]
        )
    grouped = tab.group_by('seg', 'config').agg(
        pl.col('precision', 'recall', 'purity', 'f1').mean(),
        pl.col('purity').min().alias('worst'),
        pl.col('wrong', 'groups').sum(),
    )
    floor, worst = {'safe': (0.95, 0.90), 'balanced': (0.90, 0.80), 'strict': (0.98, 0.96)}[mode]
    ok = (pl.col('purity') >= floor) & (pl.col('worst') >= worst)
    return grouped.with_columns(pass_gate=ok).sort(
        ['pass_gate', 'f1', 'purity', 'config', 'seg'], descending=[True, True, True, False, False]
    )


def choose(table, games, kind, out):
    predictions = table.filter(pl.col('holdout').is_in(['fixed', '*']))
    predictions.write_csv(out / f'all-{kind}.csv')
    selected = []
    for target in games:
        # Inner score for validation game V was trained on games minus V and minus target.
        train = table.filter(
            pl.col('eligible') & (pl.col('game') != target) & pl.col('holdout').is_in(['fixed', target])
        )
        test = predictions.filter(pl.col('game') == target)
        for mode in ('current', 'safe', 'balanced', 'strict', 'workload'):
            if mode == 'current':
                config, seg = CURRENT[kind], 'raw'
            else:
                ranking = rank(train, kind, mode)
                first = ranking.row(0, named=True)
                if not first['pass_gate']:
                    raise ValueError(f'No eligible {mode} settings for {target}')
                config, seg = first['config'], first['seg']
                if mode == 'safe':
                    ranking.write_csv(out / f'rank-{target}-{kind}.csv')
            chosen = test.filter((pl.col('config') == config) & (pl.col('seg') == seg))
            if len(chosen) != 2:
                raise ValueError((target, config))
            selected.append(chosen.with_columns(mode=pl.lit(mode)))
    result = pl.concat(selected)
    result.write_csv(out / f'selected-{kind}.csv')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('games')
    args = parser.parse_args()
    for kind in CURRENT:
        choose(tables(args.folder, args.games, kind), args.games, kind, args.folder)


if __name__ == '__main__':
    main()
