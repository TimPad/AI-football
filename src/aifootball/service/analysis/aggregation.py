"""Combine verified fragments; never average averages or bridge track gaps."""


def _sum_maps(maps):
    return [[sum(column) for column in zip(*rows)] for rows in zip(*maps)]


def aggregate_player(fragments):
    result = {}
    for key in ['distance_m', 'observed_s', 'hsr_m', 'sprints']:
        values = [f.get(key) for f in fragments]
        result[key] = sum(values) if values and all(v is not None for v in values) else None
    # Максимум — по фрагментам, где скорость измерена: у короткого фрагмента устойчивой скорости может не быть.
    speeds = [f.get('vmax_ms') for f in fragments if f.get('vmax_ms') is not None]
    result['vmax_ms'] = max(speeds) if speeds else None
    observed, distance = result['observed_s'], result['distance_m']
    result['m_per_min'] = distance / observed * 60 if observed and distance is not None else None
    maps = [f.get('heatmap_s') for f in fragments]
    result['heatmap_s'] = _sum_maps(maps) if maps and all(m is not None for m in maps) else None
    result['metric_notes'] = {
        key: 'Недостаточно данных по одному или нескольким фрагментам' for key, value in result.items() if value is None
    }
    return result


def dense_heatmap(cells, length_m, width_m):
    """Разреженная тепловая карта короткого фрагмента [[x, y, секунды], …] — в сетку клеток 1 × 1 м."""
    import math

    grid = [[0.0] * math.ceil(width_m) for _ in range(math.ceil(length_m))]
    for x, y, seconds in cells:
        grid[x][y] += seconds
    return grid


def period_fragments(period, pitch, ids=None):
    """Показатели фрагментов периода по номеру трека: строки таблицы игроков и короткие фрагменты (fragments)
    с тепловой картой в виде сетки — для суммы по игроку и средних позиций."""
    out = {p['track_id']: p for p in period.get('players') or [] if ids is None or p['track_id'] in ids}
    for f in period.get('fragments') or []:
        if ids is not None and f['track_id'] not in ids:
            continue
        out[f['track_id']] = {
            **f,
            'heatmap_s': dense_heatmap(f['heatmap_cells'], pitch['length_m'], pitch['width_m']),
        }
    return out


def assigned_metrics(ids, metrics, split_time):
    values = aggregate_player([metrics.get(tid, split_time.get(tid, {})) for tid in ids])
    if any(tid in split_time for tid in ids):
        values['vmax_ms'] = None
        values['metric_notes']['vmax_ms'] = 'Нет скорости для одной или нескольких частей разрезанного трека'
    values['missing_track_ids'] = [tid for tid in ids if tid not in metrics]
    return values


def movement_inputs(run, job, attachment_root, ids, period=None):
    from aifootball.service.analysis.movement import recovered_fragments

    if period is None:
        period = next(p for p in run.report['periods'] if p['key'] == run.manifest['primary_period_key'])
    metrics = period_fragments(period, run.report['pitch'], ids)
    remaining = ids - metrics.keys()
    recovered = recovered_fragments(run, job, attachment_root, period, remaining)
    metrics.update(period_fragments({'fragments': list(recovered.values())}, run.report['pitch']))
    split_time = {
        t['track_id']: {
            'observed_s': sum(
                max(0, min(end, period_end) - max(start, period_start))
                for start, end in t['intervals']
                for period_start, period_end in period['spans']
            )
        }
        for t in run.tracks['tracks']
        if t.get('split_from') is not None and t['track_id'] in remaining and t['track_id'] not in recovered
    }
    return metrics, split_time, set(recovered)


def public_metrics(source):
    """Без номеров фрагментов, внутренних заметок и метаданных проверки."""
    return {
        key: source.get(key)
        for key in ('distance_m', 'observed_s', 'm_per_min', 'hsr_m', 'sprints', 'vmax_ms', 'heatmap_s')
    }


def player_halves(run, job, attachment_root, rows):
    """Показатели только из наблюдений своего тайма. Не делим итоги матча пропорционально времени."""
    if not rows:
        return {}
    assigned = {tid for row in rows for tid in row.track_ids}
    out = {}
    for period in run.report['periods']:
        key = period['key']
        if not (key.startswith('h') and key[1:].isdigit()):
            continue
        # У трека из другого тайма нет строки в этом периоде. Это не пропуск данных.
        ids = {
            t['track_id']
            for t in run.tracks['tracks']
            if t['track_id'] in assigned
            and any(start < b and end > a for start, end in t['intervals'] for a, b in period['spans'])
        }
        if not ids:
            continue
        metrics, split_time, _ = movement_inputs(run, job, attachment_root, ids, period)
        for row in rows:
            present = [tid for tid in row.track_ids if tid in ids]
            if not any(tid in metrics or tid in split_time for tid in present):
                continue
            values = assigned_metrics(present, metrics, split_time)
            result = public_metrics(values)
            # Для неполного тайма сохраняем только наблюдаемые клетки, без
            # экстраполяции на пропуски. Дистанция и темп по-прежнему неизвестны.
            if result['heatmap_s'] is None:
                maps = [metrics[tid]['heatmap_s'] for tid in present if metrics.get(tid, {}).get('heatmap_s')]
                if maps:
                    result['heatmap_s'] = _sum_maps(maps)
                    result['heatmap_partial'] = True
            out.setdefault(row.player_id, {})[key[1:]] = result
    return out


def restored_movement(run, job, attachment_root, rows):
    if attachment_root is None:
        return {}
    missing_rows = [row for row in rows if row.metrics.get('missing_track_ids')]
    if not missing_rows:
        return {}
    ids = {tid for row in missing_rows for tid in row.track_ids}
    metrics, split_time, recovered = movement_inputs(run, job, attachment_root, ids)
    return {
        row.player_id: assigned_metrics(row.track_ids, metrics, split_time)
        for row in missing_rows
        if recovered.intersection(row.metrics['missing_track_ids'])
    }
