"""Компенсация движения камеры для ByteTrack по привязке кадров к одному эталону."""

import numpy as np
import polars as pl

BOX = ('x1', 'y1', 'x2', 'y2')
MATRIX = tuple(f'h{i}' for i in range(9))


def camera_boxes(boxes: np.ndarray, transforms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает охватывающие рамки эталона и рамки без расширения при повороте.

    Центр, ширина и высота второй рамки вычисляются по проекциям центра и
    середин сторон. Оси камеры могут поворачиваться, поэтому длины меряем
    в 2D. В расчёте точки ног по-прежнему участвует охватывающая рамка.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    transforms = np.asarray(transforms, dtype=np.float64).reshape(-1, 3, 3)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or len(transforms) != len(boxes):
        raise ValueError('Для каждой рамки нужна одна матрица регистрации')
    x, y, r, b = boxes.T
    cx, cy = (x + r) / 2, (y + b) / 2
    xs = np.column_stack((x, r, r, x, cx, x, r, cx, cx))
    ys = np.column_stack((y, y, b, b, cy, cy, cy, y, b))

    def coord(i):
        return transforms[:, i, 0, None] * xs + transforms[:, i, 1, None] * ys + transforms[:, i, 2, None]

    z = coord(2)
    # У края панорамы горизонт проекции иногда пересекает рамку. Масштаб
    # в центре там не определён, оставляем исходный метод по четырём углам.
    crosses = (z.min(axis=1) <= 1e-10) & (z.max(axis=1) >= -1e-10)
    if np.any(np.abs(z[:, :4]) < 1e-10):
        raise ValueError('Угол рамки на границе проекции')
    z[crosses, 4:] = 1.0
    u, v = coord(0) / z, coord(1) / z
    corners = np.column_stack((u[:, :4].min(1), v[:, :4].min(1), u[:, :4].max(1), v[:, :4].max(1)))
    w = np.hypot(u[:, 6] - u[:, 5], v[:, 6] - v[:, 5]) / 2
    h = np.hypot(u[:, 8] - u[:, 7], v[:, 8] - v[:, 7]) / 2
    local = np.column_stack((u[:, 4] - w, v[:, 4] - h, u[:, 4] + w, v[:, 4] + h))
    local[crosses] = corners[crosses]
    for arr in (corners, local):
        if not np.isfinite(arr).all() or np.any(arr[:, 2:] <= arr[:, :2]):
            raise ValueError('Некорректная рамка после компенсации движения камеры')
    return corners.astype(np.float32), local.astype(np.float32)


def registered_people(people: pl.DataFrame, registration: pl.DataFrame, *, overlay=(), frame_size=None):
    """Фильтр по исходным пикселям, преобразование только для надёжных кадров."""
    missing = {'frame_id', 'ts', 'status', *MATRIX}.difference(registration.columns)
    if missing:
        raise ValueError(f'Нет столбцов регистрации: {sorted(missing)}')
    if not registration.schema['frame_id'].is_integer():
        raise ValueError('Нужны целые номера кадров регистрации')
    clock = registration.with_columns(
        pl.col('frame_id').cast(people.schema['frame_id']), pl.col('ts').cast(pl.Float64)
    ).sort('frame_id')
    if (
        clock.is_empty()
        or clock['frame_id'].null_count()
        or not np.isfinite(clock['ts'].to_numpy()).all()
        or clock['frame_id'].n_unique() != clock.height
        or not np.all(np.diff(clock['ts'].to_numpy()) > 0)
    ):
        raise ValueError('Некорректная временная шкала регистрации')
    frames = clock.select('frame_id', 'ts')
    if people.select('frame_id', 'ts').unique().join(frames, on=['frame_id', 'ts'], how='anti').height:
        raise ValueError('Кадры детекций и регистрации не совпадают')
    good = clock.filter(pl.col('status') == 'ok')
    data = people.join(good.select('frame_id'), on='frame_id', how='semi', maintain_order='left')
    if overlay:
        if not frame_size or not all(v and v > 0 for v in frame_size):
            raise ValueError('Для исключения графики нужны размеры кадра')
        x = (pl.col('x1') + pl.col('x2')) / (2 * frame_size[0])
        y = (pl.col('y1') + pl.col('y2')) / (2 * frame_size[1])
        for x1, y1, x2, y2 in overlay:
            data = data.filter(~(x.is_between(x1, x2) & y.is_between(y1, y2)))
    return data, frames, good


def registered_input(people: pl.DataFrame, registration: pl.DataFrame, *, overlay=(), frame_size=None):
    data, frames, good = registered_people(people, registration, overlay=overlay, frame_size=frame_size)
    indices = np.searchsorted(good['frame_id'].to_numpy(), data['frame_id'].to_numpy())
    matrices = good.select(MATRIX).cast(pl.Float64).to_numpy().reshape(-1, 3, 3)
    if not np.isfinite(matrices).all() or np.any(np.abs(np.linalg.det(matrices)) < 1e-12):
        raise ValueError('Некорректная матрица регистрации')
    boxes = data.select(BOX).to_numpy()
    reference = np.empty_like(boxes, dtype=np.float32)
    local = np.empty_like(reference)
    for i in range(0, len(boxes), 32768):
        subset = slice(i, i + 32768)
        reference[subset], local[subset] = camera_boxes(boxes[subset], matrices[indices[subset]])
    return data, frames, reference, local


def static_registration(detections: pl.DataFrame) -> pl.DataFrame:
    """Static cameras already observe the reference plane. Do not invent missing frames."""
    return (
        detections.select('frame_id', 'ts')
        .unique()
        .sort('frame_id')
        .with_columns(status=pl.lit('ok'), **{k: pl.lit(v) for k, v in zip(MATRIX, np.eye(3).flat, strict=True)})
    )
