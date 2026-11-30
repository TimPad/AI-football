import { type ReactNode, type ThHTMLAttributes, useState } from 'react';

export type SortValue = number | string | boolean | null | undefined;
type Direction = 'asc' | 'desc';
type Sort = { key: string; dir: Direction };

const empty = (v: SortValue) => v == null || v === '' || (typeof v === 'number' && Number.isNaN(v));
const compare = (a: SortValue, b: SortValue) =>
  typeof a === 'number' && typeof b === 'number'
    ? a - b
    : typeof a === 'boolean' && typeof b === 'boolean'
      ? Number(a) - Number(b)
      : String(a).localeCompare(String(b), 'ru', { numeric: true, sensitivity: 'base' });

/** Порядок строк по выбранной колонке; пустые значения внизу при любом направлении, равные — в исходном порядке. */
export function sortRows<T>(rows: T[], get: (row: T) => SortValue, dir: Direction): T[] {
  const sign = dir === 'asc' ? 1 : -1;
  return rows
    .map((row, i) => ({ row, i, v: get(row) }))
    .sort((a, b) => {
      const ea = empty(a.v);
      const eb = empty(b.v);
      if (ea || eb) return ea === eb ? a.i - b.i : ea ? 1 : -1;
      return compare(a.v, b.v) * sign || a.i - b.i;
    })
    .map((x) => x.row);
}

// Сортировка таблицы по щелчку на заголовке: первый щелчок — числа по убыванию, текст по алфавиту, повторный —
// обратный порядок. Пока колонка не выбрана, строки идут в исходном порядке (как их отдал отчёт).
export function useSortable<T>(rows: T[], keys: Record<string, (row: T) => SortValue>) {
  const [sort, setSort] = useState<Sort | null>(null);
  const get = sort ? keys[sort.key] : undefined;
  const sorted = sort && get ? sortRows(rows, get, sort.dir) : rows;
  function toggle(key: string) {
    const getter = keys[key];
    if (!getter) return;
    if (sort?.key === key) {
      setSort({ key, dir: sort.dir === 'asc' ? 'desc' : 'asc' });
      return;
    }
    const sample = rows.map(getter).find((v) => !empty(v));
    setSort({ key, dir: typeof sample === 'number' || typeof sample === 'boolean' ? 'desc' : 'asc' });
  }
  function header(key: string, label: ReactNode, props: ThHTMLAttributes<HTMLTableCellElement> = {}) {
    const active = sort?.key === key;
    return (
      <th
        {...props}
        key={key}
        className={['sortable', props.className].filter(Boolean).join(' ')}
        aria-sort={active ? (sort.dir === 'asc' ? 'ascending' : 'descending') : undefined}
      >
        <button type="button" className="sort-button" onClick={() => toggle(key)}>
          {label}
          <span className={`sort-mark${active ? ' active' : ''}`} aria-hidden="true">
            {active ? (sort.dir === 'asc' ? '↑' : '↓') : '↕'}
          </span>
        </button>
      </th>
    );
  }
  return { rows: sorted, header, sort };
}
