import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { sortRows, useSortable } from './sortable';

type Row = { name: string; km: number | null };
const rows: Row[] = [
  { name: 'Борис', km: 3.1 },
  { name: 'анна', km: null },
  { name: 'Вера', km: 4.2 },
];

function Table() {
  const table = useSortable(rows, { name: (r) => r.name, km: (r) => r.km });
  return (
    <table>
      <thead>
        <tr>
          {table.header('name', 'Игрок')}
          {table.header('km', 'Дистанция')}
        </tr>
      </thead>
      <tbody>
        {table.rows.map((r) => (
          <tr key={r.name}>
            <td>{r.name}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
const order = () =>
  within(screen.getAllByRole('rowgroup')[1])
    .getAllByRole('row')
    .map((r) => r.textContent);

describe('sortable table', () => {
  it('keeps the report order until a column is chosen, then numbers go high first and empty last', () => {
    render(<Table />);
    expect(order()).toEqual(['Борис', 'анна', 'Вера']);
    fireEvent.click(screen.getByRole('button', { name: 'Дистанция' }));
    expect(order()).toEqual(['Вера', 'Борис', 'анна']);
    expect(screen.getByRole('columnheader', { name: 'Дистанция' })).toHaveAttribute('aria-sort', 'descending');
    fireEvent.click(screen.getByRole('button', { name: 'Дистанция' }));
    expect(order()).toEqual(['Борис', 'Вера', 'анна']);
    fireEvent.click(screen.getByRole('button', { name: 'Игрок' }));
    expect(order()).toEqual(['анна', 'Борис', 'Вера']);
    expect(screen.getByRole('columnheader', { name: 'Дистанция' })).not.toHaveAttribute('aria-sort');
  });

  it('sorts numbers inside text naturally and keeps ties in place', () => {
    const items = ['№10', '№9', '№9 запас'].map((name, i) => ({ name, i }));
    expect(sortRows(items, (r) => r.name, 'asc').map((r) => r.name)).toEqual(['№9', '№9 запас', '№10']);
    expect(sortRows(items, () => 1, 'desc').map((r) => r.i)).toEqual([0, 1, 2]);
  });
});
