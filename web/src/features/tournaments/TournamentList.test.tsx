import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { expect, it, vi } from 'vitest';
import { TournamentList } from './TournamentList';

vi.mock('../../api/client', () => ({
  all: async () => [
    { id: '1', name: 'Орёл', season: '2026', archived: false, starts_on: '2026-11-01', ends_on: '2026-12-01' },
    { id: '2', name: 'Север', season: '2026', archived: false, starts_on: '2026-11-01', ends_on: '2026-12-01' },
  ],
}));

it('searches the current list, tolerates е/ё and restores results on clear', async () => {
  render(
    <MemoryRouter>
      <TournamentList />
    </MemoryRouter>,
  );
  await screen.findByText('Север');
  const search = screen.getByRole('searchbox', { name: 'Найти турнир' });
  fireEvent.change(search, { target: { value: 'ОРЕЛ' } });
  expect(screen.queryByText('Север')).toBeNull();
  expect(screen.getByText('Орёл')).toBeVisible();
  fireEvent.change(search, { target: { value: 'xyz' } });
  expect(screen.getByText('Совпадений нет')).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: 'Очистить поиск' }));
  expect(screen.getByText('Север')).toBeVisible();
  expect(search).toHaveFocus();
});
