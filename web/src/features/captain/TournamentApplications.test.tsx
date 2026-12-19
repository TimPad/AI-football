import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import { TournamentApplications } from './TournamentApplications';

vi.mock('../auth/Auth', () => ({ useAuth: () => ({ session: { id: 'org' } }) }));
afterEach(() => {
  localStorage.clear();
  vi.unstubAllGlobals();
});

it('loads every page and keeps comments and decisions specific to one submission', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input) => {
      const url = new URL(String(input), 'http://localhost');
      if (!url.pathname.endsWith('/applications')) return Response.json({ items: [], total: 0 });
      const id = url.searchParams.get('offset');
      const application = {
        id,
        team_name: id === '0' ? 'Север' : 'Юг',
        revision: 1,
        status: 'submitted',
        submitted_version: { id, number: 1, payload: { players: [] } },
      };
      return Response.json({ items: [application], total: 2 });
    }),
  );
  render(
    <MemoryRouter>
      <TournamentApplications tid="cup" archived={false} />
    </MemoryRouter>,
  );
  const comments = await screen.findAllByLabelText('Комментарий организатора к заявке');
  expect(comments).toHaveLength(2);
  fireEvent.change(comments[0], { target: { value: 'Уточните номер' } });
  expect(screen.getByRole('button', { name: 'Вернуть на исправление Север' })).toBeEnabled();
  expect(screen.getByRole('button', { name: 'Вернуть на исправление Юг' })).toBeDisabled();
  expect(comments[1]).toHaveValue('');
});
