import { fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes, useParams } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import { CaptainShell } from './CaptainShell';
import { CaptainHome } from './CaptainTeamPage';

vi.mock('./CaptainAuth', () => ({ useCaptainAuth: () => ({ session: { id: 'captain', display_name: 'Капитан' } }) }));
afterEach(() => vi.unstubAllGlobals());

function CurrentTeam() {
  return <h1>Заявки {useParams().id}</h1>;
}

it('opens applications directly and keeps this section when changing teams', async () => {
  const teams = [
    { id: 'one', name: 'Север', players: [] },
    { id: 'two', name: 'Юг', players: [] },
  ];
  const fetch = vi.fn(async () => new Response(JSON.stringify({ items: teams })));
  vi.stubGlobal('fetch', fetch);
  render(
    <MemoryRouter initialEntries={['/captain']}>
      <Routes>
        <Route element={<CaptainShell />}>
          <Route path="/captain" element={<CaptainHome />} />
          <Route path="/captain/teams/:id/applications" element={<CurrentTeam />} />
        </Route>
      </Routes>
    </MemoryRouter>,
  );
  const applications = await screen.findByRole('link', { name: 'Турниры и заявки · Север' });
  expect(fetch).toHaveBeenCalledTimes(1);
  expect(screen.queryByLabelText('Моя команда')).not.toBeInTheDocument();
  fireEvent.click(applications);
  expect(await screen.findByRole('heading', { name: 'Заявки one' })).toBeVisible();
  fireEvent.change(await screen.findByLabelText('Моя команда'), { target: { value: 'two' } });
  await screen.findByRole('heading', { name: 'Заявки two' });
  expect(screen.getByRole('link', { name: 'Турниры и заявки' })).toHaveAttribute('aria-current', 'page');
  expect(screen.getByRole('link', { name: 'Состав' })).toHaveAttribute('href', '/captain/teams/two');
});
