import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, expect, test, vi } from 'vitest';
import { PublicPlayerPage } from './PublicPlayerPage';
import { PublicTeamPage } from './PublicTeamPage';

vi.mock('../ratings/PlayerRatingHistory', () => ({
  PlayerRatingHistory: () => <p>Рейтинг в этом турнире пока не доступен.</p>,
}));
afterEach(() => vi.unstubAllGlobals());
const tid = '11111111-1111-4111-8111-111111111111',
  team = '22222222-2222-4222-8222-222222222222',
  pid = '33333333-3333-4333-8333-333333333333';
test('keeps the average map open across halves, reloads only actions and resets the half on match change', async () => {
  const user = userEvent.setup();
  const log: string[] = [];
  const items = ['one', 'two'].map((match_id, i) => ({
    match_id,
    protocol_public_id: 'p' + i,
    tournament_name: 'Лига',
    team_name: 'Север',
    opponent_name: 'Юг ' + i,
    scheduled_at: '2026-10-20T16:00:00Z',
    timezone: 'Europe/Moscow',
    side: 'home',
    goals_for: 1,
    goals_against: 0,
  }));
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url) => {
      const path = String(url);
      log.push(path);
      const ok = (body: unknown) => new Response(JSON.stringify(body));
      if (path.includes('/players/'))
        return ok({ id: pid, display_name: 'Иван', teams: { items: [], total: 0 }, appearances: { items, total: 2 } });
      if (path.endsWith('/analysis'))
        return ok({
          pitch: { length_m: 40, width_m: 20, cell_m: 20, orientation: 'camera' },
          players: [
            {
              player_id: pid,
              display_name: 'Иван',
              side: 'home',
              metrics: { heatmap_s: [[1], [1]], distance_m: path.includes('/two/') ? 503 : 700 },
              period_metrics: {
                '1': { heatmap_s: [[1], [0]], distance_m: 320 },
                '2': { heatmap_s: [[0], [1]], distance_m: 380 },
              },
            },
          ],
        });
      return new Response('{}', { status: 404 });
    }),
  );
  render(
    <MemoryRouter initialEntries={[`/watch/players/${pid}`]}>
      <Routes>
        <Route path="/watch/players/:id" element={<PublicPlayerPage />} />
      </Routes>
    </MemoryRouter>,
  );
  await user.click(await screen.findByRole('button', { name: 'Средняя позиция' }));
  expect(screen.getByRole('img')).toHaveAccessibleName(/20 × 10 м/);
  await user.click(screen.getByRole('button', { name: '2-й тайм' }));
  expect(await screen.findByText('380')).toBeVisible();
  expect(screen.queryByText('700')).toBeNull();
  expect(screen.getByRole('img')).toHaveAccessibleName(/30 × 10 м/);
  expect(log.filter((p) => p.endsWith('/analysis'))).toHaveLength(1);
  await user.selectOptions(screen.getByLabelText('Матч игрока'), 'two');
  await waitFor(() => expect(screen.getByText('503')).toBeVisible());
  expect(screen.getByRole('button', { name: 'Весь матч' })).toHaveAttribute('aria-pressed', 'true');
  expect(log.some((p) => p.endsWith('/two/action-stats?period=all'))).toBe(true);
});
test('a team without a published protocol shows schedule and an honest empty roster', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(
      async (input) =>
        new Response(
          JSON.stringify(
            String(input).includes('/matches')
              ? { items: [], total: 0 }
              : {
                  id: team,
                  name: 'Север',
                  tournament: { id: tid, name: 'Кубок', timezone: 'Europe/Moscow' },
                  players: { items: [], total: 0 },
                },
          ),
        ),
    ),
  );
  render(
    <MemoryRouter initialEntries={[`/watch/tournaments/${tid}/teams/${team}`]}>
      <Routes>
        <Route path="/watch/tournaments/:id/teams/:teamId" element={<PublicTeamPage />} />
      </Routes>
    </MemoryRouter>,
  );
  await screen.findByRole('heading', { name: 'Север' });
  expect(screen.getByText('Состав ещё не опубликован')).toBeInTheDocument();
  expect(screen.getByRole('heading', { name: 'Матчи команды' })).toBeInTheDocument();
});
test('a player with a published lineup opens even without a rating', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(
      async () =>
        new Response(
          JSON.stringify({
            id: pid,
            display_name: 'Иван из протокола',
            teams: {
              items: [{ team_id: team, team_name: 'Север', tournament_id: tid, tournament_name: 'Кубок' }],
              total: 1,
            },
            appearances: {
              items: [
                {
                  match_id: team,
                  display_name: 'Иван из протокола',
                  shirt_number: '7',
                  team_id: team,
                  team_name: 'Север',
                  tournament_id: tid,
                  tournament_name: 'Кубок',
                  scheduled_at: '2026-10-20T16:00:00Z',
                  timezone: 'Europe/Moscow',
                  side: 'home',
                  opponent_name: 'Юг',
                  goals_for: 3,
                  goals_against: 2,
                  goals: 1,
                  assists: null,
                },
              ],
              total: 1,
            },
            shirt_number: '7',
            team_name: 'Север',
          }),
        ),
    ),
  );
  render(
    <MemoryRouter initialEntries={[`/watch/players/${pid}?tournament_id=${tid}`]}>
      <Routes>
        <Route path="/watch/players/:id" element={<PublicPlayerPage />} />
      </Routes>
    </MemoryRouter>,
  );
  await screen.findByRole('heading', { name: 'Иван из протокола' });
  expect(screen.getByRole('heading', { name: 'Матчи' })).toBeInTheDocument();
  // Шапка: номер и команда; строка матча: дата без секунд, соперник, счёт и вклад игрока, без повтора имени.
  expect(screen.getByText('№ 7 · Север')).toBeInTheDocument();
  const row = screen.getByRole('link', { name: /Открыть матч против Юг/ });
  expect(row).toHaveTextContent('20 окт. 2026');
  expect(row).toHaveTextContent('против Юг');
  expect(row).toHaveTextContent('3 : 2');
  expect(row).toHaveTextContent('1 гол');
  expect(row).not.toHaveTextContent('Иван');
  expect(row).not.toHaveTextContent(/\d:\d\d:\d\d/);
  expect(screen.getByText('Рейтинг в этом турнире пока не доступен.')).toBeInTheDocument();
});
