import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { expect, it, vi } from 'vitest';
import { api } from '../../api/client';
import type { Match } from '../../api/domain';
import preset from '../../test/preset.json';
import { EventForm, newEventDraft } from '../protocol/EventForm';
import { AddLineupPlayer } from './AddLineupPlayer';
import { Lineups } from './MatchPage';

vi.mock('../../api/client', () => ({ api: vi.fn(), errorText: (e: Error) => e.message, post: vi.fn(), all: vi.fn() }));
const match = {
  id: 'm',
  home_entry_id: 'h',
  away_entry_id: 'a',
  protocol: { draft: true },
  regulation: { rules: { match_roster_limit: 2 } },
  lineup: [
    { entry_player_id: 'p1', player_id: '1', side: 'home' },
    { entry_player_id: 'p2', player_id: '2', side: 'away' },
  ],
} as unknown as Match;
function player(id: string, active = true) {
  return { id: 'p' + id, player_id: id, shirt_number: id, active, player: { name: 'Игрок ' + id, archived: false } };
}
const home = {
  id: 'h',
  team: { name: 'Первая' },
  players: [player('1'), player('4'), player('5', false), player('6')],
};
const away = { id: 'a', team: { name: 'Вторая' }, players: [player('2')] };
it('can add a missing assistant to the current lineup without removing either team', async () => {
  vi.mocked(api).mockResolvedValue(home);
  const dispatch = vi.fn().mockResolvedValue(undefined);
  render(
    <MemoryRouter>
      <AddLineupPlayer match={match} side="home" dispatch={dispatch} />
    </MemoryRouter>,
  );
  await userEvent.click(screen.getByRole('button', { name: 'Добавить игрока из заявки' }));
  await userEvent.click(await screen.findByRole('button', { name: 'Добавить №4 · Игрок 4' }));
  expect(api).toHaveBeenCalledWith('/entries/h/players');
  expect(dispatch).toHaveBeenCalledWith({
    kind: 'set_lineup',
    payload: {
      players: [
        { entry_player_id: 'p1', side: 'home' },
        { entry_player_id: 'p2', side: 'away' },
        { entry_player_id: 'p4', side: 'home' },
      ],
    },
  });
});
it('refreshes team applications, preserves an unsaved selection and prevents exceeding the match limit', async () => {
  vi.mocked(api)
    .mockResolvedValueOnce({ ...home, players: home.players.slice(0, 2) })
    .mockResolvedValueOnce(away)
    .mockResolvedValueOnce(home)
    .mockResolvedValueOnce(away);
  const dispatch = vi.fn().mockResolvedValue(undefined);
  render(
    <MemoryRouter>
      <Lineups match={match} dispatch={dispatch} />
    </MemoryRouter>,
  );
  await userEvent.click(await screen.findByLabelText('4 · Игрок 4'));
  await userEvent.click(screen.getByRole('button', { name: 'Обновить заявки' }));
  expect(await screen.findByLabelText('6 · Игрок 6')).not.toBeChecked();
  expect(screen.getByLabelText('4 · Игрок 4')).toBeChecked();
  expect(screen.queryByLabelText('5 · Игрок 5')).not.toBeInTheDocument();
  await userEvent.click(screen.getByLabelText('6 · Игрок 6'));
  await waitFor(() => expect(screen.getByRole('button', { name: 'Сохранить составы' })).toBeDisabled());
  expect(dispatch).not.toHaveBeenCalled();
});

it('preserves the selected scorer while adding an assistant directly in the goal form', async () => {
  vi.mocked(api).mockResolvedValue(home);
  const save = vi.fn().mockResolvedValue(undefined);
  function Harness() {
    const [draft, setDraft] = useState(newEventDraft('goal'));
    const [value, setValue] = useState({
      ...match,
      home,
      away,
      protocol: { draft: true, events: [] },
      clock: { period: 1, phase: 'not_started', elapsed_ms: 0 },
      server_now_ms: 0,
      regulation: { rules: preset },
    } as unknown as Match);
    return (
      <EventForm
        match={value}
        draft={draft}
        onChange={setDraft}
        onSaved={save}
        onLineup={async (d) => {
          if (d.kind !== 'set_lineup') throw Error('wrong command');
          setValue({
            ...value,
            lineup: d.payload.players.map((p) => ({
              ...p,
              player_id: p.entry_player_id.slice(1),
              display_name: 'Игрок ' + p.entry_player_id.slice(1),
            })) as Match['lineup'],
          });
        }}
      />
    );
  }
  render(<Harness />);
  await userEvent.selectOptions(screen.getByLabelText('Автор гола'), '1');
  await userEvent.click(screen.getByRole('button', { name: 'Добавить игрока из заявки' }));
  await userEvent.click(await screen.findByRole('button', { name: 'Добавить №4 · Игрок 4' }));
  expect(screen.getByLabelText('Автор гола')).toHaveValue('1');
  expect(save).not.toHaveBeenCalled();
  await userEvent.selectOptions(screen.getByLabelText('Голевая передача'), '4');
  await userEvent.click(screen.getByRole('button', { name: 'Добавить событие' }));
  expect(save.mock.calls[0][0].payload.event).toMatchObject({ player_id: '1', assist_id: '4', assist_known: true });
});
