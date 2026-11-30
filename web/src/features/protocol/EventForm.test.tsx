import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { expect, it, vi } from 'vitest';
import type { Match } from '../../api/domain';
import preset from '../../test/preset.json';
import { EventForm, newEventDraft } from './EventForm';

const match = {
  lineup: [],
  home: { team: { name: 'Север' } },
  away: { team: { name: 'Юг' } },
  protocol: { events: [] },
  clock: { period: 1, phase: 'not_started', elapsed_ms: 0 },
  regulation: { rules: preset },
  server_now_ms: 0,
} as unknown as Match;
it('allows unknown author and time without inventing values', async () => {
  const save = vi.fn().mockResolvedValue(undefined);
  function Harness() {
    const [draft, setDraft] = useState(newEventDraft('goal'));
    return <EventForm match={match} draft={draft} onChange={setDraft} onSaved={save} />;
  }
  render(<Harness />);
  await userEvent.click(screen.getByRole('button', { name: 'Добавить событие' }));
  expect(save.mock.calls[0][0].payload.event).toMatchObject({
    kind: 'goal',
    player_id: null,
    elapsed_ms: null,
    period: null,
    assist_known: false,
  });
});
it('records successful penalty as one linked atomic episode', async () => {
  const save = vi.fn().mockResolvedValue(undefined);
  function Harness() {
    const [draft, setDraft] = useState(newEventDraft('penalty_attempt'));
    return <EventForm match={match} draft={draft} onChange={setDraft} onSaved={save} />;
  }
  render(<Harness />);
  await userEvent.selectOptions(screen.getByLabelText('Результат попытки'), 'goal');
  await userEvent.click(screen.getByRole('button', { name: 'Добавить событие' }));
  const { event, related_events } = save.mock.calls[0][0].payload;
  expect(event.kind).toBe('penalty_attempt');
  expect(related_events.map((e: { kind: string }) => e.kind)).toEqual(['penalty_awarded', 'goal']);
  expect(related_events[1].penalty_id).toBe(related_events[0].id);
  expect(event.penalty_id).toBe(related_events[0].id);
});

it('records a named assist with one selection and does not offer the scorer as an assistant', async () => {
  const save = vi.fn().mockResolvedValue(undefined);
  const lineup = [
    { player_id: 'p1', side: 'home', display_name: 'Алексей', shirt_number: '7' },
    { player_id: 'p2', side: 'home', display_name: 'Иван', shirt_number: '9' },
  ] as Match['lineup'];
  function Harness() {
    const [draft, setDraft] = useState(newEventDraft('goal'));
    return <EventForm match={{ ...match, lineup }} draft={draft} onChange={setDraft} onSaved={save} />;
  }
  render(<Harness />);
  const user = userEvent.setup();
  await user.selectOptions(screen.getByLabelText('Автор гола'), 'p1');
  const assists = screen.getByLabelText('Голевая передача');
  expect(assists).not.toHaveTextContent('Алексей');
  await user.selectOptions(assists, 'p2');
  await user.click(screen.getByRole('button', { name: 'Добавить событие' }));
  expect(save.mock.calls[0][0].payload.event).toMatchObject({ player_id: 'p1', assist_id: 'p2', assist_known: true });
});
