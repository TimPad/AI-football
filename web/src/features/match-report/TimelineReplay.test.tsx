import { fireEvent, render, screen, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import type { PublicProtocol } from '../../api/domain';
import { MatchTimeline } from './MatchTimeline';

const protocol = {
  regulation: { rules: { periods_s: [1200, 1200] } },
  lineup: [],
  protocol: {
    events: [
      { id: 'later', kind: 'goal', side: 'away', period: 2, elapsed_ms: 1000 },
      { id: 'early', kind: 'goal', side: 'home', period: 1, elapsed_ms: 4000 },
      { id: 'without', kind: 'goal', side: 'home', period: 2, elapsed_ms: null },
    ],
  },
} as unknown as PublicProtocol;

it.each([true, false])('opens the event in its own row after sorting, keyOnly=%s', (keyOnly) => {
  const open = vi.fn();
  const replay = (id: string) =>
    id === 'without' ? null : (
      <button type="button" onClick={() => open(id)}>
        3D-повтор
      </button>
    );
  render(<MatchTimeline value={protocol} keyOnly={keyOnly} renderReplay={replay} />);
  const rows = screen.getAllByRole('listitem').filter((el) => el.classList.contains('ev-row'));
  expect(rows).toHaveLength(3);
  fireEvent.click(within(rows[0]).getByRole('button'));
  fireEvent.click(within(rows[1]).getByRole('button'));
  expect(open.mock.calls).toEqual([['early'], ['later']]);
  expect(within(rows[2]).queryByRole('button')).toBeNull();
});
