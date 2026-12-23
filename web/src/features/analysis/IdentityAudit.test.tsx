import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import * as client from '../../api/client';
import { IdentityAudit } from './IdentityAudit';
import { wideRun as run } from './identityFixtures';

afterEach(() => vi.restoreAllMocks());
const report = {
  revision: run.revision,
  coordinates: true,
  similarity: true,
  screening: true,
  teams: {
    A: { assigned: 5, comparable: 4, references: { p1: [1, 2, 8] } },
    B: { assigned: 0, comparable: 0, references: {} },
  },
  issues: [
    { kind: 'pair', team: 'A', track_ids: [1, 3], start: 10, end: 13, player_id: 'p1', frames: 31 },
    { kind: 'mixed', team: 'A', track_ids: [8], start: 300, end: 340, player_id: 'p1' },
  ],
};
it('checks saved assignments automatically and shows only synchronized frames on demand', async () => {
  const api = vi
    .spyOn(client, 'api')
    .mockResolvedValueOnce(report)
    .mockResolvedValueOnce({ frames: [9, 10, 11, 14].map((at_s) => ({ at_s, image: 'a' })) })
    .mockResolvedValueOnce({ frames: [10, 12, 14].map((at_s) => ({ at_s, image: 'b' })) });
  render(<IdentityAudit run={run} dirty />);
  fireEvent.click(await screen.findByText(/На проверку · 2/));
  expect(screen.getByText(/после сохранения/)).toBeTruthy();
  expect(api).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByText('Показать кадры'));
  expect(await screen.findAllByRole('img')).toHaveLength(2);
  expect(screen.getAllByText('0:10')).toHaveLength(2);
  fireEvent.click(screen.getByText('Далее'));
  expect(screen.getByText(/Внешний вид/)).toBeTruthy();
  expect(screen.queryAllByRole('img')).toHaveLength(0);
  fireEvent.click(screen.getByText(`${run.context.teams.away.name} · 0`));
  expect(screen.getByText(/Нет назначенных/)).toBeTruthy();
  expect(api.mock.calls.every(([, opts]) => !opts?.method)).toBe(true);
});

it('discards the previous revision, including confirmed versions, and shows partial coverage', async () => {
  const api = vi
    .spyOn(client, 'api')
    .mockResolvedValueOnce(report)
    .mockResolvedValueOnce({ ...report, revision: 1, issues: [], coordinates: false });
  const { rerender } = render(<IdentityAudit run={run} initialOpen />);
  await screen.findByText(/Треки 1 и 3/);
  rerender(<IdentityAudit run={{ ...run, revision: 1, status: 'confirmed' }} initialOpen />);
  expect(screen.queryByText(/Треки 1 и 3/)).toBeNull();
  await waitFor(() => expect(api.mock.calls[1][0]).toMatch(/identity-audit\?revision=1$/));
  expect(await screen.findByText(/Нет координат/)).toBeTruthy();
});

it('shows suggestions in confirmed versions and unassigned pairs without loading video up front', async () => {
  const api = vi.spyOn(client, 'api').mockResolvedValueOnce({
    ...report,
    suggestions: [{ team: 'A', player_id: 'p1', track_id: 4, evidence: [12] }],
    overlaps: [{ team: 'B', track_ids: [15, 18], start: 1, end: 3, frames: 18, iou: 0.72 }],
  });
  render(<IdentityAudit run={{ ...run, status: 'confirmed' }} initialOpen />);
  await screen.findByText(/Подсказки по свободным трекам/);
  fireEvent.click(screen.getByText(`${run.context.teams.away.name} · 1`));
  expect(screen.getByText(/Возможные двойные рамки/)).toBeTruthy();
  expect(api).toHaveBeenCalledTimes(1);
});
