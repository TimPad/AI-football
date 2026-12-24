import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import * as client from '../../api/client';
import { ConsensusReview } from './ConsensusReview';
import { wideRun as run } from './identityFixtures';

afterEach(() => vi.restoreAllMocks());
const row = {
  track_id: 4,
  team: 'A',
  kind: 'different',
  player_id: 'p1',
  label: 'Игрок 1',
  current: 'Игрок 2',
  examples: [1, 2, 8],
  votes: 72,
  tested: 90,
  alternatives: 3,
  overlap: false,
};
const report = {
  fingerprint: 'fixed',
  source: 'review',
  revision: 0,
  decisions: {},
  trials: 100,
  rows: [
    row,
    { ...row, track_id: 5, kind: 'free', current: null },
    { ...row, track_id: 7, team: 'B', kind: 'free', player_id: null, current: null, label: 'Синяя форма' },
  ],
};
const url = '/matches/match/analysis/runs/run/identity-v30';

it('loads only the active evidence, saves a separate vote and can return to it', async () => {
  const api = vi.spyOn(client, 'api').mockImplementation(async (path, options) => {
    if (path === url) return report;
    if (options?.method === 'PUT') return { revision: 1, decisions: { '4': 'correct' } };
    return { frames: [] };
  });
  render(<ConsensusReview run={run} />);
  const toggle = await screen.findByRole('button', { name: /Распределение игроков/ });
  expect(api).toHaveBeenCalledTimes(1);
  fireEvent.click(toggle);
  expect(screen.getByText('72 из 90')).toBeInTheDocument();
  await waitFor(() =>
    expect(api).toHaveBeenCalledWith(url.replace('identity-v30', 'track-glimpse/4'), expect.anything()),
  );
  fireEvent.click(screen.getByRole('button', { name: 'Верно' }));
  await screen.findByRole('button', { name: 'Вернуться к оценке' });
  expect(api).toHaveBeenCalledWith(url + '/4', {
    method: 'PUT',
    body: JSON.stringify({ fingerprint: 'fixed', revision: 0, verdict: 'correct' }),
  });
  fireEvent.click(screen.getByRole('button', { name: 'Вернуться к оценке' }));
  expect(screen.getByRole('button', { name: 'Верно' })).toHaveAttribute('aria-pressed', 'true');
  fireEvent.click(screen.getByRole('button', { name: /Юг/ }));
  expect(screen.getByText(/Визуальный профиль/)).toBeInTheDocument();
  expect(api.mock.calls.filter(([, opt]) => opt?.method === 'PUT')).toHaveLength(1);
});

it('blocks voting with a dirty editor and does not advance on a failed save', async () => {
  const api = vi.spyOn(client, 'api').mockImplementation(async (path, options) => {
    if (path === url) return report;
    if (options?.method === 'PUT') throw new Error('Устарело');
    return null;
  });
  const view = render(<ConsensusReview run={run} initialOpen dirty />);
  expect(await screen.findByRole('button', { name: 'Ошибка' })).toBeDisabled();
  view.rerender(<ConsensusReview run={run} initialOpen />);
  fireEvent.click(screen.getByRole('button', { name: 'Ошибка' }));
  await screen.findByRole('button', { name: 'Обновить оценки' });
  expect(screen.getByText(/Другой вариант V30/)).toBeInTheDocument();
  expect(api.mock.calls.filter(([, opt]) => opt?.method === 'PUT')).toHaveLength(1);
});

it('separates strict majorities from ties without hiding rare disagreements by default', async () => {
  vi.spyOn(client, 'api').mockImplementation(async (path) =>
    path === url ? { ...report, rows: [{ ...row, track_id: 6, votes: 45 }, row] } : null,
  );
  render(<ConsensusReview run={run} initialOpen />);
  const toggle = await screen.findByRole('button', { name: 'Больше 50% · 1' });
  expect(screen.getByText('1 из 2')).toBeInTheDocument();
  fireEvent.click(toggle);
  expect(screen.getByText('1 из 1')).toBeInTheDocument();
  expect(screen.getByText('72 из 90')).toBeInTheDocument();
  fireEvent.click(toggle);
  fireEvent.click(screen.getByRole('button', { name: 'Дальше' }));
  expect(screen.getByText('45 из 90')).toBeInTheDocument();
});
