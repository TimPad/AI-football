import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import * as client from '../../api/client';
import { ContactReview } from './ContactReview';
import { wideRun as run } from './identityFixtures';

afterEach(() => vi.restoreAllMocks());
const episode = {
  key: '100-1',
  team: 'A',
  source: 1,
  candidate: 2,
  source_review: 1,
  candidate_review: 7,
  kind: 'short',
  at: 10,
  focus: 3,
  fps: 25,
  support: [100, 101],
};
const report = {
  fingerprint: 'a',
  windows: { A: 9, B: 3 },
  protected: 1,
  revision: 0,
  decisions: {},
  episodes: [
    { ...episode, key: '88-3', kind: 'previous', support: [] },
    episode,
    { ...episode, key: '200-4', team: 'B', kind: 'previous', support: [] },
  ],
};

it('opens the new bounded exchange first and records only independent verdicts', async () => {
  const api = vi
    .spyOn(client, 'api')
    .mockResolvedValueOnce(report)
    .mockResolvedValueOnce({ ...report, revision: 1, decisions: { '100-1': 'wrong' } })
    .mockResolvedValueOnce({ ...report, revision: 2 });
  render(<ContactReview run={run} initialOpen />);
  await screen.findByText(/1 → 7\. Оценивайте только/);
  expect(screen.getByLabelText('Пересечение игроков').getAttribute('src')).toContain('contacts-v20/100-1/clip');
  fireEvent.click(screen.getByText('Ошибка'));
  await screen.findByText('Сохранено · Ошибка');
  expect(api.mock.calls[1][0]).toMatch(/contacts-v20\/100-1$/);
  expect(JSON.parse(String(api.mock.calls[1][1]?.body))).toEqual({ revision: 0, fingerprint: 'a', verdict: 'wrong' });
  fireEvent.click(screen.getByText('Снять оценку'));
  await screen.findByText('Без оценки');
  expect(JSON.parse(String(api.mock.calls[2][1]?.body)).verdict).toBeNull();
  fireEvent.click(screen.getByText(`${run.context.teams.away.name} · 0/1`));
  expect(screen.getByLabelText('Пересечение игроков').getAttribute('src')).toContain('/200-4/clip');
  expect(screen.getByText('Продолжение из V19')).toBeTruthy();
  fireEvent.click(screen.getByText('Свернуть'));
  expect(screen.queryByLabelText('Пересечение игроков')).toBeNull();
  expect(api).toHaveBeenCalledTimes(3);
});
