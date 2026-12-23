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
  render(<ContactReview run={run} initialVersion="v20" initialOpen />);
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

it('prioritizes the V21 side, filters additions and keeps the original V20 votes', async () => {
  const fresh = { ...episode, kind: 'before_return', team: 'B', key: '300-5', source: 5, at: 80 };
  const votes = { '100-1': 'correct' };
  const v21 = { ...report, fingerprint: 'new', revision: 1, decisions: votes, episodes: [...report.episodes, fresh] };
  const api = vi
    .spyOn(client, 'api')
    .mockResolvedValueOnce(v21)
    .mockResolvedValueOnce({ ...v21, revision: 2, decisions: { ...votes, '300-5': 'unsure' } })
    .mockResolvedValueOnce({ ...report, decisions: votes, revision: 1 });
  render(<ContactReview run={run} initialOpen />);
  await screen.findByText(/Временная потеря/);
  expect(screen.getByLabelText('Пересечение игроков').getAttribute('src')).toContain('contacts-v21/300-5/clip');
  fireEvent.click(screen.getByRole('checkbox'));
  expect(screen.getAllByRole('option')).toHaveLength(1);
  fireEvent.click(screen.getByText('Неясно'));
  await screen.findByText('Сохранено · Неясно');
  expect(api.mock.calls[1][0]).toMatch(/contacts-v21\/300-5$/);
  expect(JSON.parse(String(api.mock.calls[1][1]?.body))).toEqual({
    revision: 1,
    fingerprint: 'new',
    verdict: 'unsure',
  });
  fireEvent.click(screen.getByRole('button', { name: 'V20' }));
  await screen.findByText('Сохранено · Верно');
  expect(api.mock.calls[2][0]).toMatch(/contacts-v20$/);
  expect(screen.queryByRole('checkbox')).toBeNull();
});

it('falls back to the installed V20 report when V21 has not been installed', async () => {
  vi.spyOn(client, 'api').mockResolvedValueOnce(null).mockResolvedValueOnce(report);
  render(<ContactReview run={run} initialOpen />);
  await screen.findByText('Короткий обмен перед обрывом');
  expect(screen.getByLabelText('Пересечение игроков').getAttribute('src')).toContain('contacts-v20/100-1/clip');
  expect(screen.queryByRole('button', { name: 'V21' })).toBeNull();
});

it('separates V26, resumes ungraded recoveries and advances across both sides', async () => {
  const match = { ...episode, kind: 'motion', resume: 4, support: [] };
  const link = { ...match, team: 'B', kind: 'edge', key: '2-9', source_review: 2, candidate_review: 9 };
  const r = {
    ...report,
    fingerprint: 'v26',
    episodes: [match, link, { ...link, key: '1-8', kind: 'pan' }],
    decisions: { '1-8': 'correct' },
    revision: 1,
  };
  const api = vi
    .spyOn(client, 'api')
    .mockResolvedValueOnce(r)
    .mockResolvedValueOnce({ ...r, decisions: { ...r.decisions, '2-9': 'unsure' }, revision: 2 });
  render(<ContactReview run={run} initialVersion="v26" initialOpen />);
  const clip = await screen.findByLabelText('Склейка фрагментов');
  expect(clip.getAttribute('src')).toContain('contacts-v26/2-9/clip');
  expect(screen.getByText('Игрок у края кадра')).toBeTruthy();
  expect(screen.queryByRole('button', { name: 'V20' })).toBeNull();
  fireEvent.click(screen.getByRole('checkbox'));
  expect(screen.getAllByRole('option')).toHaveLength(2);
  fireEvent.click(screen.getByText('Неясно'));
  await screen.findByText('Сохранено · Неясно');
  expect(api.mock.calls[1][0]).toMatch(/contacts-v26\/2-9$/);
  expect(JSON.parse(String(api.mock.calls[1][1]?.body))).toEqual({
    revision: 1,
    fingerprint: 'v26',
    verdict: 'unsure',
  });
  expect(screen.getByLabelText('Склейка фрагментов').getAttribute('src')).toContain('2-9/clip');
  fireEvent.click(screen.getByRole('checkbox'));
  fireEvent.click(screen.getByText(/К следующей без оценки/));
  expect(screen.getByLabelText('Склейка фрагментов').getAttribute('src')).toContain('100-1/clip');
  expect(screen.getByText('Без оценки')).toBeTruthy();
  expect(api).toHaveBeenCalledTimes(2);
});

it('shows zero proposals on a measured V26 side without borrowing the other team’s links', async () => {
  vi.spyOn(client, 'api').mockResolvedValueOnce({ ...report, episodes: [{ ...episode, kind: 'bridge', resume: 3.9 }] });
  render(<ContactReview run={run} initialVersion="v26" initialOpen />);
  await screen.findByText('Вторая связь с тем же игроком');
  fireEvent.click(screen.getByText(`${run.context.teams.away.name} · 0/0`));
  expect(screen.getByText(/нет склеек на проверку/)).toBeTruthy();
  expect(screen.queryByLabelText('Склейка фрагментов')).toBeNull();
  expect(screen.queryByText('Верно')).toBeNull();
});
