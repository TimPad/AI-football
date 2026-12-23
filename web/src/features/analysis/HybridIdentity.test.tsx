import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import * as client from '../../api/client';
import { HybridIdentity } from './HybridIdentity';
import { wideRun as run } from './identityFixtures';

const examples = { p1: [1, 2, 3], p2: [4, 5, 6] };
const preview = {
  token: 'example',
  saved: {},
  automatic: [],
  available: { ...examples, p1: [1, 2, 3, 8] },
  examples,
  accepted: [
    { track_id: 9, player_id: 'p1', score: 0.97 },
    { track_id: 10, player_id: 'p2', score: 0.93 },
  ],
  review: [{ track_id: 7, reason: 'weak' }],
};
afterEach(() => vi.restoreAllMocks());

it('opens a read-only preview and submits only the reviewed team, examples and deferrals', async () => {
  const api = vi.spyOn(client, 'api').mockResolvedValue(preview);
  const apply = vi.fn().mockResolvedValue(run);
  const manual = vi.fn();
  render(
    <HybridIdentity run={run} disabled={false} onApply={apply} onView={vi.fn()} onManual={manual} onFrames={vi.fn()} />,
  );
  const confirm = await screen.findByText('Подтвердить примеры и распределить · 2');
  expect(api.mock.calls[0][0]).toMatch(/hybrid-preview$/);
  expect(apply).not.toHaveBeenCalled();
  fireEvent.click(screen.getAllByRole('checkbox')[0]);
  fireEvent.click(confirm);
  await waitFor(() =>
    expect(apply).toHaveBeenCalledWith({ team: 'A', examples, token: 'example', defer: [9], undo: false }),
  );
  expect(manual).not.toHaveBeenCalled();
});

it('recalculates when an example changes and isolates manual changes from automatic suggestions', async () => {
  const api = vi.spyOn(client, 'api').mockResolvedValue(preview);
  const apply = vi.fn(),
    manual = vi.fn();
  render(
    <HybridIdentity run={run} disabled={false} onApply={apply} onView={vi.fn()} onManual={manual} onFrames={vi.fn()} />,
  );
  const first = await screen.findByRole('combobox', { name: /игрок 1, пример 1/ });
  fireEvent.change(first, { target: { value: '8' } });
  await waitFor(() => expect(api).toHaveBeenCalledTimes(2));
  expect(JSON.parse(String(api.mock.calls[1][1]?.body)).examples.p1).toEqual([8, 2, 3]);
  fireEvent.click(screen.getByText('Назначить вручную'));
  fireEvent.change(screen.getByLabelText('Назначить игрока треку 7'), { target: { value: 'p2' } });
  expect(manual).toHaveBeenCalledWith(7, 'p2');
  expect(apply).not.toHaveBeenCalled();
});

it('opens frames for disputed examples without changing assignments', async () => {
  vi.spyOn(client, 'api').mockResolvedValue({
    ...preview,
    screened: true,
    blocked_examples: [
      { track_id: 11, player_id: 'p1', reason: 'profile' },
      { track_id: 12, player_id: 'p2', reason: 'mixed' },
      { track_id: 13, player_id: 'p1', reason: 'sparse' },
    ],
  });
  const apply = vi.fn(),
    manual = vi.fn(),
    frames = vi.fn();
  render(
    <HybridIdentity run={run} disabled={false} onApply={apply} onView={vi.fn()} onManual={manual} onFrames={frames} />,
  );
  fireEvent.click(await screen.findByText('Отбор примеров · исключено 3'));
  expect(screen.getByText(/Возможна смена игрока/)).toBeTruthy();
  expect(screen.getByText(/Больше похож на примеры/)).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Трек 12' }));
  expect(frames).toHaveBeenCalledWith(12);
  expect(manual).not.toHaveBeenCalled();
  expect(apply).not.toHaveBeenCalled();
});

it('requires an opt-in for geometry and only previews an alternative triple', async () => {
  const api = vi.spyOn(client, 'api').mockResolvedValue({
    ...preview,
    recommended: { p1: [8, 2, 3] },
    accepted: [preview.accepted[0], { ...preview.accepted[1], evidence: [3] }],
  });
  const apply = vi.fn();
  render(
    <HybridIdentity
      run={run}
      disabled={false}
      onApply={apply}
      onView={vi.fn()}
      onManual={vi.fn()}
      onFrames={vi.fn()}
    />,
  );
  await screen.findByText('Подтвердить примеры и распределить · 1');
  expect((screen.getAllByRole('checkbox')[1] as HTMLInputElement).checked).toBe(false);
  fireEvent.click(screen.getByText(/Сравнить на трёх примерах/));
  expect(screen.getByText(/Дополнительные кадры для проверки/)).toBeTruthy();
  expect(api).toHaveBeenCalledTimes(1);
  expect(apply).not.toHaveBeenCalled();
});
