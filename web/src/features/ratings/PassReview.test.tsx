import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { PassReview } from './PassReview';

const H1 = '11111111-1111-4111-8111-111111111111',
  H2 = '22222222-2222-4222-8222-222222222222',
  A1 = '33333333-3333-4333-8333-333333333333';

const pass = (id: string, start: number, over: Record<string, unknown> = {}) => ({
  id,
  kind: 'pass',
  player_id: H1,
  recipient_id: H2,
  opponent_id: null,
  side: 'home',
  role: null,
  start_ms: start,
  end_ms: start + 1000,
  success: true,
  on_target: null,
  outcome: 'success',
  possession_id: null,
  start_xy: [10, 5],
  end_xy: [18, 6],
  attacking_direction: 'unknown',
  penalty_conceded: false,
  source_episode_id: null,
  source_video_ms: null,
  shot_id: null,
  decision: 'accepted',
  review: 'auto',
  notes: '',
  ...over,
});

function overview(auto = true, run: string | null = null) {
  const document = {
    clock_basis: 'video',
    analysis_scope: 'full_match',
    duration_ms: 240000,
    source_participation_version_id: null,
    source_analysis_run_id: run,
    source_protocol_version_id: null,
    actions: [
      pass('p1', 10000),
      pass('p2', 30000, { success: false, outcome: 'failure', recipient_id: null }),
      pass('p3', 50000, { review: undefined }),
    ],
    links: [],
    completeness: { passes: [{ status: 'partial', intervals: [[0, 240000]], player_ids: null }] },
    notes: '',
  };
  return {
    match_id: 'm1',
    match_revision: 7,
    revision: 1,
    current: {
      id: 'v1',
      revision: 1,
      status: 'confirmed',
      created_at: '2026-11-22T10:00:00Z',
      auto,
      match_id: 'm1',
      created_by: 'a1',
      context_hash: 'x',
      document,
      provenance: {},
      lineup: [],
      canonical_actions: [],
    },
    versions: [],
    lineup: [
      { player_id: H1, display_name: 'Иванов', side: 'home', shirt_number: '7' },
      { player_id: H2, display_name: 'Петров', side: 'home', shirt_number: '9' },
      { player_id: A1, display_name: 'Сидоров', side: 'away', shirt_number: '4' },
    ],
    rules: {},
    pitch: { length_m: 40, width_m: 20 },
    protocol_versions: [],
    analysis_runs: [],
    participation_versions: [],
  };
}

let puts: { url: string; body: Record<string, unknown> }[] = [];
const title = (area: HTMLElement) => area.querySelector('.pass-review-title')!;
beforeEach(() => {
  puts = [];
  // В jsdom нет воспроизведения: переход к моменту проверяется по currentTime.
  vi.spyOn(HTMLMediaElement.prototype, 'play').mockImplementation(async () => undefined);
  vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => undefined);
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: unknown, options: RequestInit = {}) => {
      const json = (v: unknown) => new Response(JSON.stringify(v), { headers: { 'Content-Type': 'application/json' } });
      if (options.method === 'PUT') {
        puts.push({ url: String(url), body: JSON.parse(String(options.body)) });
        return json({ id: 'v2', revision: 2 });
      }
      return json(overview());
    }),
  );
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  localStorage.clear();
});

const reviewed = (body: Record<string, unknown>) =>
  Object.fromEntries(
    ((body.document as { actions: Record<string, unknown>[] }).actions ?? []).map((a) => [
      a.id,
      [a.review, a.decision, a.success, a.player_id, a.recipient_id, a.opponent_id],
    ]),
  );
const teams = { home: 'ВШЭ Ю', away: 'Мархур' };
const group = (area: HTMLElement, name: string) => within(area).getByRole('group', { name });

it('walks through video passes: who to whom, inaccurate with the opponent who took the ball, not a pass', async () => {
  render(<PassReview matchId="m1" actorId="a1" teams={teams} />);
  const area = await screen.findByRole('region', { name: 'Проверка передач' });
  // Передача без поля проверки в автоматической версии — тоже непроверенная.
  expect(within(area).getByRole('status', { name: 'Проверено передач' })).toHaveTextContent('0 / 3');
  expect(title(area)).toHaveTextContent('0:10 · Иванов → Петров · точная · не проверена');
  fireEvent.click(within(area).getByRole('button', { name: /^Готово, дальше/ }));
  // Вторая неточная, и обработчик перепутал игрока: отдал Петров Иванову, мяч забрал Сидоров.
  expect(title(area)).toHaveTextContent('0:30 · Иванов · неточная · не проверена');
  expect(within(group(area, 'Исход')).getByRole('button', { name: 'Неточная 2' })).toHaveAttribute(
    'aria-pressed',
    'true',
  );
  const passer = group(area, 'Отдал · ВШЭ Ю');
  expect(within(passer).queryByRole('button', { name: /Сидоров/ })).toBeNull();
  fireEvent.click(within(passer).getByRole('button', { name: 'Петров, №9' }));
  const target = group(area, 'Кому хотел отдать · ВШЭ Ю');
  expect(within(target).queryByRole('button', { name: /Петров/ })).toBeNull();
  fireEvent.click(within(target).getByRole('button', { name: 'Иванов, №7' }));
  fireEvent.click(within(group(area, 'Мяч забрал · Мархур')).getByRole('button', { name: 'Сидоров, №4' }));
  expect(title(area)).toHaveTextContent('0:30 · Петров → Иванов · неточная, забрал Сидоров · проверена');
  const grid = area.querySelector('.pass-review-grid')!;
  fireEvent.keyDown(grid, { key: 'Enter' });
  // Третья: клавиша 2 — неточная, Ч (русская раскладка на месте X) — не передача, выбор игроков исчезает.
  expect(title(area)).toHaveTextContent('0:50 · Иванов → Петров · точная');
  fireEvent.keyDown(grid, { key: '2' });
  expect(within(area).getByRole('group', { name: 'Мяч забрал · Мархур' })).toBeInTheDocument();
  fireEvent.keyDown(grid, { key: 'ч' });
  expect(within(area).getByRole('status', { name: 'Проверено передач' })).toHaveTextContent('3 / 3');
  expect(within(area).getByRole('note')).toHaveTextContent('Все передачи проверены — сохраните проверку.');
  fireEvent.click(within(area).getByRole('button', { name: /^Все · 3/ }));
  fireEvent.click(within(area).getByRole('button', { name: /0:50/ }));
  expect(within(area).queryByRole('group', { name: /Отдал/ })).toBeNull();

  fireEvent.click(within(area).getByRole('button', { name: 'Сохранить и подтвердить проверку' }));
  await waitFor(() => expect(puts).toHaveLength(1));
  expect(puts[0].url).toContain('/matches/m1/performance-actions');
  expect(puts[0].body).toMatchObject({ expected_revision: 1, expected_match_revision: 7, status: 'confirmed' });
  expect(reviewed(puts[0].body)).toEqual({
    p1: ['checked', 'accepted', true, H1, H2, null],
    p2: ['checked', 'accepted', false, H2, H1, A1],
    p3: ['checked', 'rejected', false, H1, H2, null],
  });
});

it('makes an accurate pass inaccurate and back without keeping the opponent', async () => {
  render(<PassReview matchId="m1" actorId="a1" teams={teams} />);
  const area = await screen.findByRole('region', { name: 'Проверка передач' });
  expect(within(area).getByRole('button', { name: 'Сохранить и подтвердить проверку' })).toBeDisabled();
  fireEvent.click(within(area).getByRole('button', { name: 'Неточная 2' }));
  // У неточной адресат остаётся («кому хотел отдать»), соперника можно указать.
  expect(within(group(area, 'Кому хотел отдать · ВШЭ Ю')).getByRole('button', { name: 'Петров, №9' })).toHaveAttribute(
    'aria-pressed',
    'true',
  );
  fireEvent.click(within(group(area, 'Мяч забрал · Мархур')).getByRole('button', { name: 'Сидоров, №4' }));
  fireEvent.click(within(area).getByRole('button', { name: 'Точная 1' }));
  expect(within(area).queryByRole('group', { name: /Мяч забрал/ })).toBeNull();
  fireEvent.click(within(area).getByRole('button', { name: 'Неточная 2' }));
  fireEvent.click(within(area).getByRole('button', { name: 'Сохранить как черновик версии' }));
  await waitFor(() => expect(puts).toHaveLength(1));
  expect(puts[0].body.status).toBe('review');
  expect(reviewed(puts[0].body)).toEqual({
    p1: ['checked', 'accepted', false, H1, H2, null],
    p2: ['auto', 'accepted', false, H1, null, null],
    p3: ['auto', 'accepted', true, H1, H2, null],
  });
});

it('opens the local recording and jumps to the selected pass', async () => {
  vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: () => 'blob:match', revokeObjectURL: () => undefined }));
  render(<PassReview matchId="m1" actorId="a1" />);
  const area = await screen.findByRole('region', { name: 'Проверка передач' });
  const input = within(area).getByText('Открыть запись матча').querySelector('input')!;
  fireEvent.change(input, { target: { files: [new File(['mp4'], 'match.mp4', { type: 'video/mp4' })] } });
  const player = (await within(area).findByLabelText('Запись матча')) as HTMLVideoElement;
  expect(player).toHaveAttribute('src', 'blob:match');
  // За 2 с до передачи на 10 с.
  await waitFor(() => expect(player.currentTime).toBe(8));
  fireEvent.click(within(area).getByRole('button', { name: /^Готово, дальше/ }));
  await waitFor(() => expect(player.currentTime).toBe(28));
});

it('stays hidden when the current version has no video passes', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => {
      const value = overview(false);
      value.current.document.actions = value.current.document.actions.map((a) => ({ ...a, review: null as never }));
      return new Response(JSON.stringify(value), { headers: { 'Content-Type': 'application/json' } });
    }),
  );
  const { container } = render(<PassReview matchId="m1" actorId="a1" />);
  await waitFor(() => expect(container.querySelector('.loading, [aria-busy]')).toBeNull());
  expect(screen.queryByRole('region', { name: 'Проверка передач' })).toBeNull();
});

it('shows the frames of the selected pass and plays the recording from the server', async () => {
  const frames = (label: string) => ({ frames: [{ at_s: 10, image: 'data:image/jpeg;base64,AA', label }] });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: unknown) => {
      const json = (v: unknown) => new Response(JSON.stringify(v), { headers: { 'Content-Type': 'application/json' } });
      const path = String(url);
      if (path.endsWith('/action-frames/p1')) return json(frames('Удар по мячу'));
      if (path.endsWith('/action-frames/p2')) return json(frames('Куда ушёл мяч'));
      return json(overview(true, 'run1'));
    }),
  );
  render(<PassReview matchId="m1" actorId="a1" />);
  const area = await screen.findByRole('region', { name: 'Проверка передач' });
  const player = within(area).getByLabelText('Запись матча') as HTMLVideoElement;
  expect(player).toHaveAttribute('src', '/api/v1/matches/m1/analysis/runs/run1/source-video');
  expect(await within(area).findByText('Удар по мячу · 0:10,0')).toBeInTheDocument();
  fireEvent.click(within(area).getByRole('button', { name: /^Готово, дальше/ }));
  expect(await within(area).findByText('Куда ушёл мяч · 0:10,0')).toBeInTheDocument();
  fireEvent.error(player);
  expect(within(area).getByText(/Запись на сервере недоступна/)).toBeInTheDocument();
  expect(within(area).getByText('Открыть запись матча')).toBeInTheDocument();
});
