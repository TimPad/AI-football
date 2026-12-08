import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import type { Match } from '../../api/domain';
import { VideoTagging } from './VideoTagging';

const H1 = '11111111-1111-4111-8111-111111111111',
  A1 = '33333333-3333-4333-8333-333333333333';
const pass = {
  id: 'p1',
  kind: 'pass',
  player_id: H1,
  recipient_id: null,
  opponent_id: null,
  side: 'home',
  role: null,
  start_ms: 10000,
  end_ms: 11000,
  success: false,
  on_target: null,
  outcome: 'failure',
  possession_id: null,
  start_xy: null,
  end_xy: null,
  attacking_direction: 'unknown',
  penalty_conceded: false,
  source_episode_id: null,
  source_video_ms: null,
  shot_id: null,
  decision: 'accepted',
  review: 'auto',
  notes: '',
};
const overview = {
  match_id: 'm1',
  match_revision: 7,
  revision: 3,
  current: {
    id: 'v3',
    revision: 3,
    status: 'confirmed',
    auto: true,
    match_id: 'm1',
    document: {
      clock_basis: 'video',
      analysis_scope: 'full_match',
      duration_ms: 2_600_000,
      source_participation_version_id: null,
      source_analysis_run_id: 'run1',
      source_protocol_version_id: null,
      actions: [pass],
      links: [],
      completeness: { passes: [{ status: 'partial', intervals: null, player_ids: null }] },
      notes: '',
    },
    canonical_actions: [],
  },
  versions: [],
  lineup: [
    { player_id: H1, display_name: 'Иванов', side: 'home', shirt_number: '7' },
    { player_id: A1, display_name: 'Сидоров', side: 'away', shirt_number: '4' },
  ],
  rules: { periods_s: [1200, 1200] },
  pitch: { length_m: 40, width_m: 20 },
  protocol_versions: [],
  analysis_runs: [],
  participation_versions: [],
};
const moments = {
  run_id: 'run1',
  video_s: 2600,
  halves: [
    [45, 1250],
    [1375, 2590],
  ],
  side_map: { A: 'home', B: 'away' },
  board_final: { left: 1, right: 0 },
  board_goals: [{ t_s: 159, plate: 'left' }],
  replays: [[416, 427]],
  shots: [{ t_s: 397, side: 'home', on_target: true }],
  // Иванов в кадре на ударе (393 с), Сидоров — нет.
  on_screen: [
    { player_id: H1, intervals: [[380, 395]] },
    { player_id: A1, intervals: [[500, 520]] },
  ],
};
const match = {
  id: 'm1',
  revision: 7,
  home: { team: { name: 'РЕХАБ' } },
  away: { team: { name: 'ВШЭ Ю' } },
  projection: { effective_score: { home: 1, away: 0 } },
  protocol: { draft: false, events: [] },
} as unknown as Match;

let puts: { url: string; body: Record<string, unknown> }[] = [];
let posts: { url: string; body: Record<string, unknown> }[] = [];
let served: Record<string, unknown> = moments;
beforeEach(() => {
  puts = [];
  posts = [];
  served = moments;
  vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: () => 'blob:match', revokeObjectURL: () => undefined }));
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: unknown, options: RequestInit = {}) => {
      const json = (v: unknown) => new Response(JSON.stringify(v), { headers: { 'Content-Type': 'application/json' } });
      const path = String(url);
      if (options.method === 'PUT') {
        puts.push({ url: path, body: JSON.parse(String(options.body)) });
        return json({ id: 'v4', revision: 4 });
      }
      if (options.method === 'POST') {
        posts.push({ url: path, body: JSON.parse(String(options.body)) });
        return json({ ...match, revision: 8 + posts.length });
      }
      if (path.includes('/moments')) return json(served);
      if (path.includes('/moment-frames?t=')) {
        const t = Number(path.split('t=')[1]);
        return json({ frames: [{ at_s: t, image: 'data:image/jpeg;base64,AA', label: 'момент' }] });
      }
      if (path.endsWith('/matches/m1')) return json(match);
      return json(overview);
    }),
  );
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  localStorage.clear();
});

async function open() {
  render(<VideoTagging match={match} actorId="a1" />);
  const area = await screen.findByRole('region', { name: 'Разметка ударов и защиты' });
  // Запись берётся с сервера; если её там нет — с компьютера.
  const server = within(area).getByLabelText('Запись матча') as HTMLVideoElement;
  expect(server).toHaveAttribute('src', '/api/v1/matches/m1/analysis/runs/run1/source-video');
  fireEvent.error(server);
  const input = within(area).getByText('Открыть запись матча').querySelector('input')!;
  fireEvent.change(input, { target: { files: [new File(['mp4'], 'match.mp4', { type: 'video/mp4' })] } });
  const player = (await within(area).findByLabelText('Запись матча')) as HTMLVideoElement;
  return { area, player, grid: area.querySelector('.tagging-grid')! };
}

it('tags shots and defence by keys at the current moment and saves a version with the passes kept', async () => {
  const { area, player, grid } = await open();
  // Закладки: гол по табло (команда — по счёту протокола), повтор и удар по видео.
  const marks = within(area).getByRole('list', { name: 'Закладки' });
  expect(
    within(marks)
      .getAllByRole('listitem')
      .map((li) => li.textContent!.replace(/\s+/g, ' ')),
  ).toEqual(["2' Гол по табло · РЕХАБ", "6' Удар? по видео, в створ · РЕХАБ", "7' Повтор трансляции — опасный момент"]);
  fireEvent.click(within(marks).getByRole('button', { name: /Удар\? по видео/ }));
  expect(player.currentTime).toBe(393);
  fireEvent.keyDown(grid, { code: 'Digit1' }); // удар в створ хозяев
  player.currentTime = 600;
  fireEvent.keyDown(grid, { code: 'Digit5', shiftKey: true }); // отбор гостей
  const items = within(area).getByRole('list', { name: 'Отметки' });
  const text = (li: HTMLElement) => li.querySelector('.link-button')!.textContent!.replace(/\s+/g, ' ');
  expect(within(items).getAllByRole('listitem').map(text)).toEqual(["6' Удар в створ", "10' Отбор"]);
  expect(within(marks).getAllByRole('listitem')[1]).toHaveTextContent('отмечено');
  // Отбор гостей без игрока — в оценки не войдёт: сводка предлагает перейти к нему.
  expect(within(area).getByText(/Без игрока 2 из 2/)).toBeInTheDocument();
  fireEvent.click(within(items).getByRole('button', { name: /^6' Удар в створ/ }));
  const panel = within(area).getByRole('region', { name: 'Кто сделал отметку' });
  const shooter = within(panel).getByRole('group', { name: 'Бил · РЕХАБ' });
  // Игрок в кадре в момент удара подсвечен; гостей среди бивших хозяев нет.
  expect(within(shooter).queryByRole('button', { name: /Сидоров/ })).toBeNull();
  fireEvent.click(within(shooter).getByRole('button', { name: 'Иванов, №7, в кадре' }));
  const keeper = within(panel).getByRole('group', { name: 'Отбил вратарь · ВШЭ Ю' });
  expect(within(keeper).getByRole('button', { name: 'Вратарь на площадке' })).toHaveAttribute('aria-pressed', 'true');
  fireEvent.click(within(keeper).getByRole('button', { name: 'Сидоров, №4' }));
  expect(within(items).getAllByRole('listitem')[0]).toHaveTextContent('Иванов · вратарь Сидоров');
  expect(within(area).getByText(/Без игрока 1 из 2/)).toBeInTheDocument();
  fireEvent.click(within(area).getByRole('button', { name: 'Следующая без игрока' }));
  expect(within(panel).getByRole('group', { name: 'Отобрал · ВШЭ Ю' })).toBeInTheDocument();
  fireEvent.click(within(area).getByLabelText(/Весь матч просмотрен/));
  fireEvent.click(within(area).getByRole('button', { name: 'Сохранить разметку' }));
  await waitFor(() => expect(puts).toHaveLength(1));
  expect(puts[0].body).toMatchObject({ expected_revision: 3, expected_match_revision: 7, status: 'confirmed' });
  const doc = puts[0].body.document as {
    actions: {
      id: string;
      kind: string;
      side: string;
      start_ms: number;
      player_id: string | null;
      opponent_id: string | null;
      shot_id: string | null;
    }[];
    completeness: Record<string, { status: string }[]>;
  };
  expect(doc.actions.map((a) => [a.kind, a.side, a.start_ms])).toEqual([
    ['pass', 'home', 10000],
    ['shot', 'home', 393000],
    ['save', 'away', 393000],
    ['duel', 'away', 600000],
    ['duel', 'home', 600000],
    ['recovery', 'away', 600000],
  ]);
  expect(doc.actions[1].player_id).toBe(H1);
  // Сейв — выбранному вратарю, со связью с ударом.
  expect([doc.actions[1].opponent_id, doc.actions[2].player_id, doc.actions[2].shot_id]).toEqual([
    A1,
    A1,
    doc.actions[1].id,
  ]);
  expect(doc.completeness.shots[0].status).toBe('complete');
});

it('fills the shooter and the shot point from the video shot hint near the tag', async () => {
  // У трека Иванова мяч в момент удара-подсказки: закладка его называет, отметка удара рядом его подставляет.
  served = { ...moments, shots: [{ t_s: 397, side: 'home', on_target: true, player_id: H1, xy: [31.5, 8.2] }] };
  const { area, player, grid } = await open();
  const marks = within(area).getByRole('list', { name: 'Закладки' });
  fireEvent.click(within(marks).getByRole('button', { name: /Удар\? по видео, в створ · РЕХАБ · Иванов/ }));
  fireEvent.keyDown(grid, { code: 'Digit2' }); // мимо в 393 с, подсказка в 397 с — тот же удар
  // Точка уже есть — ставить её на поле не просят.
  expect(within(area).getByText(/Точка удара — по кнопке/)).toBeInTheDocument();
  player.currentTime = 395;
  fireEvent.keyDown(grid, { code: 'Digit1', shiftKey: true }); // удар гостей рядом с подсказкой хозяев
  player.currentTime = 600;
  fireEvent.keyDown(grid, { code: 'Digit1' }); // через 200 с от подсказки
  const items = within(within(area).getByRole('list', { name: 'Отметки' })).getAllByRole('listitem');
  expect(items[0]).toHaveTextContent('Иванов');
  expect(within(items[0]).getByRole('button', { name: 'Точка ✓' })).toBeInTheDocument();
  for (const item of items.slice(1)) {
    expect(item).not.toHaveTextContent('Иванов');
    expect(within(item).getByRole('button', { name: 'Точка' })).toBeInTheDocument();
  }
  // Подставленного бьющего предлагают проверить.
  fireEvent.click(within(items[0]).getByRole('button', { name: /^6' Удар мимо/ }));
  const panel = within(area).getByRole('region', { name: 'Кто сделал отметку' });
  expect(within(panel).getByText(/Бьющий подставлен по видео/)).toBeInTheDocument();
  const shooter = within(panel).getByRole('group', { name: 'Бил · РЕХАБ' });
  expect(within(shooter).getByRole('button', { name: /Иванов/ })).toHaveAttribute('aria-pressed', 'true');
});

it('puts tagged goals into the protocol draft by half and time from its start', async () => {
  const { area, player, grid } = await open();
  player.currentTime = 150;
  fireEvent.keyDown(grid, { code: 'Digit4' });
  fireEvent.click(within(area).getByRole('button', { name: 'Внести голы в протокол (1)' }));
  await waitFor(() => expect(within(area).getByRole('status')).toHaveTextContent('Голы внесены'));
  expect(posts.map((p) => p.body.kind)).toEqual(['reopen', 'add_event']);
  expect(posts[1].body.expected_revision).toBe(9);
  expect(posts[1].body.payload).toMatchObject({
    event: { kind: 'goal', side: 'home', period: 1, elapsed_ms: 105000, player_id: null },
  });
});

it('shows the frames of a shot bookmark without a recording on the computer', async () => {
  render(<VideoTagging match={match} actorId="a1" />);
  const area = await screen.findByRole('region', { name: 'Разметка ударов и защиты' });
  fireEvent.click(within(area).getByRole('button', { name: /Удар\? по видео, в створ/ }));
  const frames = await within(area).findByRole('figure', { name: /Закладка · Удар\? по видео/ });
  expect(await within(frames).findByText('момент · 6:37,0')).toBeInTheDocument();
});
