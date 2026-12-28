import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import * as site from '../../api/static';
import { PublicMatchPage } from './PublicMatchPage';

const A = '11111111-1111-4111-8111-111111111111',
  B = '22222222-2222-4222-8222-222222222222';
const P1 = '33333333-3333-4333-8333-333333333333',
  P2 = '44444444-4444-4444-8444-444444444444';
const HOME = '55555555-5555-4555-8555-555555555555',
  AWAY = '66666666-6666-4666-8666-666666666666';
const SNAP = '77777777-7777-4777-8777-777777777777';
const match = (id: string, name = 'Север', extra = {}) => ({
  id,
  tournament: { id: 't1', name: 'Кубок', timezone: 'Europe/Moscow', season: '2026' },
  home_name: name,
  away_name: 'Юг',
  home_team_id: HOME,
  away_team_id: AWAY,
  home_logo_id: 'logo-h',
  away_logo_id: null,
  scheduled_at: '2026-10-20T15:00:00Z',
  venue_label: 'Зал 1',
  hall: null,
  status: 'ended',
  schedule_slot_s: 5400,
  broadcast_url: null,
  broadcast_embed_url: null,
  public_protocol_id: 'pp1',
  score: { home: 3, away: 2 },
  ...extra,
});
const protocol = {
  number: 2,
  confirmed_at: '2026-10-20T18:00:00Z',
  published_at: '2026-10-20T18:10:00Z',
  home_name: 'Север',
  away_name: 'Юг',
  scheduled_at: '2026-10-20T15:00:00Z',
  venue_label: 'Зал 1',
  regulation: { total_s: 2400, rules: { shootout: { enabled: false }, periods_s: [1200, 1200] } },
  lineup: [{ player_id: P1, display_name: 'Игрок 01', shirt_number: '7', side: 'home' }],
  protocol: {
    events: [{ id: 'e1', kind: 'goal', side: 'home', period: 1, elapsed_ms: 60000, player_id: P1 }],
    result_type: 'played',
    technical_reason: null,
    public_notes: '',
    shootout_totals: { home: null, away: null },
    completeness: {
      goals: 'complete',
      assists: 'complete',
      fouls: 'complete',
      cards: 'complete',
      lineup: 'complete',
      time: 'complete',
    },
  },
  projection: {
    event_score: { home: 1, away: 0 },
    shootout_score: { home: 0, away: 0 },
    incomplete_sections: [],
    effective_score: { home: 3, away: 2 },
    effective_totals: {
      home: { fouls: 2, yellow_cards: 0, dismissals: 0 },
      away: { fouls: 4, yellow_cards: 1, dismissals: 0 },
    },
    period_event_scores: { '1': { home: 1, away: 0 } },
    accumulated_fouls: { home: {}, away: {} },
  },
};
const fact = (
  value: number | null,
  n: number | null,
  d: number | null,
  unit: string,
  reason: string | null = null,
) => ({ value, numerator: n, denominator: d, unit, completeness: 'complete', reason });
const rating = {
  player_id: P1,
  display_name: 'Игрок 01',
  role: 'ala',
  team_id: HOME,
  team_name: 'Север',
  match_id: A,
  scheduled_at: '2026-10-20T15:00:00Z',
  display_rating: 7.2,
  score: 68,
  coverage: 1,
  eligible_play_minutes: 12,
  played_minutes: 12,
  appeared: true,
  components: {},
  contributions: {},
  feature_scores: {},
  reasons: [],
  model_version: 'v1',
  reference_version: 'r',
  profile_id: 'per10',
  time_basis: 'reviewed_effective',
  facts: {
    pass_completion_pct: fact(78.3, 18, 23, 'percent'),
    pass_completion_unresolved_count: fact(2, 2, null, 'count'),
    shots_on_target_pct: fact(null, 0, 0, 'percent', 'no_opportunities'),
    shots_on_target_unresolved_count: fact(0, 0, null, 'count'),
  },
};
const heat = [
  [0, 0],
  [4, 8],
];
const analysis = {
  match_id: A,
  run_id: 'run-B',
  pitch: { length_m: 41, width_m: 15.5, cell_m: 20, orientation: 'camera' },
  teams: {},
  side_map: { A: 'home', B: 'away' },
  primary_period_key: 'all',
  video_s: 300,
  processed_s: 186,
  partial: true,
  periods: [
    {
      key: 'all',
      name: 'Весь матч',
      duration_s: 186,
      teams: {
        A: { distance_m: 3420, heatmap_s: heat },
        B: {
          distance_m: 3180,
          heatmap_s: [
            [0, 12],
            [0, 0],
          ],
        },
      },
    },
  ],
  players: [
    {
      player_id: P1,
      display_name: 'Игрок 01',
      shirt_number: '7',
      side: 'home',
      metrics: { distance_m: 0, observed_s: 60, m_per_min: null, hsr_m: 0, sprints: 0, vmax_ms: null, heatmap_s: heat },
    },
  ],
};

type Reply = { status: number; body?: unknown; delay?: Promise<void> };
function stub(routes: (path: string) => Reply | undefined) {
  const paths: string[] = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      paths.push(path);
      const reply = routes(path) ?? { status: 404, body: { error: { code: 'not_found', message: 'Нет' } } };
      if (reply.delay) await reply.delay;
      init?.signal?.throwIfAborted();
      return new Response(JSON.stringify(reply.body ?? {}), { status: reply.status });
    }),
  );
  return paths;
}
const standard = (path: string): Reply | undefined => {
  if (path.endsWith(`/public/matches/${A}`)) return { status: 200, body: match(A) };
  if (path.includes('/public/protocols/pp1')) return { status: 200, body: protocol };
  if (path.includes(`/public/matches/${A}/analysis`)) return { status: 200, body: analysis };
  if (path.includes(`/public/matches/${A}/ratings`))
    return { status: 200, body: { snapshot_id: SNAP, items: [rating] } };
};
let location = '';
function Probe() {
  location = useLocation().search;
  return null;
}
function Jump() {
  const go = useNavigate();
  return <button onClick={() => go(`/watch/matches/${B}`)}>к матчу B</button>;
}
const show = (entry: string) =>
  render(
    <MemoryRouter initialEntries={[entry]}>
      <Routes>
        <Route
          path="/watch/matches/:id"
          element={
            <>
              <PublicMatchPage />
              <Probe />
              <Jump />
            </>
          }
        />
      </Routes>
    </MemoryRouter>,
  );
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

function videoSnapshot() {
  vi.spyOn(site, 'STATIC_SITE', 'get').mockReturnValue(true);
  vi.spyOn(site, 'snapshotInfo').mockResolvedValue({
    root: '/static-api/test',
    generated_at: '',
    video_matches: [A],
  });
}

describe('public match page', () => {
  it('loads one portrait on opening, supports keyboard zoom and never shows it in the reviewed version', async () => {
    videoSnapshot();
    const user = userEvent.setup();
    const first = 'a1'.repeat(32);
    const second = 'b2'.repeat(32);
    const lineup = [...protocol.lineup, { player_id: P2, side: 'away', display_name: 'Игрок 02', shirt_number: '9' }];
    // Обычный расчёт без video_preview. В ручном ответе нарочно та же таблица.
    const points = {
      ready: true,
      complete: true,
      items: [],
      missing: { goals_total: 1, goals_without_author: 0, goalkeeper_unknown: [], partial_categories: [] },
      policy: { base: 6, min: 3, max: 10, goal_authors_min: 0.8, pass_cap: 0.4, points: { pass: 0.01 } },
      video_portraits: { [P1]: first, [P2]: second },
    };
    const paths = stub((p) => {
      if (p.endsWith('/protocols/pp1')) return { status: 200, body: { ...protocol, lineup } };
      if (p.includes('/match-rating')) return { status: 200, body: points };
      return standard(p);
    });
    const page = show(`/watch/matches/${A}?tab=players`);
    const open = await screen.findByRole('button', { name: 'Игрок 01' });
    expect(page.container.querySelector('img[src*="/portraits/"]')).toBeNull();
    expect(paths.some((path) => path.includes('/portraits/'))).toBe(false);
    await user.click(open);
    const dialog = within(screen.getByRole('dialog', { name: 'Игрок 01' }));
    const portrait = dialog.getByAltText('Игрок 01 · кадр из матча');
    expect(portrait).toHaveAttribute('src', `/static-api/test/portraits/${first}.jpg`);
    expect(portrait).not.toBeVisible();
    fireEvent.load(portrait);
    expect(dialog.getByText('Кадр из матча')).toBeVisible();
    const zoom = dialog.getByRole('button', { name: 'Увеличить кадр из матча' });
    await user.tab();
    expect(zoom).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(zoom).toHaveAttribute('aria-expanded', 'true');
    expect(zoom).toHaveAccessibleName('Уменьшить кадр из матча');
    await user.keyboard('{Escape}');
    expect(zoom).toHaveAttribute('aria-expanded', 'false');
    expect(zoom).toHaveFocus();
    await user.click(zoom);
    await user.click(dialog.getByRole('button', { name: '1-й тайм' }));
    expect(dialog.getByAltText('Игрок 01 · кадр из матча')).toBe(portrait);
    expect(zoom).toHaveAttribute('aria-expanded', 'true');
    await user.click(screen.getByRole('button', { name: 'Игрок 02' }));
    expect(portrait).not.toBeInTheDocument();
    const other = within(screen.getByRole('dialog', { name: 'Игрок 02' }));
    const otherPortrait = other.getByAltText('Игрок 02 · кадр из матча');
    expect(otherPortrait).toHaveAttribute('src', `/static-api/test/portraits/${second}.jpg`);
    fireEvent.error(otherPortrait);
    expect(other.queryByText('Кадр из матча')).toBeNull();
    expect(other.queryByAltText(/кадр из матча/)).toBeNull();
    expect(other.getByRole('link')).toBeVisible();
    await user.click(screen.getByRole('button', { name: 'С разметкой' }));
    expect(await screen.findByRole('dialog', { name: 'Игрок 02' })).toBeVisible();
    expect(page.container.querySelector('img[src*="/portraits/"]')).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Игрок 01' }));
    expect(screen.getByRole('dialog', { name: 'Игрок 01' })).toBeVisible();
    expect(page.container.querySelector('img[src*="/portraits/"]')).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Авто по видео' }));
    expect(await screen.findByAltText('Игрок 01 · кадр из матча')).toHaveAttribute(
      'src',
      `/static-api/test/portraits/${first}.jpg`,
    );
  });
  it('keeps the portrait inside the mobile dialog when opened by a direct rating link', async () => {
    videoSnapshot();
    vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener() {}, removeEventListener() {} }));
    const user = userEvent.setup();
    const points = { ready: true, complete: true, items: [], video_portraits: { [P1]: 'd'.repeat(64) } };
    stub((p) => (p.endsWith('/match-rating?source=video') ? { status: 200, body: points } : standard(p)));
    show(`/watch/matches/${A}?player_id=${P1}&origin=rating`);
    const panel = await screen.findByRole('dialog', { name: 'Игрок 01' });
    expect(panel).toHaveAttribute('aria-modal', 'true');
    const card = within(panel);
    fireEvent.load(card.getByAltText('Игрок 01 · кадр из матча'));
    await user.click(card.getByRole('button', { name: 'Увеличить кадр из матча' }));
    expect(screen.getAllByRole('dialog')).toHaveLength(1);
    await user.click(card.getByRole('button', { name: 'Уменьшить кадр из матча' }));
    expect(card.getByRole('button', { name: 'Увеличить кадр из матча' })).toHaveFocus();
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('dialog')).toBeNull();
  });
  it('opens temporary IDs in the default video view, keeps halves separate and restores the official roster', async () => {
    videoSnapshot();
    const user = userEvent.setup();
    const alias = { player_id: 'aabbcc00-0000-5000-8888-000000000000', side: 'away', display_name: 'Игрок ID-AABBCC' };
    const placeholder = { player_id: P2, side: 'away', display_name: 'Юг · игрок 1', shirt_number: null };
    const metrics = { ...analysis.players[0].metrics, observed_s: 310, distance_m: 940, hsr_m: null, sprints: null };
    const first = {
      ...metrics,
      observed_s: 120,
      distance_m: 315,
      heatmap_s: [
        [1, 0],
        [0, 0],
      ],
      heatmap_partial: true,
    };
    const points = {
      model_version: 'match-points-v2',
      ready: true,
      ready_sides: ['home', 'away'],
      complete: false,
      video_preview: true,
      video_aliases: [{ ...alias, metrics, period_metrics: { '1': first } }],
      video_portraits: { [alias.player_id]: 'f'.repeat(64) },
      best_player_id: alias.player_id,
      items: [{ ...alias, rating: 7.6, parts: [{ key: 'goal', count: 1, points: 1 }] }],
      missing: { goals_total: 1, goals_without_author: 0, goalkeeper_unknown: [], partial_categories: [] },
      policy: { base: 6, min: 3, max: 10, goal_authors_min: 0.8, pass_cap: 0.4, points: { pass: 0.01 } },
    };
    const paths = stub((p) => {
      if (p.endsWith('/protocols/pp1'))
        return { status: 200, body: { ...protocol, lineup: [...protocol.lineup, placeholder] } };
      if (p.endsWith('/match-rating?source=video')) return { status: 200, body: points };
      if (!p.includes('/action-stats') || !p.endsWith('&source=video')) return standard(p);
      const period = new URL(p, 'https://test.invalid').searchParams.get('period');
      const pass = period === 'all' ? 23 : 12;
      return {
        status: 200,
        body: {
          period,
          source: { kind: 'cv_auto', clock_basis: 'video' },
          coverage: {},
          rows: [],
          pitch: analysis.pitch,
          positions_orientation: 'attack',
          positions:
            period === '2'
              ? []
              : [
                  {
                    player_id: alias.player_id,
                    side: alias.side,
                    x: period === 'all' ? 18 : 7,
                    y: 3,
                    observed_s: period === 'all' ? 310 : 120,
                  },
                ],
          shots: [],
          passes: [],
          pass_players: [],
          video_players:
            period === '2'
              ? []
              : [
                  {
                    player_id: alias.player_id,
                    side: alias.side,
                    goals: 1,
                    assists: 1,
                    pass,
                    completed: 7,
                    carry: 8,
                    recovery: 3,
                    shot: 5,
                    on_target: 2,
                    save: 1,
                  },
                ],
        },
      };
    });
    show(`/watch/matches/${A}?tab=stats`);
    expect(await screen.findByText(/получили ID только для этого матча/)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Авто по видео' })).toHaveAttribute('aria-pressed', 'true');
    const table = () => within(screen.getByRole('table', { name: 'Показатели игроков' }));
    const aliasRow = () => within(table().getByRole('row', { name: /ID-AABBCC/ }));
    expect(aliasRow().getByText('7,6')).toBeVisible();
    expect(aliasRow().getByText('940')).toBeVisible();
    const groups = within(screen.getByRole('group', { name: 'Группа показателей' }));
    await user.click(groups.getByRole('button', { name: 'Перемещения' }));
    expect(aliasRow().getByText('5:10')).toBeVisible();
    expect(aliasRow().getByText('940')).toBeVisible();
    expect(screen.getByText(/Реальная дистанция может быть больше/)).toBeVisible();
    await user.click(table().getByRole('button', { name: alias.display_name }));
    const card = within(screen.getByRole('dialog', { name: alias.display_name }));
    expect(card.queryByRole('link')).toBeNull();
    const portrait = card.getByAltText('Игрок ID-AABBCC · кадр из матча');
    fireEvent.load(portrait);
    expect(portrait).toBeVisible();
    expect(card.getByText('Временный ID этого матча · имя не подтверждено')).toBeVisible();
    expect(card.getByText('7,6')).toBeVisible();
    expect(card.getByText('23')).toBeVisible();
    expect(card.getByText('940 м')).toBeVisible();
    expect(card.getByText(/Реальная дистанция может быть больше/)).toBeVisible();
    expect(card.queryByText('Спринты')).toBeNull();
    expect(card.getByRole('img', { name: /ID-AABBCC: время наблюдения/ })).toBeVisible();
    await user.click(card.getByRole('button', { name: 'Средняя позиция' }));
    expect(card.getByRole('img', { name: /ID-AABBCC · 18 × 3 м/ })).toBeVisible();
    expect(card.getByText('Ведения').parentElement).toHaveTextContent('Ведения8');
    expect(card.getByText('Возвраты').parentElement).toHaveTextContent('Возвраты3');
    await user.click(card.getByText('За что начислены баллы'));
    expect(card.getByText('Гол ×1 +1,0')).toBeVisible();
    await user.click(card.getByRole('button', { name: '1-й тайм' }));
    expect(await card.findByText('12')).toBeVisible();
    expect(card.queryByText('23')).toBeNull();
    expect(aliasRow().getByText('315')).toBeVisible();
    expect(card.getByText('315 м')).toBeVisible();
    // За тайм точка должна совпадать с центром карты, даже если сеть передач развёрнута.
    expect(card.getByRole('img', { name: /ID-AABBCC · 10,3 × 3,9 м/ })).toBeVisible();
    await user.click(card.getByRole('button', { name: 'Тепловая карта' }));
    expect(card.getByRole('img', { name: /ID-AABBCC: время наблюдения.*10,3 × 3,9 м/ })).toBeVisible();
    expect(card.getByText(/В карте есть пропуски/)).toBeVisible();
    expect(card.queryByText('7,6')).toBeNull();
    await user.click(card.getByRole('button', { name: '2-й тайм' }));
    expect(await card.findByText(/За этот период действий с таким ID не найдено/)).toBeVisible();
    expect(card.getByText('Нет наблюдений игрока за этот тайм.')).toBeVisible();
    expect(portrait).toBeVisible();
    expect(
      card.queryByRole('img', { name: /ID-AABBCC: время наблюдения|Средняя позиция · Игрок ID-AABBCC/ }),
    ).toBeNull();
    expect(card.queryByRole('region', { name: 'Физика по видео' })).toBeNull();
    await user.click(card.getByRole('button', { name: 'Весь матч' }));
    expect(await card.findByText('23')).toBeVisible();
    expect(card.getByText('940 м')).toBeVisible();
    await user.click(card.getByRole('button', { name: 'Закрыть карточку игрока' }));
    const field = within(screen.getByRole('img', { name: 'Средние позиции · Юг' }));
    await user.click(field.getByRole('button', { name: 'Игрок ID-AABBCC · в кадре 5:10' }));
    const fromMap = within(screen.getByRole('dialog', { name: alias.display_name }));
    expect(fromMap.getByText('940 м')).toBeVisible();
    expect(fromMap.getByAltText('Игрок ID-AABBCC · кадр из матча')).toHaveAttribute(
      'src',
      `/static-api/test/portraits/${'f'.repeat(64)}.jpg`,
    );
    await user.click(fromMap.getByRole('button', { name: 'Закрыть карточку игрока' }));
    await user.click(screen.getByRole('link', { name: 'Составы' }));
    expect(await screen.findByRole('button', { name: alias.display_name })).toBeVisible();
    expect(screen.queryByText(placeholder.display_name)).toBeNull();
    expect(screen.getByRole('button', { name: /Рейтинг матча Игрок ID-AABBCC: 7,6/ })).toBeVisible();
    await user.click(screen.getByRole('button', { name: alias.display_name }));
    await user.click(screen.getByRole('button', { name: 'С разметкой' }));
    expect(await screen.findByText(placeholder.display_name)).toBeVisible();
    expect(screen.queryByText(alias.display_name)).toBeNull();
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(new URLSearchParams(location).has('player_id')).toBe(false);
    expect(paths.some((p) => p.includes(alias.player_id))).toBe(false);
  });
  it('shows individual actions without a tournament rating and keeps the selected player when switching halves', async () => {
    const user = userEvent.setup();
    const paths = stub((p) => {
      if (p.includes('/ratings')) return;
      if (p.endsWith('/analysis')) {
        const row = analysis.players[0];
        return {
          status: 200,
          body: {
            ...analysis,
            players: [
              {
                ...row,
                period_metrics: { '1': { ...row.metrics, distance_m: 151, observed_s: 27, heatmap_partial: true } },
              },
            ],
          },
        };
      }
      if (!p.includes('/action-stats')) return standard(p);
      const period = p.split('period=')[1];
      return {
        status: 200,
        body: {
          period,
          periods: [],
          source: { kind: 'cv_auto', clock_basis: 'video' },
          coverage: {},
          rows: [
            {
              key: 'passes_total',
              category: 'passes',
              group: 'passes',
              label: 'Передачи',
              unit: 'count',
              source: 'cv_auto',
              coverage: 'partial',
              home: { value: 16 },
              away: { value: 8 },
            },
          ],
          shots: [],
          positions: [],
          passes: [],
          pitch: null,
          pass_players: [{ player_id: P1, side: 'home', total: 14, accurate: 8, known: 12, verified: 0 }],
          player_actions: [
            { player_id: P1, shots_total: 4, shots_on_target: 2, interceptions: period === 'all' ? 8 : 3, saves: 1 },
          ],
        },
      };
    });
    show(`/watch/matches/${A}?tab=stats`);
    const groups = within(await screen.findByRole('group', { name: 'Группа показателей' }));
    expect(screen.getByText(/передачи 14 из 24/)).toBeVisible();
    const table = () => within(screen.getByRole('table', { name: 'Показатели игроков' }));
    for (const [name, value] of [
      ['Удары', '4'],
      ['Передачи', '8 / 12'],
      ['Вратари', '1'],
      ['Защита', '8'],
    ]) {
      await user.click(groups.getByRole('button', { name }));
      expect(table().getByRole('cell', { name: value })).toBeVisible();
    }
    await user.click(table().getByRole('button', { name: 'Игрок 01' }));
    const card = within(screen.getByRole('dialog', { name: 'Игрок 01' }));
    await user.click(card.getByRole('button', { name: '1-й тайм' }));
    await waitFor(() => expect(table().getByRole('cell', { name: '3' })).toBeVisible());
    expect(card.getByText('151 м')).toBeVisible();
    expect(card.getByText(/В карте есть пропуски/)).toBeVisible();
    expect(card.queryByText('1:00')).toBeNull();
    expect(paths.filter((p) => p.endsWith('/analysis'))).toHaveLength(1);
    expect(paths.some((p) => p.endsWith('/action-stats?period=1'))).toBe(true);
    await user.click(card.getByRole('button', { name: '2-й тайм' }));
    await waitFor(() => expect(card.getByText('Нет наблюдений игрока за этот тайм.')).toBeVisible());
    expect(card.queryByText('151 м')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Перемещения' })).toBeNull();
  });
  it('requests only public routes, header first, then the selected section', async () => {
    const paths = stub(standard);
    show(`/watch/matches/${A}?tab=events`);
    expect(await screen.findByRole('heading', { name: 'События' })).toBeInTheDocument();
    await waitFor(() => expect(paths).toContain('/api/v1/public/protocols/pp1'));
    expect(paths[0]).toBe(`/api/v1/public/matches/${A}`);
    expect(paths.every((p) => p.startsWith('/api/v1/public/'))).toBe(true);
    // События берут ещё публичный видеоанализ — ради голов по табло трансляции.
    expect(paths.some((p) => /ratings|\/players\/|\/versions/.test(p))).toBe(false);
    expect(document.querySelector('img')?.getAttribute('src')).toBe('/api/v1/public/catalog/team-logos/logo-h');
  });
  it('hides empty sections and does not request private history when no protocol is published', async () => {
    const paths = stub((p) =>
      p.endsWith(`/public/matches/${A}`)
        ? { status: 200, body: match(A, 'Север', { public_protocol_id: null, score: { home: null, away: null } }) }
        : undefined,
    );
    show(`/watch/matches/${A}?tab=events`);
    expect(await screen.findByLabelText('Результат не опубликован')).toHaveTextContent('— : —');
    // Без протокола и трансляции вкладок «События» и «Видео» нет: ссылка на них открывает обзор.
    const nav = screen.getByRole('navigation', { name: 'Разделы матча' });
    expect(within(nav).queryByRole('link', { name: 'События' })).toBeNull();
    expect(within(nav).queryByRole('link', { name: 'Видео' })).toBeNull();
    expect(within(nav).getByRole('link', { name: 'Обзор' })).toHaveAttribute('aria-current', 'page');
    await waitFor(() => expect(paths.some((p) => p.includes('/analysis'))).toBe(true));
    expect(screen.queryByRole('heading', { name: 'Ключевые события' })).toBeNull();
    expect(paths.every((p) => p.startsWith('/api/v1/public/'))).toBe(true);
    expect(paths.some((p) => p.includes('/protocols/'))).toBe(false);
  });
  it('keeps the edition with a rating selection and does not attach current CV as its map', async () => {
    stub(standard);
    const user = userEvent.setup();
    show(`/watch/matches/${A}?tab=stats&group=passes`);
    const table = await screen.findByRole('table', { name: 'Показатели игроков' });
    expect(within(table).getByText('18 / 23 · 78%')).toBeInTheDocument();
    expect(within(table).getByText('Неопределённых исходов: 2')).toBeInTheDocument();
    await user.click(within(table).getByRole('button', { name: 'Игрок 01' }));
    const params = new URLSearchParams(location);
    expect(params.get('origin')).toBe('rating');
    expect(params.get('snapshot_id')).toBe(SNAP);
    const card = screen.getByRole('dialog', { name: 'Игрок 01' });
    expect(within(card).getByText('Для этой оценки карты нет')).toBeInTheDocument();
    expect(card.querySelectorAll('rect.heat-cell')).toHaveLength(0);
    await user.click(within(card).getByRole('button', { name: 'Открыть карту по видео' }));
    expect(new URLSearchParams(location).get('origin')).toBe('cv');
    const cv = screen.getByRole('dialog', { name: 'Игрок 01' });
    expect(cv.querySelectorAll('rect.heat-cell')).toHaveLength(2);
    expect(within(cv).getByText(/индивидуальная шкала/)).toBeInTheDocument();
    expect(within(cv).queryByText(/Роль в матче: (Фиксо|Пивот)/)).toBeNull();
  });
  it('shows no fake zero percent and labels a partial period as processed fragment', async () => {
    stub(standard);
    show(`/watch/matches/${A}?tab=stats&group=shots`);
    const table = await screen.findByRole('table', { name: 'Показатели игроков' });
    expect(within(table).getByText('Не было наблюдаемых возможностей')).toBeInTheDocument();
    expect(within(table).queryByText(/0%/)).toBeNull();
    expect(screen.getByText('По обработанному фрагменту записи')).toBeInTheDocument();
    // Максимум хозяев 8 с, гостей 12 с: обе карты на одной шкале 0–12.
    expect(screen.getAllByText(/0 — 12 с · общая шкала обеих команд/)).toHaveLength(2);
  });
  it('isolates CV failure and absent ratings from the protocol', async () => {
    const paths = stub((path) => {
      if (path.includes('/analysis'))
        return { status: 500, body: { error: { code: 'x', message: 'Сбой видеоанализа' } } };
      if (path.includes('/ratings')) return { status: 404, body: { error: { code: 'not_found', message: 'Нет' } } };
      return standard(path);
    });
    const user = userEvent.setup();
    show(`/watch/matches/${A}`);
    expect(await screen.findByText('Сбой видеоанализа')).toBeInTheDocument();
    expect(screen.getByRole('list', { name: 'Лента матча' })).toHaveTextContent('Игрок 01');
    expect(screen.getByLabelText('Счёт 3 : 2')).toBeInTheDocument();
    const before = paths.length;
    await user.click(screen.getByRole('button', { name: 'Повторить' }));
    await waitFor(() => expect(paths.length).toBeGreaterThan(before));
    expect(paths.some((p) => p.includes('understanding'))).toBe(false);
  });
  it('opens player movement by default when there are CV metrics but no published ratings', async () => {
    stub((path) =>
      path.includes('/ratings')
        ? { status: 404, body: { error: { code: 'not_found', message: 'Нет' } } }
        : standard(path),
    );
    show(`/watch/matches/${A}?tab=stats`);
    const table = await screen.findByRole('table', { name: 'Показатели игроков' });
    expect(within(table).getByText('Дистанция, м')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Перемещения' })).toHaveAttribute('aria-pressed', 'true');
  });
  it('opens a player card with video physics, goals and the average position on the heatmap', async () => {
    stub(standard);
    show(`/watch/matches/${A}?tab=stats&player_id=${P1}&origin=cv`);
    const card = await screen.findByRole('dialog', { name: 'Игрок 01' });
    const physics = await within(card).findByRole('region', { name: 'Физика по видео' });
    expect(within(physics).getByText('В кадре').nextSibling).toHaveTextContent('1:00');
    expect(within(physics).getByText('Дистанция').nextSibling).toHaveTextContent('0 м');
    expect(within(physics).getByText('Темп').nextSibling).toHaveTextContent('—');
    expect(within(physics).getByText('В кадре').parentElement).toHaveAttribute(
      'title',
      expect.stringContaining('не минуты на площадке'),
    );
    // Голы размечены в протоколе полностью: у игрока 1 гол.
    expect(within(card).getByText('Голы · ассисты').nextSibling).toHaveTextContent('1 · 0');
    expect(card.querySelector('circle.pitch-marker')).not.toBeNull();
    expect(within(card).getByText(/точка — средняя позиция/)).toBeInTheDocument();
  });
  it('does not render a late response of the previous match', async () => {
    let release!: () => void;
    const late = new Promise<void>((r) => {
      release = r;
    });
    stub((path) => {
      if (path.endsWith(`/public/matches/${A}`)) return { status: 200, body: match(A, 'Медленный'), delay: late };
      if (path.endsWith(`/public/matches/${B}`))
        return { status: 200, body: match(B, 'Быстрый', { public_protocol_id: null }) };
    });
    const user = userEvent.setup();
    show(`/watch/matches/${A}?tab=video`);
    await user.click(screen.getByRole('button', { name: 'к матчу B' }));
    expect(await screen.findByText('Быстрый')).toBeInTheDocument();
    release();
    await new Promise((r) => setTimeout(r, 10));
    expect(screen.queryByText('Медленный')).toBeNull();
  });
  it('explains an unknown player without a catalogue lookup', async () => {
    const paths = stub(standard);
    show(`/watch/matches/${A}?tab=players&player_id=${P2}`);
    expect(await screen.findByText('Этого игрока нет в опубликованных данных матча.')).toBeInTheDocument();
    expect(paths.some((p) => p.includes(P2))).toBe(false);
  });
  it('shows the match rating by actions in the lineups with its breakdown and what is missing', async () => {
    const lineup = [
      { player_id: P1, display_name: 'Игрок 01', shirt_number: '7', side: 'home' },
      { player_id: P2, display_name: 'Игрок 02', shirt_number: '4', side: 'away' },
    ];
    const points = {
      model_version: 'match-points-v1',
      ready: true,
      ready_sides: ['home', 'away'],
      complete: false,
      best_player_id: P1,
      items: [
        {
          player_id: P1,
          side: 'home',
          display_name: 'Игрок 01',
          goalkeeper: false,
          rating: 7.2,
          parts: [
            { key: 'goal', count: 1, points: 1 },
            { key: 'shot_on_target', count: 1, points: 0.15 },
          ],
        },
        {
          player_id: P2,
          side: 'away',
          display_name: 'Игрок 02',
          goalkeeper: true,
          rating: 5.6,
          parts: [{ key: 'goal_conceded', count: 1, points: -0.4 }],
        },
      ],
      missing: {
        goals_total: 1,
        goals_without_author: 0,
        actions_without_player: 2,
        goalkeeper_unknown: ['home'],
        without_on_court: 0,
        partial_categories: [],
        goals_by_side: { home: { total: 1, without_author: 0 }, away: { total: 0, without_author: 0 } },
        unlabelled_sides: [],
      },
      on_court_source: null,
      policy: {
        base: 6,
        min: 3,
        max: 10,
        pass_cap: 0.4,
        goal_authors_min: 0.8,
        points: { goal: 1, goal_conceded: -0.4 },
      },
    };
    const paths = stub((path) =>
      path.includes('/public/protocols/pp1')
        ? { status: 200, body: { ...protocol, lineup } }
        : path.includes(`/public/matches/${A}/match-rating`)
          ? { status: 200, body: points }
          : path.includes('/ratings')
            ? undefined
            : standard(path),
    );
    const user = userEvent.setup();
    show(`/watch/matches/${A}?tab=players`);
    const best = await screen.findByRole('button', { name: 'Рейтинг матча Игрок 01: 7,2, лучший игрок матча' });
    expect(best).toHaveTextContent('7,2');
    expect(screen.getByRole('button', { name: 'Рейтинг матча Игрок 02: 5,6' })).toHaveClass('tone-low');
    await user.click(best);
    expect(best).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByText('База 6,0 · Гол ×1 +1,0 · Удар в створ ×1 +0,15 → 7,2')).toBeInTheDocument();
    expect(screen.getByText(/очки за действия: гол \+1,0, пропущенный гол −0,4/)).toBeInTheDocument();
    expect(screen.getByText('У 2 отметок разметки не выбран игрок — они в рейтинг не вошли.')).toBeInTheDocument();
    expect(screen.getByText(/Не указан вратарь: Север\./)).toBeInTheDocument();
    expect(paths).toContain(`/api/v1/public/matches/${A}/match-rating`);
  });
  it('prefers the v2 match score in the lineup when a separate role score exists', async () => {
    const points = {
      model_version: 'match-points-v2',
      ready: true,
      ready_sides: ['home', 'away'],
      complete: true,
      best_player_id: P1,
      items: [
        {
          player_id: P1,
          side: 'home',
          display_name: 'Игрок 01',
          goalkeeper: false,
          rating: 6.1,
          completed_passes: 10,
          parts: [{ key: 'pass', count: 10, points: 0.1 }],
        },
      ],
      missing: {
        goals_total: 0,
        goals_without_author: 0,
        actions_without_player: 0,
        goalkeeper_unknown: [],
        without_on_court: 0,
        partial_categories: [],
      },
      on_court_source: 'manual',
      policy: { base: 6, min: 3, max: 10, pass_cap: 0.4, goal_authors_min: 0.8, points: { pass: 0.01 } },
    };
    const paths = stub((path) => (path.includes('/match-rating') ? { status: 200, body: points } : standard(path)));
    show(`/watch/matches/${A}?tab=players`);
    const best = await screen.findByRole('button', { name: 'Рейтинг матча Игрок 01: 6,1, лучший игрок матча' });
    expect(paths).toContain(`/api/v1/public/matches/${A}/ratings`);
    expect(screen.queryByRole('button', { name: 'Оценка Игрок 01' })).not.toBeInTheDocument();
    await userEvent.setup().click(best);
    expect(screen.getByText('База 6,0 · Точные передачи 10/10 +0,1 → 6,1')).toBeInTheDocument();
  });
  it('rejects a malformed id without requests', () => {
    const paths = stub(standard);
    show('/watch/matches/not-a-uuid');
    expect(screen.getByRole('alert')).toHaveTextContent('Неверная ссылка на матч.');
    expect(paths).toEqual([]);
  });
  it('shows goal minutes from the broadcast scoreboard when the protocol has only the score', async () => {
    const scoreOnly = { ...protocol, protocol: { ...protocol.protocol, events: [] } };
    const board = {
      overlay: 'Мяч ТВ',
      final: { left: 3, right: 2 },
      goals: [
        { side: 'left', period: 1, elapsed_s: 70 },
        { side: 'right', period: 1, elapsed_s: 400 },
        { side: 'left', period: 2, elapsed_s: 30 },
        { side: 'right', period: 2, elapsed_s: 500 },
        { side: 'left', period: 2, elapsed_s: 1100 },
      ],
    };
    stub((path) =>
      path.includes('/public/protocols/pp1')
        ? { status: 200, body: scoreOnly }
        : path.includes(`/public/matches/${A}/analysis`)
          ? { status: 200, body: { ...analysis, scoreboard: board } }
          : standard(path),
    );
    show(`/watch/matches/${A}?tab=events`);
    const scorers = await screen.findByLabelText('Авторы голов');
    expect(
      within(scorers)
        .getAllByRole('listitem')
        .map((li) => li.textContent?.trim()),
    ).toEqual(["2' 21' 39'", "7' 29'"]);
    expect(screen.getByText('Минуты голов — по табло трансляции')).toBeInTheDocument();
    const list = screen.getByRole('list', { name: 'Лента матча' });
    expect(within(list).getByText('Гол · 3 : 2')).toBeInTheDocument();
    expect(within(list).getByText('Конец 1-го тайма · 1 : 1')).toBeInTheDocument();
  });
  it('keeps glass controls usable with a missing WebGL context', async () => {
    vi.stubGlobal('WebGL2RenderingContext', class {});
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    const paths = stub(standard);
    const user = userEvent.setup();
    show(`/watch/matches/${A}?tab=events&period=2`);
    const nav = await screen.findByRole('navigation', { name: 'Разделы матча' });
    await waitFor(() => expect(nav).toHaveAttribute('data-glass-host'));
    const players = within(nav).getByRole('link', { name: 'Составы' });
    const href = players.getAttribute('href');
    expect(href).toContain('tab=players');
    await user.click(players);
    expect(location).toBe(href);
    expect(new URLSearchParams(location).get('period')).toBe('2');
    expect(players).toHaveAttribute('aria-current', 'page');
    expect(within(nav).getByRole('link', { name: 'События' })).not.toHaveAttribute('aria-current');
    expect(paths.every((path) => !path.includes('glass='))).toBe(true);
    expect(screen.getByRole('link', { name: /К календарю матчей/ })).toHaveAttribute('href', `/`);
  });
});
