import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import type { PublicMatch, PublicTournament } from './domain';
import { dayPage, recentMatches, staticFile, tournamentList, tournamentMatches, upcomingMatches } from './static';

// Те же векторы — в tests/test_static_site.py: имя файла строится одинаково в выгрузке и на странице.
it('names snapshot files by path and sorted decoded parameters', () => {
  expect(staticFile('/public/matches/m1')).toBe('/public/matches/m1/index.json');
  expect(staticFile('/public/matches/m1/action-stats?period=all')).toBe(
    '/public/matches/m1/action-stats/q-cGVyaW9kPWFsbA.json',
  );
  expect(staticFile('/public/x?offset=0&limit=50')).toBe(staticFile('/public/x?limit=50&offset=0'));
  expect(staticFile('/public/x?limit=50&offset=0')).toBe('/public/x/q-bGltaXQ9NTAmb2Zmc2V0PTA.json');
  expect(staticFile(`/public/x?stage_label=${encodeURIComponent('Финал')}`)).toBe(
    '/public/x/q-c3RhZ2VfbGFiZWw90KTQuNC90LDQuw.json',
  );
});

const tournament = (id: string, name: string, starts_on = '2026-09-01') =>
  ({ id, name, starts_on, timezone: 'Europe/Moscow' }) as PublicTournament;
const league = tournament('t1', 'Молодёжная лига');
const cup = tournament('t2', 'Арена', '2026-10-01');
const match = (id: string, t: PublicTournament, at: string, status: string, home = 'ВШЭ Ю', away = 'JWH') =>
  ({
    id,
    tournament: t,
    scheduled_at: at,
    status,
    home_name: home,
    away_name: away,
    home_team_id: `team-${home}`,
    away_team_id: `team-${away}`,
  }) as PublicMatch;
const matches = [
  match('a', league, '2026-12-06T15:00:00+03:00', 'ended', 'ВШЭ Ю', 'Reservoir Dogs'),
  match('b', cup, '2026-12-06T12:00:00+03:00', 'ended'),
  match('c', league, '2026-12-06T23:30:00+00:00', 'scheduled'), // по Москве уже 7 декабря
  match('d', league, '2026-11-29T18:00:00+03:00', 'ended', 'ФК «Мархур»', 'ВШЭ Ю'),
  match('e', league, '2027-01-10T18:00:00+03:00', 'scheduled'),
];
const now = new Date('2026-12-08T09:00:00Z');
const ids = (page: { items: PublicMatch[] }) => page.items.map((m) => m.id);

it('builds a match day by Moscow date, groups tournaments by name and points to the nearest match days', () => {
  const page = dayPage(matches, new URLSearchParams('day=2026-12-06&status=all'), now);
  expect(ids(page)).toEqual(['b', 'a']);
  expect(page).toMatchObject({
    total: 2,
    next_cursor: null,
    tournament_totals: { t1: 1, t2: 1 },
    previous_day: '2026-11-29',
    next_day: '2026-12-07',
  });
  const empty = dayPage(matches, new URLSearchParams('status=all'), now); // сегодня по Москве — 8 декабря
  expect(empty).toMatchObject({ day: '2026-12-08', total: 0, previous_day: '2026-12-07', next_day: '2027-01-10' });
});

it('filters a match day by status, tournament, team and case-insensitive search', () => {
  const day = (query: string) => ids(dayPage(matches, new URLSearchParams(query), now));
  expect(day('day=2026-12-07&status=upcoming')).toEqual([]); // назначен, но время уже прошло
  expect(day('day=2026-12-07&status=all')).toEqual(['c']);
  expect(day('day=2026-12-06&status=finished&tournament_id=t1')).toEqual(['a']);
  expect(day('day=2026-12-06&team_id=team-JWH')).toEqual(['b']);
  expect(day('day=2026-12-06&q=reservoir')).toEqual(['a']);
  expect(dayPage(matches, new URLSearchParams('day=2026-12-06&q=reservoir'), now).previous_day).toBeNull();
});

it('lists upcoming matches for two weeks from now and recent finished ones newest first', () => {
  const soon = [...matches, match('f', cup, '2026-12-12T12:00:00+03:00', 'scheduled')];
  expect(ids(upcomingMatches(soon, new URLSearchParams(), now))).toEqual(['f']);
  expect(ids(recentMatches(soon, new URLSearchParams(), now))).toEqual(['a', 'b', 'd']);
  expect(ids(recentMatches(soon, new URLSearchParams('tournament_id=t2'), now))).toEqual(['b']);
});

it('pages the tournament catalog and a tournament calendar', () => {
  expect(tournamentList([league, cup], new URLSearchParams('limit=100&offset=0')).items).toEqual([cup, league]);
  expect(tournamentList([league, cup], new URLSearchParams('q=лиг'))).toEqual({ items: [league], total: 1 });
  const calendar = (query: string) => tournamentMatches(matches, [league, cup], 't1', new URLSearchParams(query));
  expect(calendar('limit=100&offset=0')).toMatchObject({ total: 4 });
  expect(ids(calendar('limit=2&offset=0'))).toEqual(['d', 'a']);
  expect(ids(calendar('day=2026-12-07&limit=20'))).toEqual(['c']);
  expect(ids(calendar('team_id=team-Reservoir Dogs'))).toEqual(['a']);
  expect(() => tournamentMatches(matches, [league], 't9', new URLSearchParams())).toThrow('Турнир не найден');
});

beforeEach(() => vi.resetModules());
afterEach(() => vi.unstubAllGlobals());

const failure = (p: Promise<unknown>) =>
  p.then(
    () => {
      throw new Error('ожидалась ошибка');
    },
    (e: unknown) => e as { status: number; code: string; message: string },
  );

function serve(files: Record<string, unknown>) {
  const fetch = vi.fn(async (url: string) =>
    url in files ? new Response(JSON.stringify(files[url])) : new Response('<html>', { status: 404 }),
  );
  vi.stubGlobal('fetch', fetch);
  return fetch;
}

it('reads answers from the current snapshot and replays stored server errors', async () => {
  const root = '/static-api/20261208-090000';
  const fetch = serve({
    '/static-api/current.json': { root, generated_at: now.toISOString() },
    [`${root}/public/matches/a/index.json`]: { id: 'a' },
    [`${root}/public/matches/a/analysis/index.json`]: {
      __static_error: { status: 404, body: { error: { code: 'not_found', message: 'Видеоанализ не опубликован' } } },
    },
    [`${root}/matches.json`]: matches,
    [`${root}/tournaments.json`]: [league, cup],
  });
  const { staticApi } = await import('./static');
  const { ApiError } = await import('./client');
  await expect(staticApi('/public/matches/a')).resolves.toEqual({ id: 'a' });
  const absent = await failure(staticApi('/public/matches/a/analysis'));
  expect(absent).toBeInstanceOf(ApiError);
  expect([absent.status, absent.code, absent.message]).toEqual([404, 'not_found', 'Видеоанализ не опубликован']);
  const missing = await failure(staticApi('/public/matches/zzz'));
  expect([missing.status, missing.message]).toEqual([404, 'Этих данных нет в снимке']);
  const calendar = await failure(staticApi('/public/tournaments/00000000-0000-0000-0000-000000000000/matches'));
  expect(calendar.message).toBe('Турнир не найден');
  await expect(staticApi('/public/matches/recent?limit=1')).resolves.toMatchObject({ items: [{ id: 'a' }] });
  await expect(staticApi('/tournaments')).rejects.toThrow('Кабинет в снимке недоступен');
  // Указатель снимка и наборы матчей загружаются один раз.
  expect(fetch.mock.calls.filter(([url]) => url === '/static-api/current.json')).toHaveLength(1);
  expect(fetch.mock.calls.filter(([url]) => url === `${root}/matches.json`)).toHaveLength(1);
});
