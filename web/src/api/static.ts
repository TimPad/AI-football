// Снимок части зрителя для статического хостинга (Object Storage): вместо сервера — файлы, выгруженные
// scripts/export_static_site.py. Ответ на запрос лежит в файле, имя которого строится из пути и отсортированных
// параметров одинаково здесь и в aifootball.static_site.static_file. Списки с фильтрами (матч-центр по дням,
// «ближайшие» и «последние», каталог турниров, матчи турнира) считаются в браузере по полному списку открытых
// матчей — их сочетаний слишком много для файлов, а «ближайшие» должны идти от текущего времени зрителя.
import { ApiError } from './client';
import type { PublicMatch, PublicTournament } from './domain';

export const STATIC_SITE = import.meta.env.VITE_STATIC_SITE === '1';
export const STATIC_ROOT = '/static-api';
const MATCH_ZONE = 'Europe/Moscow';
const UUID = '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}';

export type SnapshotInfo = { root: string; generated_at: string; video_matches?: string[] };
type StoredError = { __static_error: { status: number; body: { error?: Record<string, unknown> } | null } };

const base64url = (text: string) =>
  btoa(String.fromCharCode(...new TextEncoder().encode(text)))
    .replace(/\+/g, '-')
    .replace(/\//g, '_')
    .replace(/=+$/, '');

/** Файл ответа внутри снимка: путь API без /api/v1, затем index.json или q-<параметры в base64url>.json. */
export function staticFile(path: string): string {
  const split = path.indexOf('?');
  const base = split < 0 ? path : path.slice(0, split);
  const pairs = [...new URLSearchParams(split < 0 ? '' : path.slice(split + 1))].sort(([a, x], [b, y]) =>
    a < b ? -1 : a > b ? 1 : x < y ? -1 : x > y ? 1 : 0,
  );
  const canonical = pairs.map(([k, v]) => `${k}=${v}`).join('&');
  return `${base}/${canonical ? `q-${base64url(canonical)}` : 'index'}.json`;
}

const zoneDay = (iso: string | number | Date, zone: string) =>
  new Intl.DateTimeFormat('en-CA', { timeZone: zone, year: 'numeric', month: '2-digit', day: '2-digit' }).format(
    new Date(iso),
  );
const at = (m: PublicMatch) => Date.parse(m.scheduled_at);
const byTime = (a: PublicMatch, b: PublicMatch) => at(a) - at(b) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
const notFound = (message: string) => new ApiError('not_found', message, {}, undefined, 404);

/** Отбор по турниру, команде и строке поиска — как match_query на сервере (поиск без учёта регистра). */
function filterMatches(matches: PublicMatch[], params: URLSearchParams) {
  const tid = params.get('tournament_id');
  const team = params.get('team_id');
  const q = (params.get('q') ?? '').trim().toLocaleLowerCase('ru');
  return matches.filter(
    (m) =>
      (!tid || m.tournament.id === tid) &&
      (!team || m.home_team_id === team || m.away_team_id === team) &&
      (!q || [m.tournament.name, m.home_name, m.away_name].some((s) => s.toLocaleLowerCase('ru').includes(q))),
  );
}

/** /public/matches: матчи игрового дня (по Москве) с соседними днями, где матчи есть. */
export function dayPage(matches: PublicMatch[], params: URLSearchParams, now: Date) {
  const day = params.get('day') || zoneDay(now, MATCH_ZONE);
  const status = params.get('status') ?? 'all';
  const filtered = filterMatches(matches, params);
  const days = filtered.map((m) => zoneDay(m.scheduled_at, MATCH_ZONE));
  const before = days.filter((d) => d < day).sort();
  const after = days.filter((d) => d > day).sort();
  const shown = (m: PublicMatch) =>
    status === 'live'
      ? m.status === 'live'
      : status === 'finished'
        ? m.status === 'ended'
        : status === 'upcoming'
          ? m.status === 'scheduled' && at(m) >= now.getTime()
          : true;
  const name = (m: PublicMatch) => m.tournament.name.toLocaleLowerCase('ru');
  const items = filtered
    .filter((m, i) => days[i] === day && shown(m))
    .sort(
      (a, b) =>
        (name(a) < name(b) ? -1 : name(a) > name(b) ? 1 : 0) ||
        (a.tournament.id < b.tournament.id ? -1 : a.tournament.id > b.tournament.id ? 1 : 0) ||
        byTime(a, b),
    );
  const totals: Record<string, number> = {};
  for (const m of items) totals[m.tournament.id] = (totals[m.tournament.id] ?? 0) + 1;
  return {
    day,
    timezone: MATCH_ZONE,
    generated_at: now.toISOString(),
    items,
    total: items.length,
    next_cursor: null,
    tournament_totals: totals,
    previous_day: before.at(-1) ?? null,
    next_day: after[0] ?? null,
  };
}

/** /public/matches/upcoming: назначенные матчи на ближайшие 14 дней, не больше трёх. */
export function upcomingMatches(matches: PublicMatch[], params: URLSearchParams, now: Date) {
  const until = now.getTime() + 14 * 86400_000;
  const limit = Math.min(3, Math.max(1, Number(params.get('limit')) || 3));
  const items = filterMatches(matches, params)
    .filter((m) => m.status === 'scheduled' && at(m) >= now.getTime() && at(m) <= until)
    .sort(byTime)
    .slice(0, limit);
  return { timezone: MATCH_ZONE, generated_at: now.toISOString(), items };
}

/** /public/matches/recent: завершённые матчи, последние сначала, не больше пяти. */
export function recentMatches(matches: PublicMatch[], params: URLSearchParams, now: Date) {
  const limit = Math.min(5, Math.max(1, Number(params.get('limit')) || 5));
  const items = filterMatches(matches, params)
    .filter((m) => m.status === 'ended' && at(m) < now.getTime())
    .sort((a, b) => at(b) - at(a) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
    .slice(0, limit);
  return { timezone: MATCH_ZONE, generated_at: now.toISOString(), items };
}

const page = <T>(items: T[], params: URLSearchParams) => {
  const offset = Math.max(0, Number(params.get('offset')) || 0);
  const limit = Math.max(1, Number(params.get('limit')) || 50);
  return { items: items.slice(offset, offset + limit), total: items.length };
};

/** /public/tournaments: каталог открытых турниров, новые сначала, поиск по названию. */
export function tournamentList(tournaments: PublicTournament[], params: URLSearchParams) {
  const q = (params.get('q') ?? '').trim().toLocaleLowerCase('ru');
  const found = tournaments
    .filter((t) => !q || t.name.toLocaleLowerCase('ru').includes(q))
    .sort((a, b) => (a.starts_on < b.starts_on ? 1 : a.starts_on > b.starts_on ? -1 : 0));
  return page(found, params);
}

/** /public/tournaments/{id}/matches: календарь турнира, день — по часовому поясу турнира. */
export function tournamentMatches(
  matches: PublicMatch[],
  tournaments: PublicTournament[],
  tid: string,
  params: URLSearchParams,
) {
  const tournament = tournaments.find((t) => t.id === tid);
  if (!tournament) throw notFound('Турнир не найден');
  const day = params.get('day');
  const team = params.get('team_id');
  const found = matches
    .filter(
      (m) =>
        m.tournament.id === tid &&
        (!day || zoneDay(m.scheduled_at, tournament.timezone) === day) &&
        (!team || m.home_team_id === team || m.away_team_id === team),
    )
    .sort(byTime);
  return page(found, params);
}

let snapshot: Promise<SnapshotInfo> | null = null;
let datasets: Promise<{ matches: PublicMatch[]; tournaments: PublicTournament[] }> | null = null;

async function getJson<T>(url: string, signal?: AbortSignal | null, cache: RequestCache = 'default'): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, { signal: signal ?? AbortSignal.timeout(30000), cache });
  } catch {
    throw new ApiError('network', 'Не удалось загрузить данные. Проверьте соединение.');
  }
  if (!response.ok) throw notFound('Этих данных нет в снимке');
  try {
    return await response.json();
  } catch {
    throw notFound('Этих данных нет в снимке');
  }
}

/** Где лежит текущий снимок и когда он выгружен; указатель не кэшируется, файлы снимка — неизменны. */
export function snapshotInfo(): Promise<SnapshotInfo> {
  snapshot ??= getJson<SnapshotInfo>(`${STATIC_ROOT}/current.json`, null, 'no-cache').catch((e) => {
    snapshot = null;
    throw e;
  });
  return snapshot;
}

function loadDatasets(root: string) {
  datasets ??= Promise.all([
    getJson<PublicMatch[]>(`${root}/matches.json`),
    getJson<PublicTournament[]>(`${root}/tournaments.json`),
  ])
    .then(([matches, tournaments]) => ({ matches, tournaments }))
    .catch((e) => {
      datasets = null;
      throw e;
    });
  return datasets;
}

/** Ответ на GET /public/... из снимка; запросы кабинета в снимке недоступны. */
export async function staticApi<T>(path: string, options: RequestInit = {}): Promise<T> {
  if (options.method && options.method !== 'GET') throw new ApiError('static', 'В снимке можно только смотреть');
  if (!path.startsWith('/public/')) throw notFound('Кабинет в снимке недоступен');
  const { root } = await snapshotInfo();
  const split = path.indexOf('?');
  const base = split < 0 ? path : path.slice(0, split);
  const params = new URLSearchParams(split < 0 ? '' : path.slice(split + 1));
  const now = new Date();
  const computed: Record<string, (d: { matches: PublicMatch[]; tournaments: PublicTournament[] }) => unknown> = {
    '/public/matches': (d) => dayPage(d.matches, params, now),
    '/public/matches/upcoming': (d) => upcomingMatches(d.matches, params, now),
    '/public/matches/recent': (d) => recentMatches(d.matches, params, now),
    '/public/tournaments': (d) => tournamentList(d.tournaments, params),
  };
  const calendar = base.match(new RegExp(`^/public/tournaments/(${UUID})/matches$`));
  if (computed[base] || calendar) {
    const data = await loadDatasets(root);
    return (
      calendar ? tournamentMatches(data.matches, data.tournaments, calendar[1], params) : computed[base](data)
    ) as T;
  }
  const value = await getJson<T | StoredError>(`${root}${staticFile(path)}`, options.signal);
  if (value && typeof value === 'object' && '__static_error' in value) {
    const { status, body } = value.__static_error;
    const error = (body?.error ?? {}) as { code?: string; message?: string; fields?: Record<string, string> };
    throw new ApiError(
      error.code ?? 'request',
      error.message ?? `Ошибка сервера (${status})`,
      error.fields ?? {},
      undefined,
      status,
    );
  }
  return value as T;
}
