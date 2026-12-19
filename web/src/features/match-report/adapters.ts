import type { AnalysisRun, MatchPoints, MatchRatingsView, PublicAnalysis, PublicProtocol } from '../../api/domain';
import { isUuid } from '../navigation/query';
import type { PlayerOrigin, ReportContext } from './model';
import { isVideoPreview } from './playerStats';

type Side = 'home' | 'away';
type CvPlayer = PublicAnalysis['players'][number];
type RatingRow = MatchRatingsView['items'][number];
export type RosterRow = {
  playerId: string;
  videoAlias?: VideoAlias;
  name: string;
  shirtNumber: string | null;
  side: Side | null;
  sources: PlayerOrigin[];
  cv: CvPlayer | null;
  rating: RatingRow | null;
};

// Публичный API не раскрывает источники карты рейтинга, поэтому совместимость не доказуема.
export function canAttachCurrentCv(context: ReportContext, origin: PlayerOrigin): boolean {
  return origin !== 'rating' && context.cvRunId !== null;
}

export function periodLabel(key: string, name: string, partial: boolean): string {
  return key === 'all' && partial ? 'Обработанный фрагмент' : name;
}

// Кадры встречаются и в матчах без предварительных оценок. В адрес попадает только SHA-256.
export function videoPortrait(root: string, points: MatchPoints, playerId: string): string | undefined {
  if (!('video_portraits' in points)) return;
  const portraits = points.video_portraits;
  if (!portraits || typeof portraits !== 'object' || Array.isArray(portraits)) return;
  const hash = (portraits as Record<string, unknown>)[playerId];
  if (typeof hash !== 'string' || !/^[0-9a-f]{64}$/.test(hash)) return;
  return `${root}/portraits/${hash}.jpg`;
}

type VideoAlias = Pick<CvPlayer, 'player_id' | 'display_name' | 'side'> &
  Partial<Pick<CvPlayer, 'metrics' | 'period_metrics'>>;

// Псевдонимы есть только в отдельном статическом расчёте. По одному имени в протоколе их не определяем.
export function videoAliases(points?: MatchPoints | null): VideoAlias[] {
  if (!points || !isVideoPreview(points) || !('video_aliases' in points) || !Array.isArray(points.video_aliases))
    return [];
  return points.video_aliases.filter(
    (p) =>
      typeof p?.player_id === 'string' &&
      isUuid(p.player_id) &&
      (p.side === 'home' || p.side === 'away') &&
      p.display_name === `Игрок ID-${p.player_id.slice(0, 6).toUpperCase()}`,
  );
}

// Соединение только по UUID; имя и номер — подписи выбранного источника.
export function mergeRoster({
  protocol,
  cv,
  ratings,
  points,
  teams,
}: {
  protocol: PublicProtocol | null;
  cv: PublicAnalysis | null;
  points?: MatchPoints | null;
} & (
  | { ratings: null; teams?: { home: string; away: string } }
  | { ratings: MatchRatingsView | null; teams: { home: string; away: string } }
)): RosterRow[] {
  const rows = new Map<string, RosterRow>();
  const row = (playerId: string, name: string, side: Side | null) => {
    let value = rows.get(playerId);
    if (!value) {
      value = { playerId, name, shirtNumber: null, side, sources: [], cv: null, rating: null };
      rows.set(playerId, value);
    }
    return value;
  };
  for (const p of protocol?.lineup ?? []) {
    const value = row(p.player_id, p.display_name, p.side);
    value.shirtNumber = p.shirt_number;
    value.sources.push('protocol');
  }
  for (const p of cv?.players ?? []) {
    const value = row(p.player_id, p.display_name, p.side);
    value.cv = p;
    value.sources.push('cv');
    if (!value.sources.includes('protocol')) value.shirtNumber = p.shirt_number;
  }
  for (const r of ratings?.items ?? []) {
    const side = r.team_id === teams?.home ? 'home' : r.team_id === teams?.away ? 'away' : null;
    const value = row(r.player_id, r.display_name, side);
    value.rating = r;
    value.sources.push('rating');
    if (!value.sources.includes('protocol')) value.name = r.display_name;
  }
  const aliases = videoAliases(points).filter((a) => !rows.has(a.player_id));
  if (aliases.length) {
    // Условные строки «Команда · игрок N» не описывают дополнительных людей в видеосоставе.
    // Сохраняем заполненные строки и любые ссылки из официальных событий.
    const active = new Set(points?.items.map((item) => item.player_id));
    for (const e of protocol?.protocol.events ?? []) {
      if ('player_id' in e && e.player_id) active.add(e.player_id);
      if (e.kind === 'goal' && e.assist_id) active.add(e.assist_id);
    }
    for (const r of rows.values()) {
      if (
        aliases.some((a) => a.side === r.side) &&
        / · игрок [0-9]+$/u.test(r.name) &&
        !r.shirtNumber &&
        !r.rating &&
        !active.has(r.playerId)
      )
        rows.delete(r.playerId);
    }
    for (const a of aliases) {
      const value = row(a.player_id, a.display_name, a.side);
      value.videoAlias = a;
      value.sources.push('cv');
    }
  }
  const order = { home: 0, away: 1 };
  return [...rows.values()].sort((a, b) => (a.side ? order[a.side] : 2) - (b.side ? order[b.side] : 2));
}

const PLAYER_KEYS = [
  'distance_m',
  'observed_s',
  'm_per_min',
  'hsr_m',
  'sprints',
  'vmax_ms',
  'heatmap_s',
  'heatmap_partial',
] as const;
const TEAM_KEYS = [
  'distance_m',
  'observed_s',
  'm_per_min',
  'hsr_m',
  'sprints',
  'heatmap_s',
  'width_m',
  'depth_m',
  'compactness_m2',
] as const;
type Loose = Record<string, unknown>;
const pick = (source: Loose | undefined, keys: readonly string[]) =>
  Object.fromEntries(keys.map((k) => [k, source?.[k] ?? null]));

// Кабинетный предпросмотр: тот же whitelist, что и серверный public_analysis, без треков и evidence.
export function publicAnalysisFromRun(run: AnalysisRun): PublicAnalysis {
  const report = run.report as Loose;
  const manifest = run.manifest as Loose;
  const pitch = (report.pitch ?? {}) as Loose;
  const match = (report.match ?? {}) as Loose;
  const periods = ((report.periods ?? []) as Loose[]).map((p) => {
    const teams = Object.fromEntries(
      Object.entries((p.teams ?? {}) as Record<string, Loose>)
        .filter(([side]) => side === 'A' || side === 'B')
        .map(([side, values]) => {
          const kept = pick(values, TEAM_KEYS);
          const notes = Object.fromEntries(
            Object.entries(kept)
              .filter(([, v]) => v === null)
              .map(([k]) => [k, values.observed_s ? 'Недостаточно данных' : 'Нет наблюдений команды']),
          );
          return [side, { ...kept, low_data: Boolean(values.low_data), metric_notes: notes }];
        }),
    );
    return {
      key: p.key,
      name: p.name,
      duration_s: p.duration_s,
      spans: p.spans,
      thirds: p.thirds,
      flow: p.flow,
      teams,
    };
  });
  return {
    match_id: run.match_id,
    run_id: run.id,
    pitch: {
      length_m: pitch.length_m,
      width_m: pitch.width_m,
      cell_m: pitch.cell_m,
      orientation: pitch.orientation ?? 'camera',
    },
    teams: ((run.context as Loose).teams ?? {}) as PublicAnalysis['teams'],
    side_map: run.side_map,
    primary_period_key: String(manifest.primary_period_key),
    video_s: Number((manifest.source_video as Loose | undefined)?.duration_s),
    processed_s: Number(match.processed_s),
    partial: run.partial,
    periods,
    players: run.players.map((p) => ({
      player_id: p.player_id,
      display_name: p.display_name,
      shirt_number: p.shirt_number,
      side: p.side,
      period_metrics: Object.fromEntries(
        Object.entries(p.period_metrics ?? {}).map(([key, m]) => [key, pick(m, PLAYER_KEYS) as CvPlayer['metrics']]),
      ),
      metrics: pick(p.metrics as Loose, PLAYER_KEYS) as CvPlayer['metrics'],
    })),
  };
}
