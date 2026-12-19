import type { MatchPoints, PublicAnalysis, PublicProtocol, TeamActionStats } from '../../api/domain';
import type { RosterRow } from './adapters';
import type { StatGroup } from './facts';
import { accuracy, MIN_PASSES_FOR_PERCENT } from './passes';

// В статическом экспорте сохранён отдельный пересчёт распознанных событий.
// Не дополняем его действиями из размеченной версии, даже когда у игрока нет событий.
type VideoTotals = {
  player_id: string;
  side: 'home' | 'away';
  pass: number;
  completed: number;
  turnover: number;
  interception: number;
  tackle: number;
  pickup: number;
  shot: number;
  on_target: number;
  shot_block: number;
  save: number;
};
type VideoStats = TeamActionStats & { video_players?: VideoTotals[] };
type CvPlayer = PublicAnalysis['players'][number];
export const periodMetrics = (
  p: CvPlayer | null,
  period: string,
): NonNullable<CvPlayer['period_metrics']>[string] | undefined =>
  period === 'all' ? p?.metrics : p?.period_metrics?.[period];

type PlayerMarks = { goals: number; assists: number; yellow: number; red: number };
export function playerMarks(p: PublicProtocol | null, period = 'all'): Record<string, PlayerMarks> {
  const out: Record<string, PlayerMarks> = {};
  const get = (id: string) => (out[id] ??= { goals: 0, assists: 0, yellow: 0, red: 0 });
  for (const e of p?.protocol.events ?? []) {
    if (period !== 'all' && String(e.period) !== period) continue;
    if (e.kind === 'goal') {
      if (e.player_id && !e.own_goal) get(e.player_id).goals++;
      if (e.assist_known && e.assist_id) get(e.assist_id).assists++;
    }
    if (e.kind === 'card' && e.player_id) {
      if (e.card === 'yellow') get(e.player_id).yellow++;
      else get(e.player_id).red++;
    }
  }
  return out;
}

// Не приписываем нули тем, кто известен только из видео или отсутствует в протоколе.
export function matchPlayers(
  roster: RosterRow[],
  period: string,
  protocol: PublicProtocol | null,
  actions: TeamActionStats | null,
  points: MatchPoints | null,
) {
  const marks = playerMarks(protocol, period);
  const completed = protocol?.protocol.completeness;
  const missingScorer = new Set<string>();
  const missingAssist = new Set<string>();
  for (const e of protocol?.protocol.events ?? []) {
    if (e.kind !== 'goal' || !e.side || e.own_goal) continue;
    if (period !== 'all' && e.period != null && String(e.period) !== period) continue;
    if (!e.player_id || (period !== 'all' && e.period == null)) missingScorer.add(e.side);
    if (e.assist_known === false || (period !== 'all' && e.period == null)) missingAssist.add(e.side);
  }
  const stats: VideoStats | null = actions?.period === period ? actions : null;
  const video = new Map(stats?.video_players?.map((a) => [a.player_id, a]));
  const byPlayer = new Map(!stats?.video_players ? stats?.player_actions?.map((a) => [a.player_id, a]) : []);
  const passes = new Map(stats?.pass_players.map((p) => [p.player_id, p]));
  const scores = new Map(points?.items.map((p) => [p.player_id, p]));
  return roster.map((row) => {
    const id = row.playerId;
    const marksOf = marks[id];
    const official = row.sources.includes('protocol');
    const hasTime = period === 'all' || completed?.time === 'complete';
    const goals =
      marksOf?.goals ||
      (official && hasTime && completed?.goals === 'complete' && row.side && !missingScorer.has(row.side) ? 0 : null);
    const assists =
      marksOf?.assists ||
      (official && hasTime && completed?.assists === 'complete' && row.side && !missingAssist.has(row.side) ? 0 : null);
    const action = byPlayer.get(id);
    const replay = video.get(id);
    const pass = passes.get(id);
    const score = scores.get(id);
    const metrics = periodMetrics(row.cv, period);
    const marksForPlayer = stats?.shots.filter((s) => s.player_id === id) ?? [];
    const onTarget = marksForPlayer.filter((s) => s.goal || s.on_target).length;
    const knownShots = marksForPlayer.length && marksForPlayer.every((s) => s.outcome !== 'unknown');
    return {
      row,
      marks: marksOf,
      metrics,
      pass,
      values: {
        goals,
        assists,
        rating: period === 'all' ? score?.rating : undefined,
        shots: stats?.video_players ? replay?.shot : (action?.shots_total ?? (marksForPlayer.length || null)),
        target: stats?.video_players
          ? replay?.on_target
          : stats?.player_actions
            ? action?.shots_on_target
            : onTarget || (knownShots ? 0 : null),
        passes: pass?.total ?? replay?.pass,
        accurate: pass?.known ? pass.accurate : replay?.completed,
        accuracy: pass && accuracy([pass], MIN_PASSES_FOR_PERCENT).percent,
        length: pass?.length_m,
        duels: action?.duels_won,
        duelAttempts: action?.duels_known,
        recoveries: action?.recoveries,
        interceptions: action?.interceptions ?? replay?.interception,
        blocks: action?.shot_blocks ?? replay?.shot_block,
        tackles: replay?.tackle,
        pickups: replay?.pickup,
        losses: action?.turnovers ?? replay?.turnover,
        saves: action?.saves ?? (replay?.save || (score?.goalkeeper && replay?.save === 0 ? 0 : null)),
        distribution: action?.distribution_accurate,
        distributionAttempts: action?.distribution_known,
        observed_s: metrics?.observed_s,
        distance_m: metrics?.distance_m,
        m_per_min: metrics?.m_per_min,
        hsr_m: metrics?.hsr_m,
        sprints: metrics?.sprints,
        vmax_ms: metrics?.vmax_ms,
      },
    };
  });
}
export type PlayerStats = ReturnType<typeof matchPlayers>[number];
export type ValueKey = keyof PlayerStats['values'];
export const columns: Record<StatGroup, ValueKey[]> = {
  summary: ['rating', 'goals', 'assists', 'shots', 'passes', 'recoveries', 'interceptions', 'saves', 'distance_m'],
  shots: ['shots', 'target'],
  passes: ['passes', 'accurate', 'accuracy', 'length'],
  defense: ['recoveries', 'interceptions', 'tackles', 'pickups', 'blocks', 'duels', 'duelAttempts', 'losses'],
  goalkeepers: ['saves', 'distribution', 'distributionAttempts'],
  movement: ['observed_s', 'distance_m', 'm_per_min', 'hsr_m', 'sprints', 'vmax_ms'],
};
export const labels: Record<ValueKey, string> = {
  goals: 'Голы',
  assists: 'Ассисты',
  rating: 'Оценка',
  shots: 'Всего ударов',
  target: 'В створ',
  passes: 'Передачи',
  accurate: 'Точные',
  accuracy: 'Точность',
  length: 'Средняя длина, м',
  duels: 'Выиграно',
  duelAttempts: 'Единоборства с исходом',
  recoveries: 'Возвраты',
  interceptions: 'Перехваты',
  tackles: 'Отборы',
  pickups: 'Подборы',
  blocks: 'Блоки',
  losses: 'Потери',
  saves: 'Сейвы',
  distribution: 'Точные вводы',
  distributionAttempts: 'Вводы с исходом',
  observed_s: 'В кадре',
  distance_m: 'Дистанция, м',
  m_per_min: 'Темп, м/мин',
  hsr_m: 'Быстрый бег, м',
  sprints: 'Спринты',
  vmax_ms: 'Макс., м/с',
};
