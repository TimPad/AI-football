import type { MatchPoints, PublicAnalysis, PublicProtocol, TeamActionStats } from '../../api/domain';
import type { RosterRow } from './adapters';
import { ATTACK_LABELS, attackMetrics } from './attack';
import type { StatGroup } from './facts';
import { accuracy, MIN_PASSES_FOR_PERCENT } from './passes';

// В статическом экспорте сохранён отдельный пересчёт распознанных событий.
// Не дополняем его действиями из размеченной версии, даже когда у игрока нет событий.
type VideoTotals = {
  player_id: string;
  side: 'home' | 'away';
  goals?: number | null;
  assists?: number | null;
  pass: number;
  completed: number;
  turnover: number;
  carry?: number;
  recovery?: number;
  interception: number;
  tackle: number;
  pickup: number;
  shot: number;
  on_target: number;
  shot_block: number;
  save: number;
};
type VideoStats = TeamActionStats & { video_players?: VideoTotals[] };
export const isVideoPreview = (points: MatchPoints | null) =>
  !!points && 'video_preview' in points && points.video_preview === true;
export const isPreliminary = (points: MatchPoints | null) => !!points && (!points.complete || isVideoPreview(points));

type CvPlayer = PublicAnalysis['players'][number];
export const periodMetrics = (
  p: Partial<Pick<CvPlayer, 'metrics' | 'period_metrics'>> | null,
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

const videoCount = (value?: number | null) => (value != null && Number.isInteger(value) && value >= 0 ? value : null);

// Нули из протокола допустимы только при полной разметке. У видео свои итоги за каждый период.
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
  const attack = stats && attackMetrics(stats).players;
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
    const entry = video.get(id);
    const replay = entry?.side === row.side ? entry : undefined;
    const finishes = stats?.source?.kind === 'cv_auto' ? replay : undefined;
    const videoGoals = goals == null ? videoCount(finishes?.goals) : null;
    const videoAssists = assists == null ? videoCount(finishes?.assists) : null;
    const pass = passes.get(id);
    const observed = attack?.get(id);
    const progress = observed?.side === row.side ? observed : undefined;
    const score = scores.get(id);
    const metrics = periodMetrics(row.videoAlias ?? row.cv, period);
    const position = stats?.positions?.find(
      (p) => p.player_id === id && p.observed_s > 0 && (!row.videoAlias || p.side === row.side),
    );
    const marksForPlayer = stats?.shots.filter((s) => s.player_id === id) ?? [];
    const onTarget = marksForPlayer.filter((s) => s.goal || s.on_target).length;
    const knownShots = marksForPlayer.length && marksForPlayer.every((s) => s.outcome !== 'unknown');
    return {
      row,
      marks: marksOf,
      fromVideo: { goals: videoGoals != null, assists: videoAssists != null },
      metrics,
      position,
      pass,
      values: {
        goals: goals ?? videoGoals,
        assists: assists ?? videoAssists,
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
        progressive: progress?.progressive,
        third: progress?.third,
        thirdAttempts: progress?.thirdAttempts,
        danger: progress?.danger,
        received: progress?.received,
        duels: action?.duels_won,
        duelAttempts: action?.duels_known,
        carries: replay?.carry,
        recoveries: action?.recoveries ?? replay?.recovery,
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

export function thirdPasses({ values: { third, thirdAttempts } }: PlayerStats) {
  if (third == null) return '—';
  return thirdAttempts ? `${third} из ${thirdAttempts}` : String(third);
}

export function finishSource(players: PlayerStats[]) {
  const source = (key: 'goals' | 'assists') => {
    const video = players.some((p) => p.fromVideo[key]);
    const protocol = players.some((p) => p.values[key] != null && !p.fromVideo[key]);
    if (video) return protocol ? 'из протокола и по видео' : 'по видео';
    return protocol ? 'из протокола' : null;
  };
  const goals = source('goals');
  const assists = source('assists');
  if (goals === assists) return goals && `Голы и ассисты ${goals}`;
  return [goals && `Голы ${goals}`, assists && `Ассисты ${assists}`].filter(Boolean).join(' · ');
}

export const ID_MOVEMENT_NOTE =
  'Для игроков с ID учтены только фрагменты, где удалось проследить их движение. Реальная дистанция может быть больше.';

export type ValueKey = keyof PlayerStats['values'];
export const columns: Record<StatGroup, ValueKey[]> = {
  summary: ['rating', 'goals', 'assists', 'shots', 'passes', 'recoveries', 'interceptions', 'saves', 'distance_m'],
  shots: ['shots', 'target'],
  passes: ['passes', 'accurate', 'accuracy', 'length', 'carries'],
  progression: ['progressive', 'third', 'danger', 'received'],
  defense: ['recoveries', 'interceptions', 'tackles', 'pickups', 'blocks', 'duels', 'duelAttempts', 'losses'],
  goalkeepers: ['saves', 'distribution', 'distributionAttempts'],
  movement: ['observed_s', 'distance_m', 'm_per_min', 'hsr_m', 'sprints', 'vmax_ms'],
};
export const labels: Record<ValueKey, string> = {
  ...ATTACK_LABELS,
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
  carries: 'Ведения',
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
