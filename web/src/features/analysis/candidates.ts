import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import type { IdentitySuggestion } from './understandingTypes';

// Кандидат-игрок — цепочка треков одного человека из склейки (run.groups) или одиночный трек.
// Назначение кандидата раскладывается на его треки: сервер по-прежнему хранит решения по трекам.
export type Candidate = {
  key: string;
  team: 'A' | 'B';
  trackIds: number[];
  seconds: number;
  span: [number, number];
  goalkeeper: boolean;
};
export type GroupDecision = { kind: 'none' | 'player' | 'excluded' | 'mixed'; playerId?: string };
type Track = AnalysisRun['tracks'][number];

// Перекрытие фрагментов одного игрока при передаче между треками — до 3 с (IDENTITY_HANDOFF_S на сервере).
export const HANDOFF_S = 3;
export const SHORT_S = 10;
// Время записи «м:сс» для подписей кандидатов.
export const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

export const trackTopology = (run: AnalysisRun) =>
  JSON.stringify([run.groups ?? [], run.tracks.map((track) => track.track_id)]);

const playable = (t: Track) => !!t.team && (t.role === 'player' || t.role === 'goalkeeper');
const seconds = (t: Track) => t.intervals.reduce((s, [a, b]) => s + (b - a), 0);

export function baseGroups(run: AnalysisRun): number[][] {
  const known = new Set(run.tracks.filter(playable).map((t) => t.track_id));
  const groups = (run.groups ?? []).map((g) => g.filter((id) => known.has(id))).filter((g) => g.length > 0);
  const grouped = new Set(groups.flat());
  return [...groups, ...[...known].filter((id) => !grouped.has(id)).map((id) => [id])];
}

// Плитки «Сетки»: цепочка, фрагменты которой получили разные решения (например, в «Группах», где решение — на
// фрагмент), распадается на одиночные фрагменты, чтобы неразобранные оставались среди неназначенных.
export function gridGroups(run: AnalysisRun, assignments: AnalysisAssignment[]): number[][] {
  return baseGroups(run).flatMap((ids) =>
    ids.length > 1 && decisionOf(assignments, ids).kind === 'mixed' ? ids.map((id) => [id]) : [ids],
  );
}

export function candidatesOf(run: AnalysisRun, groups: number[][]): Candidate[] {
  const byId = new Map(run.tracks.map((t) => [t.track_id, t]));
  return groups
    .map((ids) => {
      const tracks = ids.map((id) => byId.get(id)!).filter(Boolean);
      const total = tracks.reduce((s, t) => s + seconds(t), 0);
      const keeper = tracks.filter((t) => t.role === 'goalkeeper').reduce((s, t) => s + seconds(t), 0);
      const starts = tracks.flatMap((t) => t.intervals.map((i) => i[0])),
        ends = tracks.flatMap((t) => t.intervals.map((i) => i[1]));
      return {
        key: ids.join('-'),
        team: tracks[0].team as 'A' | 'B',
        trackIds: ids,
        seconds: total,
        span: [Math.min(...starts), Math.max(...ends)] as [number, number],
        goalkeeper: keeper > total / 2,
      };
    })
    .sort((a, b) => b.seconds - a.seconds);
}

// Сверяем длительность общей части: короткий трек может целиком лежать внутри более длинного.
export function intervalsClash(a: number[][], b: number[][]): boolean {
  return a.some(([s1, e1]) => b.some(([s2, e2]) => Math.min(e1, e2) > Math.max(s1, s2) + HANDOFF_S));
}

export function overlaps(run: AnalysisRun, a: number[], b: number[]): boolean {
  const spans = (ids: number[]) => run.tracks.filter((t) => ids.includes(t.track_id)).flatMap((t) => t.intervals);
  return intervalsClash(spans(a), spans(b));
}

// Конфликты черновика: у одного игрока фрагменты, видные одновременно (сервер такую версию не подтвердит).
// drop — более короткий фрагмент пары.
export function identityConflicts(
  run: AnalysisRun,
  assignments: AnalysisAssignment[],
): { playerId: string; keep: number; drop: number }[] {
  const byId = new Map(run.tracks.map((t) => [t.track_id, t]));
  const length = (id: number) => byId.get(id)?.intervals.reduce((s, [a, b]) => s + b - a, 0) ?? 0;
  const players = new Map<string, number[]>();
  for (const a of assignments)
    if (a.player_id) players.set(a.player_id, [...(players.get(a.player_id) ?? []), a.track_id]);
  const out: { playerId: string; keep: number; drop: number }[] = [];
  for (const [playerId, ids] of players)
    for (let i = 0; i < ids.length; i++)
      for (const y of ids.slice(i + 1)) {
        const x = ids[i];
        if (!intervalsClash(byId.get(x)?.intervals ?? [], byId.get(y)?.intervals ?? [])) continue;
        const [keep, drop] = length(x) >= length(y) ? [x, y] : [y, x];
        out.push({ playerId, keep, drop });
      }
  return out;
}

// Назначения, которые сервер не примет (analysis/assignments.set_assignments): игрок не из состава задания,
// отмечен как не участвовавший, трек не игрока или вратаря, игрок другой стороны. Номера фрагментов.
export function rejectedAssignments(
  run: AnalysisRun,
  sideMap: AnalysisRun['side_map'],
  absent: string[],
  assignments: AnalysisAssignment[],
): number[] {
  const roster = new Map(run.context.rosters.map((p) => [p.player_id, p]));
  const tracks = new Map(run.tracks.map((t) => [t.track_id, t]));
  return assignments.flatMap((a) => {
    const track = tracks.get(a.track_id);
    if (!track) return [a.track_id];
    if (!a.player_id) return [];
    const player = roster.get(a.player_id);
    const ok =
      !!player &&
      !absent.includes(a.player_id) &&
      (track.role === 'player' || track.role === 'goalkeeper') &&
      (!track.team || player.side === sideMap[track.team as 'A' | 'B']);
    return ok ? [] : [a.track_id];
  });
}

// Снимает с игроков более короткие фрагменты конфликтных пар, пока конфликтов не останется.
export function dropConflicts(run: AnalysisRun, assignments: AnalysisAssignment[]): AnalysisAssignment[] {
  let next = assignments;
  for (let found = identityConflicts(run, next); found.length; found = identityConflicts(run, next)) {
    const drop = found[0].drop;
    next = next.filter((a) => a.track_id !== drop);
  }
  return next;
}

export function decisionOf(assignments: AnalysisAssignment[], ids: number[]): GroupDecision {
  const values = ids.map((id) => assignments.find((a) => a.track_id === id));
  const key = (a: AnalysisAssignment | undefined) =>
    a?.player_id ? `p:${a.player_id}` : a?.excluded_reason != null ? 'x' : '';
  const keys = new Set(values.map(key));
  if (keys.size > 1) return { kind: 'mixed' };
  const only = values[0];
  return only?.player_id
    ? { kind: 'player', playerId: only.player_id }
    : only?.excluded_reason != null
      ? { kind: 'excluded' }
      : { kind: 'none' };
}

// Назначение кандидата: всем его трекам — один игрок, исключение или «не назначен».
export function assignGroup(assignments: AnalysisAssignment[], ids: number[], value: string): AnalysisAssignment[] {
  const rest = assignments.filter((a) => !ids.includes(a.track_id));
  if (!value) return rest;
  return [
    ...rest,
    ...ids.map((track_id) =>
      value === 'exclude' ? { track_id, excluded_reason: 'Не игрок матча' } : { track_id, player_id: value },
    ),
  ];
}

// Номер, прочитанный хоть на одном фрагменте, относится ко всему кандидату — если подсказки не спорят.
export function suggestionOf(ids: number[], suggestions: IdentitySuggestion[]): IdentitySuggestion | null {
  const found = suggestions.filter((s) => ids.includes(s.track_id) && s.player_id && s.status !== 'conflict');
  const players = new Set(found.map((s) => s.player_id));
  return players.size === 1 ? found[0] : null;
}

// Один игрок у двух кандидатов, которые видны одновременно, — сервер не подтвердит такую версию.
export function clashes(
  run: AnalysisRun,
  candidates: Candidate[],
  assignments: AnalysisAssignment[],
): Map<string, string> {
  const out = new Map<string, string>();
  const assigned = candidates
    .map((c) => ({ c, d: decisionOf(assignments, c.trackIds) }))
    .filter((x) => x.d.kind === 'player');
  for (const x of assigned)
    for (const y of assigned)
      if (x.c.key < y.c.key && x.d.playerId === y.d.playerId && overlaps(run, x.c.trackIds, y.c.trackIds)) {
        out.set(x.c.key, y.c.key);
        out.set(y.c.key, x.c.key);
      }
  return out;
}
