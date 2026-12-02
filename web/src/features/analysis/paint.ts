import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import type { components } from '../../api/types';
import { HANDOFF_S, intervalsClash } from './candidates';

export { HANDOFF_S };

// Раскраска кадров: человек красит кадры трека кистями, кабинет превращает цвета в разрезы и метки частей
// (команда сервера track-paint). Кисть — игрок (UUID), «другой игрок соперника» или «не игрок или дубль».
export const OPPONENT = 'opponent';
export const EXCLUDE = 'exclude';
/** Кисть «Снять»: кадр без решения. */
export const CLEAR = 'clear';
export const EXCLUDE_REASON = 'Не игрок матча';
export const DUPLICATE_REASON = 'Дублирующая рамка';
/** Смен цвета на треке за раз (schemas.MAX_PAINT_CUTS). */
export const MAX_PAINT_CUTS = 20;

export type PaintFrame = { trackId: number; at: number; image: string };
/** Кисть каждого кадра по ключу frameKey; нет ключа — кадр не закрашен. */
export type PaintLabels = Record<string, string>;
export type PaintedTrack = components['schemas']['PaintedTrack'];
type PartLabel = components['schemas']['PartLabel'];
type Track = AnalysisRun['tracks'][number];
export type PlanPart = { from: number; until: number; brush: string | null };
export type TrackPlan = { trackId: number; cuts: number[]; parts: PlanPart[] };

export const frameKey = (frame: { trackId: number; at: number }) => `${frame.trackId}:${frame.at}`;
/** Кисть кадра; не закрашен или снят — null. */
export const brushAt = (labels: PaintLabels, frame: { trackId: number; at: number }) => {
  const value = labels[frameKey(frame)];
  return value && value !== CLEAR ? value : null;
};
const ms = (s: number) => Math.round(s * 1000) / 1000;

/** Время видео «м:сс,д» под кадром. */
export function tenths(seconds: number) {
  const d = Math.round(seconds * 10);
  return `${Math.floor(d / 600)}:${String(Math.floor((d % 600) / 10)).padStart(2, '0')},${d % 10}`;
}

/** Решение трека как кисть: игрок, «не игрок» или null (не закрашен). */
export function brushOf(assignments: AnalysisAssignment[], trackId: number): string | null {
  const a = assignments.find((item) => item.track_id === trackId);
  return a?.player_id ? a.player_id : a?.excluded_reason != null ? EXCLUDE : null;
}

/** Кадры заранее закрашены текущими решениями треков. */
export function initialLabels(frames: PaintFrame[], assignments: AnalysisAssignment[]): PaintLabels {
  const out: PaintLabels = {};
  for (const frame of frames) {
    const brush = brushOf(assignments, frame.trackId);
    if (brush) out[frameKey(frame)] = brush;
  }
  return out;
}

/** Части трека по раскраске: соседние кадры одного цвета — одна часть, граница посередине между кадрами. */
export function trackPlan(track: Track, frames: PaintFrame[], labels: PaintLabels): TrackPlan {
  const start = track.intervals[0][0];
  const end = track.intervals[track.intervals.length - 1][1];
  const own = frames.filter((f) => f.trackId === track.track_id).sort((a, b) => a.at - b.at);
  const parts: PlanPart[] = [];
  const cuts: number[] = [];
  own.forEach((frame, i) => {
    const brush = brushAt(labels, frame);
    const last = parts[parts.length - 1];
    if (last && last.brush === brush) return;
    if (last) {
      const cut = ms((own[i - 1].at + frame.at) / 2);
      // Граница вне трека (кадры на самом краю) — часть слишком короткая для разреза: цвет кадра теряется.
      if (!(cut > start && cut < end)) return;
      last.until = cut;
      cuts.push(cut);
    }
    parts.push({ from: last ? last.until : start, until: end, brush });
  });
  if (!parts.length) parts.push({ from: start, until: end, brush: null });
  return { trackId: track.track_id, cuts, parts };
}

/** Короткое имя игрока для кистей и кадров: «№31 Бочарников»; полное — в подсказке. */
export function shortName(run: AnalysisRun, playerId: string) {
  const p = run.context.rosters.find((x) => x.player_id === playerId);
  if (!p) return 'игрок не в составе';
  const name = p.display_name.includes('·') ? p.display_name : p.display_name.split(' ')[0];
  return `${p.shirt_number ? `№${p.shirt_number} ` : ''}${name}`;
}

/** Самый длинный общий отрезок двух наборов отрезков. */
export function overlapOf(a: number[][], b: number[][]): [number, number] | null {
  let best: [number, number] | null = null;
  for (const [s1, e1] of a)
    for (const [s2, e2] of b) {
      const span: [number, number] = [Math.max(s1, s2), Math.min(e1, e2)];
      if (span[1] - span[0] > (best ? best[1] - best[0] : 0)) best = span;
    }
  return best;
}

/** Отрезки наблюдения части трека. */
export function partIntervals(track: Track, part: { from: number; until: number }): number[][] {
  return track.intervals.map(([a, b]) => [Math.max(a, part.from), Math.min(b, part.until)]).filter(([a, b]) => b > a);
}

export type PaintContext = {
  run: AnalysisRun;
  assignments: AnalysisAssignment[];
  sideMap: AnalysisRun['side_map'];
  /** Команда раскраски: «другой игрок соперника» — игрок другой команды. */
  team: 'A' | 'B';
  excludeReason?: string;
};

/** Сторона, которой отдаёт часть кисть: игрок — его сторона, «соперник» — сторона другой команды. */
function sideOf(ctx: PaintContext, brush: string | null): 'home' | 'away' | null {
  if (brush === OPPONENT) return ctx.sideMap[ctx.team === 'A' ? 'B' : 'A'];
  if (!brush || brush === EXCLUDE) return null;
  return (ctx.run.context.rosters.find((p) => p.player_id === brush)?.side as 'home' | 'away' | undefined) ?? null;
}

function partLabel(ctx: PaintContext, brush: string | null): PartLabel {
  if (brush === OPPONENT) return { side: sideOf(ctx, brush) };
  if (brush === EXCLUDE) return { excluded_reason: ctx.excludeReason ?? EXCLUDE_REASON };
  return brush ? { player_id: brush } : {};
}

function decision(a: AnalysisAssignment | undefined) {
  return a?.player_id ? a.player_id : a?.excluded_reason != null ? EXCLUDE : '';
}

export type Clash = { trackId: number; playerId: string; otherTrackId: number; span: [number, number]; fresh: boolean };

export type PaintResult = {
  plans: TrackPlan[];
  /** Решения версии, если раскраска не режет, не меняет команду и не рвёт склейку; иначе null. */
  assignments: AnalysisAssignment[] | null;
  /** Команда сервера, если нужна. */
  command: PaintedTrack[] | null;
  /** Почему сохранить нельзя, кроме пересечений (смен цвета больше предела). */
  problems: string[];
  /** Игрок части одновременно с его треком вне раскраски; fresh — назначен раскраской (сохранить нельзя),
   * иначе пересечение было и до неё. */
  clashes: Clash[];
  /** Ничего не меняется. */
  unchanged: boolean;
};

/** Итог раскраски: части, решения черновика или команда сервера и препятствия к сохранению. */
export function paintResult(ctx: PaintContext, trackIds: number[], frames: PaintFrame[], labels: PaintLabels) {
  const byId = new Map(ctx.run.tracks.map((t) => [t.track_id, t]));
  const tracks = trackIds.flatMap((id) => byId.get(id) ?? []);
  const plans = tracks.map((track) => trackPlan(track, frames, labels));
  const problems: string[] = [];
  for (const plan of plans)
    if (plan.cuts.length > MAX_PAINT_CUTS)
      problems.push(
        `Трек ${plan.trackId}: смен цвета ${plan.cuts.length}, за раз можно ${MAX_PAINT_CUTS}. Закрасьте одиночные кадры как соседние.`,
      );
  const painted = new Set(trackIds);
  const rest = ctx.assignments.filter((a) => !painted.has(a.track_id));
  const single = (plan: TrackPlan) => plan.parts.length === 1;
  // Целые треки: решения черновика. Другая сторона без разреза — смена команды трека (только командой сервера).
  const teamChange = plans.some((plan) => {
    if (!single(plan)) return false;
    const side = sideOf(ctx, plan.parts[0].brush);
    const track = byId.get(plan.trackId);
    return !!side && !!track?.team && ctx.sideMap[track.team as 'A' | 'B'] !== side;
  });
  const whole = plans.flatMap((plan): AnalysisAssignment[] => {
    if (!single(plan)) return [];
    const brush = plan.parts[0].brush;
    if (brush === EXCLUDE) {
      const old = ctx.assignments.find((a) => a.track_id === plan.trackId);
      const reason = old?.excluded_reason ?? ctx.excludeReason ?? EXCLUDE_REASON;
      return [{ track_id: plan.trackId, excluded_reason: reason }];
    }
    return brush && brush !== OPPONENT ? [{ track_id: plan.trackId, player_id: brush }] : [];
  });
  const draft = [...rest, ...whole];
  const decided = new Map(draft.map((a) => [a.track_id, decision(a)]));
  const breaks = (ctx.run.groups ?? []).some((group) =>
    group
      .slice(1)
      .some(
        (b, i) => (painted.has(group[i]) || painted.has(b)) && (decided.get(group[i]) ?? '') !== (decided.get(b) ?? ''),
      ),
  );
  const cut = plans.some((plan) => !single(plan));
  // Игрок части одновременно с его треком вне раскраски. Новое назначение сервер не примет; пересечение, которое
  // было до раскраски (у трека тот же игрок), сохранить не мешает — его можно разобрать, показав тот трек рядом.
  const clashes: Clash[] = [];
  for (const plan of plans) {
    const track = byId.get(plan.trackId);
    const before = brushOf(ctx.assignments, plan.trackId);
    for (const part of track ? plan.parts : []) {
      if (!track || !part.brush || part.brush === EXCLUDE || part.brush === OPPONENT) continue;
      const mine = partIntervals(track, part);
      for (const a of ctx.assignments) {
        const other = byId.get(a.track_id);
        if (a.player_id !== part.brush || painted.has(a.track_id) || !other) continue;
        if (!intervalsClash(mine, other.intervals)) continue;
        if (clashes.some((c) => c.trackId === plan.trackId && c.otherTrackId === a.track_id)) continue;
        const span = overlapOf(mine, other.intervals) ?? [0, 0];
        clashes.push({
          trackId: plan.trackId,
          playerId: part.brush,
          otherTrackId: a.track_id,
          span,
          fresh: before !== part.brush,
        });
      }
    }
  }
  const unchanged =
    !cut && !teamChange && JSON.stringify(sortAssignments(draft)) === JSON.stringify(sortAssignments(ctx.assignments));
  const command =
    cut || teamChange || breaks
      ? plans.map((plan) => ({
          track_id: plan.trackId,
          cuts: plan.cuts,
          parts: plan.parts.map((part) => partLabel(ctx, part.brush)),
        }))
      : null;
  return { plans, assignments: command ? null : draft, command, problems, clashes, unchanged } satisfies PaintResult;
}

function sortAssignments(items: AnalysisAssignment[]) {
  return items
    .map((a) => [a.track_id, a.player_id ?? null, a.excluded_reason ?? null] as const)
    .sort((a, b) => a[0] - b[0]);
}

/** Пересечение одного игрока в разных треках раскраски после сохранения (вкладка «Конфликты»), секунды. */
export function remainingOverlap(run: AnalysisRun, plans: TrackPlan[]): number {
  const byId = new Map(run.tracks.map((t) => [t.track_id, t]));
  const spans = plans.flatMap((plan) => {
    const track = byId.get(plan.trackId);
    return plan.parts.flatMap((part) =>
      track && part.brush && part.brush !== EXCLUDE && part.brush !== OPPONENT
        ? [{ trackId: plan.trackId, brush: part.brush, spans: partIntervals(track, part) }]
        : [],
    );
  });
  let worst = 0;
  for (let i = 0; i < spans.length; i++)
    for (const other of spans.slice(i + 1)) {
      if (other.trackId === spans[i].trackId || other.brush !== spans[i].brush) continue;
      for (const [a, b] of spans[i].spans)
        for (const [x, y] of other.spans) worst = Math.max(worst, Math.min(b, y) - Math.max(a, x));
    }
  return worst;
}
