import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import { type Candidate, candidatesOf, decisionOf, type GroupDecision } from './candidates';
import { applyClass } from './grid';
import { cosine, type Look, type LookIndex } from './similar';

// Группы похожих фрагментов обработчика (track-index: cluster, cluster_fit; analytics/track_clusters.py). Человек
// называет группу целиком, а не каждый фрагмент; группы короче CLUSTER_MIN_S и остатки разбирает «Сетка».
export const CLUSTER_MIN_S = 20;
const TYPICAL = 3;
const MIN_PAIR_SIMILARITY = 0.45;

type Track = AnalysisRun['tracks'][number];
export type Cluster = {
  id: number;
  team: 'A' | 'B';
  seconds: number;
  // Фрагменты по возрастанию сходства с группой — сомнительные первыми; кандидаты одиночные, не цепочки склейки.
  fragments: Candidate[];
  // До трёх самых типичных фрагментов для строки списка.
  typical: Candidate[];
};
export type Placeholder = { id: string; number: number; label: string };

const seconds = (t: Track) => t.intervals.reduce((s, [a, b]) => s + (b - a), 0);
const playable = (t: Track) => t.role === 'player' || t.role === 'goalkeeper';
const PLACEHOLDER = /·\s*игрок\s*(\d+)/;

export const hasClusters = (run: AnalysisRun) => run.tracks.some((t) => t.cluster != null);

export function clustersOf(run: AnalysisRun, team: 'A' | 'B'): Cluster[] {
  const byCluster = new Map<number, Track[]>();
  for (const t of run.tracks) {
    if (t.cluster == null || t.team !== team || !playable(t)) continue;
    byCluster.set(t.cluster, [...(byCluster.get(t.cluster) ?? []), t]);
  }
  const fit = new Map(run.tracks.map((t) => [t.track_id, t.cluster_fit ?? 0]));
  const out: Cluster[] = [];
  for (const [id, tracks] of byCluster) {
    const total = tracks.reduce((s, t) => s + seconds(t), 0);
    if (total < CLUSTER_MIN_S) continue;
    const singles = candidatesOf(
      run,
      tracks.map((t) => [t.track_id]),
    );
    const byFit = (a: Candidate, b: Candidate) =>
      (fit.get(a.trackIds[0]) ?? 0) - (fit.get(b.trackIds[0]) ?? 0) || a.trackIds[0] - b.trackIds[0];
    const fragments = [...singles].sort(byFit);
    out.push({ id, team, seconds: total, fragments, typical: [...fragments].reverse().slice(0, TYPICAL) });
  }
  return out.sort((a, b) => b.seconds - a.seconds || a.id - b.id);
}

// Сравниваем детали внутри команды: общий цвет формы больше не повышает сходство всех её игроков.
function teamFeatures(index: LookIndex, team: 'A' | 'B') {
  const features = new Map<number, Look>();
  let sum: Look | undefined;
  for (const [id, v] of index.embeds) {
    const t = index.tracks.get(id);
    if (!t || !playable(t) || t.team !== team || t.cluster == null || !v.length) continue;
    sum ??= new Float64Array(v.length);
    if (v.length !== sum.length) continue;
    features.set(id, v);
    for (let i = 0; i < v.length; i++) sum[i] += v[i];
  }
  if (!sum) return features;
  const mean = sum.map((x) => x / features.size);
  for (const [id, v] of features) {
    const centered = v.map((x, i) => x - mean[i]);
    const norm = Math.sqrt(cosine(centered, centered));
    if (norm > 1e-9)
      features.set(
        id,
        centered.map((x) => x / norm),
      );
    else features.delete(id);
  }
  return features;
}

// Полная связь внутри исходной группы. Близости к одному «среднему» игроку недостаточно:
// после объединения сходство с соседями равно минимуму по всем парам.
function splitByAppearance(fragments: Candidate[], features: Map<number, Look>) {
  const parts = fragments.map((f) => [f]);
  // Ограничиваем размер матрицы при импорте аномально больших групп.
  if (parts.length > 256) return parts;
  const vectors = fragments.map((f) => features.get(f.trackIds[0]));
  const scores = vectors.map((a, i) => Float64Array.from(vectors.map((b, j) => (i < j && a && b ? cosine(a, b) : -1))));
  while (true) {
    let left = -1,
      right = -1,
      best = MIN_PAIR_SIMILARITY;
    for (let i = 0; i < parts.length; i++) {
      if (!parts[i].length) continue;
      for (let j = i + 1; j < parts.length; j++) {
        if (parts[j].length && scores[i][j] >= best) {
          left = i;
          right = j;
          best = scores[i][j];
        }
      }
    }
    if (left < 0) break;
    parts[left].push(...parts[right]);
    parts[right] = [];
    for (let k = 0; k < parts.length; k++) {
      const row = scores[Math.min(left, k)];
      const col = Math.max(left, k);
      row[col] = Math.min(row[col], scores[Math.min(right, k)][Math.max(right, k)]);
    }
  }
  return parts.filter((part) => part.length);
}

export function strictClusters(original: Cluster[], index: LookIndex, team: 'A' | 'B'): Cluster[] {
  const features = teamFeatures(index, team);
  if (!features.size) return original;
  const refined: Cluster[] = [];
  for (const group of original) {
    const parts = splitByAppearance(group.fragments, features);
    if (parts.length < 2) {
      refined.push(group);
      continue;
    }
    for (const part of parts) {
      const duration = part.reduce((sum, c) => sum + c.seconds, 0);
      if (duration < CLUSTER_MIN_S) continue;
      const fragments = group.fragments.filter((f) => part.includes(f));
      // Локальные ключи подгрупп не пересекаются с номерами обработчика. В БД идут только решения по трекам.
      const id = -1 - Math.min(...fragments.map((c) => c.trackIds[0]));
      refined.push({ id, team, seconds: duration, fragments, typical: [...fragments].reverse().slice(0, TYPICAL) });
    }
  }
  return refined.sort((a, b) => b.seconds - a.seconds || a.id - b.id);
}

// Статус по фрагментам с решением: без решений — «не разобрана», иначе как decisionOf (игрок, исключена, смешанная).
export function clusterStatus(assignments: AnalysisAssignment[], cluster: Cluster): GroupDecision {
  const decided = cluster.fragments
    .map((c) => c.trackIds[0])
    .filter((id) => assignments.some((a) => a.track_id === id && (a.player_id || a.excluded_reason != null)));
  return decided.length ? decisionOf(assignments, decided) : { kind: 'none' };
}

// Одна подпись даёт подсказку для группы, но не закрывает остальные фрагменты.
export function clusterProgress(
  run: AnalysisRun,
  team: 'A' | 'B',
  clusters: Cluster[],
  assignments: AnalysisAssignment[],
) {
  const own = run.tracks.filter((t) => t.team === team && playable(t));
  const all = own.reduce((s, t) => s + seconds(t), 0);
  const named = new Set(assignments.filter((a) => a.player_id).map((a) => a.track_id));
  const done = new Set(assignments.filter((a) => a.player_id || a.excluded_reason?.trim()).map((a) => a.track_id));
  const assigned = own.filter((t) => named.has(t.track_id)).reduce((s, t) => s + seconds(t), 0);
  const grouped = clusters.reduce((n, c) => n + c.fragments.length, 0);
  const pending = new Map(clusters.map((c) => [c.id, c.fragments.filter((f) => !done.has(f.trackIds[0])).length]));
  return {
    tracks: own.map((t) => t.track_id),
    remaining: own.filter((t) => !done.has(t.track_id)).length,
    // Каждый короткий или лишённый признаков фрагмент остаётся отдельной задачей.
    cards: clusters.length + own.length - grouped,
    pending,
    decided: clusters.filter((c) => pending.get(c.id) === 0).length,
    total: clusters.length,
    share: all > 0 ? assigned / all : 0,
  };
}

// «Группа готова»: решение value (id игрока или 'exclude') — неотмеченным фрагментам без решения и, если у группы
// одно общее решение, фрагментам с ним (так группу переназначают). Решения смешанной группы и отмеченные «не он»
// не меняются. Фрагмент, видный вместе с другими фрагментами игрока, пропускается — правило «Сетки» (applyClass).
export function finishCluster(
  index: LookIndex,
  assignments: AnalysisAssignment[],
  cluster: Cluster,
  marked: ReadonlySet<number>,
  value: string,
): { next: AnalysisAssignment[]; skipped: number[]; blockedBy: Record<number, number> } {
  const status = clusterStatus(assignments, cluster);
  const previous = status.kind === 'player' ? `p:${status.playerId}` : status.kind === 'excluded' ? 'x' : null;
  const picked = cluster.fragments.filter((c) => {
    const id = c.trackIds[0];
    if (marked.has(id)) return false;
    const own = decisionOf(assignments, [id]);
    const key = own.kind === 'player' ? `p:${own.playerId}` : own.kind === 'excluded' ? 'x' : null;
    return key === null || key === previous;
  });
  const result = applyClass(index, assignments, picked, value);
  return {
    next: result.next,
    skipped: result.skipped.map(Number),
    blockedBy: Object.fromEntries(Object.entries(result.blockedBy).map(([k, v]) => [Number(k), v])),
  };
}

// Заглушки состава стороны («JWH · игрок 4») по номеру.
export function placeholders(run: AnalysisRun, side: string): Placeholder[] {
  return run.context.rosters
    .filter((p) => p.side === side)
    .flatMap((p) => {
      const match = PLACEHOLDER.exec(p.display_name);
      return match ? [{ id: p.player_id, number: Number(match[1]), label: p.display_name }] : [];
    })
    .sort((a, b) => a.number - b.number || a.label.localeCompare(b.label, 'ru'));
}

// «Новый игрок»: первая по номеру заглушка без решений в разметке и без отметки «не участвовал»; нет — null.
export function nextPlaceholder(
  run: AnalysisRun,
  side: string,
  assignments: AnalysisAssignment[],
  absent: string[],
): string | null {
  const used = new Set(assignments.map((a) => a.player_id).filter(Boolean));
  return placeholders(run, side).find((p) => !used.has(p.id) && !absent.includes(p.id))?.id ?? null;
}
