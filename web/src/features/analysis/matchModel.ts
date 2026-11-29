import type { AnalysisAssignment } from '../../api/domain';
import { type Candidate, decisionOf } from './candidates';
import { clash, type LookIndex, meanEmbed, meanLook } from './similar';

// Модель матча: логистическая регрессия «игрок против всех» на признаке SigLIP 2 и цвете фрагмента по решениям этого
// матча (общая стандартизация, L2 с C = 1, L-BFGS). Отрицательные примеры игрока — решения за других игроков и
// неразмеченные фрагменты, видные одновременно с его фрагментами: это точно другие люди, в том числе ещё не
// размеченные, поэтому их фрагменты не получают уверенной подсказки чужого имени. Многоклассовая модель выбирала
// одного из размеченных и, пока размечена часть игроков, отдавала до 74% подсказок не тем людям. Замер 29.11.2026
// (ВШЭ Ю и JWH в одном матче, ВШЭ Ю с РЕХАБом): все игроки размечены — подсказки у 44–80% фрагментов при точности
// 82–97%, как у прежней модели; размечены первые 5 фрагментов 3–5 игроков — верны 64–92% подсказок, было 24–80%
// (docs/superpowers/specs/2026-11-26-identity-queue-design.md).
export const MODEL_CONFIDENCE = 0.7;
const C = 1;
const MEMORY = 10;
const MAX_ITER = 100;
const TOL = 1e-5;

export type MatchModel = { classes: string[]; w: Float64Array[]; b: Float64Array; mu: Float64Array; sd: Float64Array };
// Пример: решение «игрок y» или неразмеченный фрагмент (y = null), который точно не игроки из not.
export type Sample = { x: Float64Array; y: string | null; not: string[] };

// Признак кандидата: средние SigLIP 2 и цвет его фрагментов; без любого из них — null.
export function candidateFeature(index: LookIndex, candidate: Candidate): Float64Array | null {
  const e = meanEmbed(index, candidate.trackIds);
  const l = meanLook(index, candidate.trackIds);
  if (!e || !l) return null;
  const x = new Float64Array(e.length + l.length);
  x.set(e);
  x.set(l, e.length);
  return x;
}

// Примеры для обучения: кандидаты команды с решением «игрок» среди данных игроков и неразмеченные кандидаты,
// видные одновременно с фрагментами кого-то из этих игроков (правило сервера, больше HANDOFF_S).
export function modelSamples(
  index: LookIndex,
  candidates: Candidate[],
  team: 'A' | 'B',
  playerIds: string[],
  assignments: AnalysisAssignment[],
): Sample[] {
  const own = new Map<string, number[]>();
  for (const a of assignments)
    if (a.player_id && playerIds.includes(a.player_id))
      own.set(a.player_id, [...(own.get(a.player_id) ?? []), a.track_id]);
  return candidates.flatMap((c): Sample[] => {
    if (c.team !== team) return [];
    const d = decisionOf(assignments, c.trackIds);
    if (d.kind === 'player') {
      const x = d.playerId && own.has(d.playerId) ? candidateFeature(index, c) : null;
      return x && d.playerId ? [{ x, y: d.playerId, not: [] }] : [];
    }
    if (d.kind !== 'none') return [];
    const not = [...own].filter(([, ids]) => clash(index, ids, c.trackIds)).map(([id]) => id);
    const x = not.length ? candidateFeature(index, c) : null;
    return x ? [{ x, y: null, not }] : [];
  });
}

const sigmoid = (s: number) => (s >= 0 ? 1 / (1 + Math.exp(-s)) : Math.exp(s) / (1 + Math.exp(s)));
const standardize = (model: MatchModel, x: Float64Array) => x.map((v, j) => (v - model.mu[j]) / model.sd[j]);

function score(model: MatchModel, c: number, z: Float64Array): number {
  let s = model.b[c];
  const row = model.w[c];
  for (let j = 0; j < z.length; j++) s += row[j] * z[j];
  return sigmoid(s);
}

const dot = (a: Float64Array, b: Float64Array) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};
const maxAbs = (a: Float64Array) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

// Один игрок против всех: средняя логистическая потеря с L2 (свободный член без штрафа), L-BFGS с памятью 10 и
// поиском шага по Армихо, как lbfgs в sklearn. Adam за 200 шагов не доводил свободный член до решения (у игрока
// примеров «да» в разы меньше, чем «нет»), и модель была переуверена. w0 — тёплый старт от прошлых весов.
function fitBinary(X: Float64Array[], t: number[], w0: Float64Array | null, b0: number) {
  const n = X.length;
  const d = X[0].length;
  const lambda = 1 / (C * n);
  const loss = (th: Float64Array, grad: Float64Array): number => {
    grad.fill(0);
    let f = 0;
    for (let i = 0; i < n; i++) {
      const xi = X[i];
      let z = th[d];
      for (let j = 0; j < d; j++) z += th[j] * xi[j];
      f += (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z))) - t[i] * z;
      const e = sigmoid(z) - t[i];
      for (let j = 0; j < d; j++) grad[j] += e * xi[j];
      grad[d] += e;
    }
    let r = 0;
    for (let j = 0; j < d; j++) {
      grad[j] = grad[j] / n + lambda * th[j];
      r += th[j] * th[j];
    }
    grad[d] /= n;
    return f / n + 0.5 * lambda * r;
  };
  const theta = new Float64Array(d + 1);
  if (w0) {
    theta.set(w0);
    theta[d] = b0;
  }
  let g = new Float64Array(d + 1);
  let f = loss(theta, g);
  const S: Float64Array[] = [];
  const Y: Float64Array[] = [];
  const rho: number[] = [];
  const alpha = new Float64Array(MEMORY);
  for (let it = 0; it < MAX_ITER && maxAbs(g) > TOL; it++) {
    // Направление: двухпроходная рекурсия L-BFGS; без памяти — градиент, нормированный по наибольшей компоненте.
    const dir = Float64Array.from(g);
    for (let k = S.length - 1; k >= 0; k--) {
      alpha[k] = rho[k] * dot(S[k], dir);
      for (let j = 0; j <= d; j++) dir[j] -= alpha[k] * Y[k][j];
    }
    const last = S.length - 1;
    const gamma = last >= 0 ? dot(S[last], Y[last]) / dot(Y[last], Y[last]) : 1 / Math.max(1, maxAbs(g));
    for (let j = 0; j <= d; j++) dir[j] *= gamma;
    for (let k = 0; k < S.length; k++) {
      const beta = rho[k] * dot(Y[k], dir);
      for (let j = 0; j <= d; j++) dir[j] += (alpha[k] - beta) * S[k][j];
    }
    const slope = -dot(g, dir);
    if (!(slope < 0)) break;
    const next = new Float64Array(d + 1);
    const gNext = new Float64Array(d + 1);
    let step = 1;
    let fNext = f;
    for (let ls = 0; ls < 40; ls++, step /= 2) {
      for (let j = 0; j <= d; j++) next[j] = theta[j] - step * dir[j];
      fNext = loss(next, gNext);
      if (fNext <= f + 1e-4 * step * slope) break;
    }
    if (!(fNext < f)) break;
    const s = next.map((v, j) => v - theta[j]);
    const y = gNext.map((v, j) => v - g[j]);
    const sy = dot(s, y);
    if (sy > 1e-12) {
      if (S.length === MEMORY) {
        S.shift();
        Y.shift();
        rho.shift();
      }
      S.push(s);
      Y.push(y);
      rho.push(1 / sy);
    }
    theta.set(next);
    g = gNext;
    f = fNext;
  }
  return { w: theta.slice(0, d), b: theta[d] };
}

// Обучение: по модели на игрока; игрок из prev — тёплый старт от его весов. Меньше двух игроков — модели нет.
export function trainModel(samples: Sample[], prev?: MatchModel | null): MatchModel | null {
  const classes = [...new Set(samples.flatMap((s) => (s.y ? [s.y] : [])))].sort();
  if (classes.length < 2) return null;
  const n = samples.length;
  const d = samples[0].x.length;
  const mu = new Float64Array(d);
  const sd = new Float64Array(d);
  for (const s of samples) for (let j = 0; j < d; j++) mu[j] += s.x[j] / n;
  for (const s of samples) for (let j = 0; j < d; j++) sd[j] += (s.x[j] - mu[j]) ** 2 / n;
  for (let j = 0; j < d; j++) sd[j] = sd[j] > 1e-12 ? Math.sqrt(sd[j]) : 1;
  const X = samples.map((s) => s.x.map((v, j) => (v - mu[j]) / sd[j]));
  const w: Float64Array[] = [];
  const b = new Float64Array(classes.length);
  classes.forEach((cls, c) => {
    const rows = samples.flatMap((s, i) => (s.y !== null || s.not.includes(cls) ? [i] : []));
    const at = prev && prev.w[0]?.length === d ? prev.classes.indexOf(cls) : -1;
    const fit = fitBinary(
      rows.map((i) => X[i]),
      rows.map((i) => (samples[i].y === cls ? 1 : 0)),
      at >= 0 && prev ? prev.w[at] : null,
      at >= 0 && prev ? prev.b[at] : 0,
    );
    w.push(fit.w);
    b[c] = fit.b;
  });
  return { classes, w, b, mu, sd };
}

// Лучший из доступных игроков и вероятность «это он» по его модели; никого нет — null.
export function predict(model: MatchModel, x: Float64Array, allowed: string[]): { playerId: string; p: number } | null {
  const z = standardize(model, x);
  let best: { playerId: string; p: number } | null = null;
  for (let i = 0; i < model.classes.length; i++) {
    if (!allowed.includes(model.classes[i])) continue;
    const p = score(model, i, z);
    if (!best || p > best.p) best = { playerId: model.classes[i], p };
  }
  return best;
}

// Вероятность «это он» для одного игрока (порядок «Похожие на …» в сетке).
export function probabilityOf(model: MatchModel, x: Float64Array, playerId: string): number {
  const i = model.classes.indexOf(playerId);
  return i < 0 ? 0 : score(model, i, standardize(model, x));
}
