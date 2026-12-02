import type { AnalysisAssignment } from '../../api/domain';
import { type Candidate, decisionOf } from './candidates';
import { candidateFeature, type MatchModel, probabilityOf, type Sample, trainModel } from './matchModel';
import { clash, type LookIndex } from './similar';

// Подозрительные подписи: модель матча (SigLIP 2 + цвет, «игрок против всех», как у подсказок) оценивает каждый
// размеченный фрагмент, не видев его при обучении — 5 частей, фрагмент попадает в часть по ключу (порядок стабилен).
// Очередь — фрагменты по отрыву «самый похожий другой игрок своей команды минус подписанный»: первые 20 на команду
// и все, где другой игрок вероятнее. Замер на версиях ВШЭ Ю до исправлений 1.12 (исправленные пользователем
// фрагменты — 11–12% JWH и 3% «Мархура»): среди первых 20 исправленных 8 и 9 (JWH) и 5 («Мархур»), случайно — 2 и 0,6;
// AUC отрыва 0,66–0,77. У пакетов без признака SigLIP (РЕХАБ, 23.11) очереди нет.
export const FOLDS = 5;
export const QUEUE_PER_TEAM = 20;

export type Suspect = {
  key: string;
  trackIds: number[];
  team: 'A' | 'B';
  playerId: string;
  rivalId: string;
  pPlayer: number;
  pRival: number;
  /** Насколько другой игрок вероятнее подписанного. */
  margin: number;
};

type Keyed = Sample & { key: string | null };

/** Часть перекрёстной проверки по ключу кандидата: одна и та же при каждом пересчёте. */
export function foldOf(key: string): number {
  let h = 0;
  for (let i = 0; i < key.length; i++) h = (h * 31 + key.charCodeAt(i)) >>> 0;
  return h % FOLDS;
}

/** Примеры модели матча, как modelSamples, с ключом размеченного кандидата (у неразмеченных — null). */
export function keyedSamples(
  index: LookIndex,
  candidates: Candidate[],
  team: 'A' | 'B',
  playerIds: string[],
  assignments: AnalysisAssignment[],
): Keyed[] {
  const own = new Map<string, number[]>();
  for (const a of assignments)
    if (a.player_id && playerIds.includes(a.player_id))
      own.set(a.player_id, [...(own.get(a.player_id) ?? []), a.track_id]);
  return candidates.flatMap((c): Keyed[] => {
    if (c.team !== team) return [];
    const d = decisionOf(assignments, c.trackIds);
    if (d.kind === 'player') {
      const x = d.playerId && own.has(d.playerId) ? candidateFeature(index, c) : null;
      return x && d.playerId ? [{ x, y: d.playerId, not: [], key: c.key }] : [];
    }
    if (d.kind !== 'none') return [];
    const not = [...own].filter(([, ids]) => clash(index, ids, c.trackIds)).map(([id]) => id);
    const x = not.length ? candidateFeature(index, c) : null;
    return x ? [{ x, y: null, not, key: null }] : [];
  });
}

export type Trainer = (samples: Sample[], prev: MatchModel | null) => Promise<MatchModel | null>;
const strip = (s: Keyed): Sample => ({ x: s.x, y: s.y, not: s.not });

/** Размеченные фрагменты команды с отрывом, по убыванию отрыва. onProgress — сколько частей обучено. */
export async function scoreFragments(
  index: LookIndex,
  candidates: Candidate[],
  team: 'A' | 'B',
  playerIds: string[],
  assignments: AnalysisAssignment[],
  train: Trainer = async (samples, prev) => trainModel(samples, prev),
  onProgress?: (done: number) => void,
): Promise<Suspect[]> {
  const samples = keyedSamples(index, candidates, team, playerIds, assignments);
  // Полная модель — тёплый старт для частей: обучение части сходится в разы быстрее.
  const full = await train(samples.map(strip), null);
  if (!full) return [];
  const byKey = new Map(candidates.map((c) => [c.key, c]));
  const out: Suspect[] = [];
  for (let fold = 0; fold < FOLDS; fold++) {
    const held = samples.filter((s) => s.key && foldOf(s.key) === fold);
    if (held.length) {
      const model = await train(samples.filter((s) => !(s.key && foldOf(s.key) === fold)).map(strip), full);
      for (const s of model ? held : []) {
        if (!model || !s.y || !model.classes.includes(s.y)) continue;
        const pPlayer = probabilityOf(model, s.x, s.y);
        let rival: { id: string; p: number } | null = null;
        for (const id of model.classes) {
          if (id === s.y || !playerIds.includes(id)) continue;
          const p = probabilityOf(model, s.x, id);
          if (!rival || p > rival.p) rival = { id, p };
        }
        const c = byKey.get(s.key as string);
        if (rival && c)
          out.push({
            key: c.key,
            trackIds: c.trackIds,
            team,
            playerId: s.y,
            rivalId: rival.id,
            pPlayer,
            pRival: rival.p,
            margin: rival.p - pPlayer,
          });
      }
    }
    onProgress?.(fold + 1);
  }
  return out.sort((a, b) => b.margin - a.margin);
}

/** Очередь проверки: первые QUEUE_PER_TEAM по отрыву и все, где другой игрок вероятнее подписанного. */
export function suspectQueue(scored: Suspect[], size = QUEUE_PER_TEAM): Suspect[] {
  return scored.filter((s, i) => s.margin > 0 || i < size);
}
