import { useEffect, useState } from 'react';
import { api } from '../../api/client';
import type { components } from '../../api/types';
import type { PaintFrame } from './paint';

type Frames = components['schemas']['PaintFrames'];
// Кадры трека в версии не меняются (у частей разреза новые номера): кэш по версии и треку. Кадр ~15 КБ, трек до
// 96 кадров — держим последние 24 трека, чтобы ← → в очереди открывались сразу.
const CACHE_LIMIT = 24;
const cache = new Map<string, Promise<Frames | null>>();
/** Кадров на всю цепочку склейки — не больше нескольких сотен: длинная цепочка получает меньше кадров на трек. */
export const frameLimit = (tracks: number) => Math.max(24, Math.min(96, Math.round(288 / Math.max(1, tracks))));

function load(runId: string, matchId: string, trackId: number, limit: number) {
  const key = `${runId}:${trackId}:${limit}`;
  let found = cache.get(key);
  if (!found) {
    found = api<Frames | null>(
      `/matches/${matchId}/analysis/runs/${runId}/track-paint-frames/${trackId}?limit=${limit}`,
    );
    found.catch(() => cache.delete(key));
    cache.set(key, found);
    while (cache.size > CACHE_LIMIT) cache.delete(cache.keys().next().value as string);
  }
  return found;
}

/** Заранее загрузить кадры следующего фрагмента очереди. */
export function prefetchPaintFrames(run: { id: string; match_id: string }, trackIds: number[]) {
  const limit = frameLimit(trackIds.length);
  for (const id of trackIds) void load(run.id, run.match_id, id, limit).catch(() => {});
}

export type PaintFramesState = {
  /** undefined — грузятся. */
  frames?: PaintFrame[];
  /** Треки без кадров: нет записи или рамок трека. */
  missing: number[];
  error?: unknown;
  retry: () => void;
};

export function usePaintFrames(run: { id: string; match_id: string }, trackIds: number[]): PaintFramesState {
  const ids = trackIds.join(',');
  const [state, setState] = useState<{ key: string; frames?: PaintFrame[]; missing: number[]; error?: unknown }>({
    key: '',
    missing: [],
  });
  const [attempt, setAttempt] = useState(0);
  const key = `${run.id}:${ids}:${attempt}`;
  useEffect(() => {
    let live = true;
    const list = ids ? ids.split(',').map(Number) : [];
    const limit = frameLimit(list.length);
    // По одному треку: запись читается последовательно, параллельные запросы только мешают друг другу.
    (async () => {
      const frames: PaintFrame[] = [];
      const missing: number[] = [];
      for (const id of list) {
        const page = await load(run.id, run.match_id, id, limit);
        if (!page?.frames.length) missing.push(id);
        else frames.push(...page.frames.map((f) => ({ trackId: id, at: f.at_s, image: f.image })));
      }
      // Треки цепочки идут по порядку склейки (он же по времени), кадры трека — по времени: стык виден один раз.
      return { frames, missing };
    })().then(
      (done) => live && setState({ key, ...done }),
      (error) => live && setState({ key, missing: [], error }),
    );
    return () => {
      live = false;
    };
  }, [run.id, run.match_id, ids, key]);
  const current = state.key === key ? state : { missing: [] };
  return { ...current, retry: () => setAttempt((n) => n + 1) };
}
