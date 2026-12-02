import { describe, expect, it } from 'vitest';
import type { AnalysisRun } from '../../api/domain';
import { smallRun } from './identityFixtures';
import {
  CLEAR,
  EXCLUDE,
  frameKey,
  initialLabels,
  OPPONENT,
  type PaintFrame,
  type PaintLabels,
  paintResult,
  remainingOverlap,
  tenths,
  trackPlan,
} from './paint';

const run = smallRun as unknown as AnalysisRun;
// Кадры трека 1 (0–40 с) каждые 5 с: 0, 5, …, 40.
const frames = (trackId: number, from: number, to: number, step = 5): PaintFrame[] =>
  Array.from({ length: Math.floor((to - from) / step) + 1 }, (_, i) => ({ trackId, at: from + i * step, image: '' }));
const paintAll = (fs: PaintFrame[], brush: (f: PaintFrame) => string | null): PaintLabels =>
  Object.fromEntries(fs.flatMap((f) => (brush(f) ? [[frameKey(f), brush(f) as string]] : [])));
const ctx = (assignments = run.assignments) => ({ run, assignments, sideMap: run.side_map, team: 'A' as const });

describe('раскраска кадров', () => {
  it('пишет время видео с десятыми', () => {
    expect(tenths(842.04)).toBe('14:02,0');
    expect(tenths(59.96)).toBe('1:00,0');
  });

  it('закрашивает кадры текущим решением трека', () => {
    const fs = [...frames(1, 0, 10), ...frames(2, 50, 55)];
    const labels = initialLabels(fs, [
      { track_id: 1, player_id: 'p1' },
      { track_id: 2, excluded_reason: 'Не игрок матча' },
    ]);
    expect(labels).toEqual({ '1:0': 'p1', '1:5': 'p1', '1:10': 'p1', '2:50': EXCLUDE, '2:55': EXCLUDE });
  });

  it('режет посередине между кадрами разного цвета', () => {
    const fs = frames(1, 0, 40);
    const labels = paintAll(fs, (f) => (f.at < 15 ? 'p1' : f.at < 25 ? OPPONENT : f.at < 35 ? EXCLUDE : null));
    const plan = trackPlan(run.tracks[0], fs, labels);
    expect(plan.cuts).toEqual([12.5, 22.5, 32.5]);
    expect(plan.parts.map((p) => [p.from, p.until, p.brush])).toEqual([
      [0, 12.5, 'p1'],
      [12.5, 22.5, OPPONENT],
      [22.5, 32.5, EXCLUDE],
      [32.5, 40, null],
    ]);
  });

  it('целый трек своей команды — решение черновика без команды сервера', () => {
    const fs = frames(1, 0, 40);
    const result = paintResult(
      ctx(),
      [1],
      fs,
      paintAll(fs, () => 'p2'),
    );
    expect(result.command).toBeNull();
    expect(result.assignments).toEqual([{ track_id: 1, player_id: 'p2' }]);
    expect(result.unchanged).toBe(false);
  });

  it('разрез и другая команда целиком идут командой сервера', () => {
    const fs = frames(1, 0, 40);
    const cut = paintResult(
      ctx(),
      [1],
      fs,
      paintAll(fs, (f) => (f.at < 20 ? 'p1' : OPPONENT)),
    );
    expect(cut.assignments).toBeNull();
    expect(cut.command).toEqual([{ track_id: 1, cuts: [17.5], parts: [{ player_id: 'p1' }, { side: 'away' }] }]);
    const away = paintResult(
      ctx(),
      [1],
      fs,
      paintAll(fs, () => 'p9'),
    );
    expect(away.command).toEqual([{ track_id: 1, cuts: [], parts: [{ player_id: 'p9' }] }]);
    const excluded = paintResult(
      { ...ctx(), excludeReason: 'Дублирующая рамка' },
      [1],
      fs,
      paintAll(fs, () => EXCLUDE),
    );
    expect(excluded.assignments).toEqual([{ track_id: 1, excluded_reason: 'Дублирующая рамка' }]);
  });

  it('разные люди в цепочке склейки рвут её — нужна команда сервера', () => {
    const chain = { ...run, groups: [[1, 2]] } as AnalysisRun;
    const fs = [...frames(1, 0, 40), ...frames(2, 50, 90)];
    const same = paintResult(
      { ...ctx(), run: chain },
      [1, 2],
      fs,
      paintAll(fs, () => 'p1'),
    );
    expect(same.command).toBeNull();
    const mixed = paintResult(
      { ...ctx(), run: chain },
      [1, 2],
      fs,
      paintAll(fs, (f) => (f.trackId === 1 ? 'p1' : 'p2')),
    );
    expect(mixed.command?.map((t) => t.parts)).toEqual([[{ player_id: 'p1' }], [{ player_id: 'p2' }]]);
  });

  it('новое назначение игрока, видного одновременно в треке вне раскраски, — препятствие; бывшее до неё — нет', () => {
    // Трек 3 (0–30 с) у p1, красим трек 1 (0–40 с) тоже p1: пересечение 30 с.
    const fs = frames(1, 0, 40);
    const result = paintResult(
      ctx([{ track_id: 3, player_id: 'p1' }]),
      [1],
      fs,
      paintAll(fs, () => 'p1'),
    );
    expect(result.problems).toEqual([]);
    expect(result.clashes).toEqual([{ trackId: 1, playerId: 'p1', otherTrackId: 3, span: [0, 30], fresh: true }]);
    // Пересечение было и до раскраски (трек 1 уже у p1) — сохранить не мешает.
    const old = paintResult(
      ctx([
        { track_id: 1, player_id: 'p1' },
        { track_id: 3, player_id: 'p1' },
      ]),
      [1],
      fs,
      paintAll(fs, () => 'p1'),
    );
    expect(old.clashes.map((c) => c.fresh)).toEqual([false]);
    // Оба трека в раскраске — пересечение видно рядом, сохранить можно, остаток пересечения считается.
    const both = [...fs, ...frames(3, 0, 30)];
    const pair = paintResult(
      ctx([{ track_id: 3, player_id: 'p1' }]),
      [1, 3],
      both,
      paintAll(both, () => 'p1'),
    );
    expect(pair.problems).toEqual([]);
    expect(remainingOverlap(run, pair.plans)).toBe(30);
    const fixed = paintResult(
      ctx([{ track_id: 3, player_id: 'p1' }]),
      [1, 3],
      both,
      paintAll(both, (f) => (f.trackId === 3 ? EXCLUDE : 'p1')),
    );
    expect(remainingOverlap(run, fixed.plans)).toBe(0);
  });

  it('больше 20 смен цвета на треке — сохранить нельзя', () => {
    const fs = frames(1, 0, 40, 1);
    const result = paintResult(
      ctx(),
      [1],
      fs,
      paintAll(fs, (f) => (f.at % 2 ? 'p1' : 'p2')),
    );
    expect(result.problems[0]).toContain('смен цвета 40');
  });

  it('кисть «Снять» оставляет кадры без решения', () => {
    const fs = frames(1, 0, 40);
    const labels = { ...paintAll(fs, () => 'p1'), [frameKey(fs[8])]: CLEAR };
    expect(trackPlan(run.tracks[0], fs, labels).parts.map((p) => p.brush)).toEqual(['p1', null]);
  });

  it('ничего не перекрашено — без изменений', () => {
    const fs = frames(1, 0, 40);
    const assignments = [{ track_id: 1, player_id: 'p1' }];
    const result = paintResult(ctx(assignments), [1], fs, initialLabels(fs, assignments));
    expect(result.unchanged).toBe(true);
  });
});
