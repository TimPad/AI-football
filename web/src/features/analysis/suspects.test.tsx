import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';

vi.mock('../../api/client', async () => {
  const actual = await vi.importActual<typeof import('../../api/client')>('../../api/client');
  return { ...actual, api: vi.fn() };
});

import { api } from '../../api/client';
import { baseGroups, candidatesOf } from './candidates';
import { BLUE, RED, smallRun } from './identityFixtures';
import { SuspectsPanel } from './SuspectsPanel';
import { lookIndex } from './similar';
import { foldOf, scoreFragments, suspectQueue } from './suspects';

// Признак SigLIP 2: 768 байт со знаком, 127 в одной позиции.
const emb = (hot: number) => btoa(String.fromCharCode(...Array.from({ length: 768 }, (_, i) => (i === hot ? 127 : 0))));
const track = (id: number, from: number, look: string, hot: number) => ({
  track_id: id,
  team: 'A',
  role: 'player',
  intervals: [[from, from + 20]],
  thumb: null,
  has_metrics: true,
  appearance: look,
  embedding: emb(hot),
});
// p1 — «красный» (11–14), p2 — «синий» (21–24); трек 15 подписан p1, но по виду — p2.
const tracks = [
  ...[11, 12, 13, 14].map((id, i) => track(id, i * 30, RED, 0)),
  ...[21, 22, 23, 24].map((id, i) => track(id, 200 + i * 30, BLUE, 40)),
  track(15, 400, BLUE, 40),
];
const assignments: AnalysisAssignment[] = [
  ...[11, 12, 13, 14, 15].map((id) => ({ track_id: id, player_id: 'p1' })),
  ...[21, 22, 23, 24].map((id) => ({ track_id: id, player_id: 'p2' })),
];
const run = { ...smallRun, tracks, assignments, groups: [] } as unknown as AnalysisRun;

beforeEach(() => {
  localStorage.clear();
  vi.mocked(api).mockReset();
  vi.mocked(api).mockImplementation(async (path: string) => {
    const id = Number(/track-paint-frames\/(\d+)/.exec(path)?.[1]);
    const t = tracks.find((x) => x.track_id === id);
    return t
      ? { frames: [0, 10, 20].map((d) => ({ at_s: t.intervals[0][0] + d, image: 'data:,' })), step_s: 10 }
      : null;
  });
});

describe('подозрительные подписи', () => {
  it('часть проверки зависит только от ключа фрагмента', () => {
    expect(foldOf('15')).toBe(foldOf('15'));
    expect(new Set(['11', '12', '13', '14', '15', '21', '22'].map(foldOf)).size).toBeGreaterThan(1);
  });

  it('фрагмент, похожий на другого игрока своей команды, идёт первым', async () => {
    const index = lookIndex(run);
    const candidates = candidatesOf(run, baseGroups(run));
    const scored = await scoreFragments(index, candidates, 'A', ['p1', 'p2'], assignments);
    expect(scored[0]).toMatchObject({ key: '15', playerId: 'p1', rivalId: 'p2' });
    expect(scored[0].margin).toBeGreaterThan(0);
    expect(scored.filter((s) => s.margin > 0).map((s) => s.key)).toEqual(['15']);
    expect(suspectQueue(scored, 2).map((s) => s.key)).toEqual(scored.slice(0, 2).map((s) => s.key));
  });

  it('карточка показывает подписанного и похожего; Enter без перекраски — «Верно», отметка в браузере', async () => {
    const onDraft = vi.fn();
    render(
      <SuspectsPanel
        run={run}
        actorId="admin"
        assignments={assignments}
        sideMap={run.side_map}
        absent={[]}
        disabled={false}
        onDraft={onDraft}
        onCommand={vi.fn()}
      />,
    );
    expect(await screen.findByText(/подписан №7 Север · игрок 1/)).toBeInTheDocument();
    expect(screen.getByText(/Модель: похож на Север · игрок 2/)).toBeInTheDocument();
    await screen.findAllByRole('button', { name: /^Кадр 6:40,0/ });
    expect(screen.getByRole('button', { name: /Верно, дальше/ })).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Enter', code: 'Enter' });
    await waitFor(() =>
      expect(screen.getByRole('status', { name: 'Подозрительные' })).toHaveTextContent(/проверено 1/),
    );
    expect(onDraft).not.toHaveBeenCalled();
    expect(JSON.parse(localStorage.getItem('aifootball:suspects-ok:v1:admin:run') ?? '[]')).toContain('15:p1');
  });
});
