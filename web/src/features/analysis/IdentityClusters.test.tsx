import { fireEvent, render, screen, within } from '@testing-library/react';
import { useState } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import type { AnalysisAssignment } from '../../api/domain';

vi.mock('../../api/client', async () => {
  const actual = await vi.importActual<typeof import('../../api/client')>('../../api/client');
  return { ...actual, api: vi.fn() };
});

import { api } from '../../api/client';
import { IdentityClusters } from './IdentityClusters';
import { IdentityReview } from './IdentityReview';
import { base, clusterRun as run, sideMap, smallRun } from './identityFixtures';

function Harness({
  start,
  onChange,
  onInspect,
}: {
  start: AnalysisAssignment[];
  onChange: (next: AnalysisAssignment[]) => void;
  onInspect: (inspection: { ids: number[]; blockers?: number[] }) => void;
}) {
  const [assignments, setAssignments] = useState(start);
  return (
    <IdentityClusters
      run={run}
      assignments={assignments}
      sideMap={sideMap}
      absent={[]}
      disabled={false}
      onInspect={onInspect}
      onChange={(next) => {
        onChange(next);
        setAssignments(next);
      }}
    />
  );
}
const show = (start = base) => {
  const onChange = vi.fn();
  const onInspect = vi.fn();
  render(<Harness start={start} onChange={onChange} onInspect={onInspect} />);
  return { onChange, onInspect };
};
const last = (fn: ReturnType<typeof vi.fn>) => fn.mock.calls[fn.mock.calls.length - 1][0] as AnalysisAssignment[];
const rows = () => within(screen.getByRole('list', { name: 'Список групп' })).getAllByRole('button');
const row = (n: number) => rows()[n - 1];
const tile = (span: string) => screen.getByRole('button', { name: `Фрагмент ${span}` });
const ready = () => fireEvent.click(screen.getByRole('button', { name: 'Группа готова' }));
const decided = (next: AnalysisAssignment[], id: number) => next.filter((a) => a.track_id === id)[0];

describe('groups of similar fragments', () => {
  it('separates lookalikes before a bulk decision and retains the original grouping as a view', () => {
    const example = {
      ...run,
      tracks: run.tracks.map((t) => ({
        ...t,
        embedding: btoa(String.fromCharCode(...(t.track_id === 2 ? [100, 0, 50] : [100, 50, 0]))),
      })),
    };
    const onChange = vi.fn();
    render(
      <IdentityClusters
        run={example}
        assignments={[]}
        sideMap={sideMap}
        absent={[]}
        disabled={false}
        onChange={onChange}
      />,
    );
    const mode = screen.getByRole('checkbox', { name: 'Строгая группировка' });
    expect(mode).toBeChecked();
    expect(rows()).toHaveLength(4);
    fireEvent.click(mode);
    expect(rows()).toHaveLength(3);
    expect(row(1)).toHaveTextContent('3 фрагмента');
    fireEvent.click(mode);
    expect(onChange).not.toHaveBeenCalled();
    fireEvent.click(rows().find((r) => r.textContent?.includes('1:20')) as HTMLElement);
    fireEvent.click(screen.getByRole('button', { name: /Север · игрок 1/ }));
    ready();
    expect(
      last(onChange)
        .map((a) => a.track_id)
        .sort(),
    ).toEqual([1, 8]);
  });
  it('lists the groups of a team from 20 s with typical frames, time, size, status and progress', () => {
    show();
    expect(rows().map((r) => r.textContent)).toEqual([
      expect.stringMatching(/2:00.*3 фрагм.*№7 Север · игрок 1/),
      expect.stringMatching(/1:30.*2 фрагм.*Север · игрок 2/),
      expect.stringMatching(/0:30.*1 фрагм.*не разобрана/),
    ]);
    expect(row(1).querySelectorAll('.cluster-thumb')).toHaveLength(3);
    expect(screen.getByRole('status', { name: 'Прогресс групп' })).toHaveTextContent(
      'Группы 0/3 · с игроком 41% времени треков',
    );
    const progress = screen.getByRole('progressbar', { name: 'Разобрано фрагментов команды' });
    expect(progress).toHaveAttribute('max', '7');
    expect(progress).toHaveAttribute('value', '2');
    expect(screen.getByText('−43%')).toBeInTheDocument();
    expect(screen.getByText('· без решения 2')).toBeVisible();
    fireEvent.click(screen.getByRole('button', { name: 'Юг' }));
    expect(rows()).toHaveLength(1);
    expect(progress).toHaveAttribute('max', '1');
    expect(progress).toHaveAttribute('value', '0');
    expect(screen.queryByText('−43%')).not.toBeInTheDocument();
  });

  it('opens a group with different decisions without changing the saved assignments', () => {
    const { onChange } = show([...base, { track_id: 5, player_id: 'p3' }]);
    fireEvent.click(screen.getByRole('button', { name: 'Разные решения · 1' }));
    expect(row(2)).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByText(/В группе разные решения/)).toBeVisible();
    expect(onChange).not.toHaveBeenCalled();
  });

  it('marks and unmarks a fragment as not this person', () => {
    show();
    fireEvent.click(tile('0:50–1:30'));
    expect(tile('0:50–1:30')).toHaveAttribute('aria-pressed', 'true');
    expect(tile('0:50–1:30')).toHaveTextContent('не он');
    fireEvent.click(tile('0:50–1:30'));
    expect(tile('0:50–1:30')).toHaveAttribute('aria-pressed', 'false');
  });

  it('chooses a player by key without assigning yet', () => {
    const { onChange } = show();
    fireEvent.keyDown(window, { key: '1' });
    expect(screen.getByRole('button', { name: '1 · №3 Север · игрок 3' })).toHaveAttribute('aria-pressed', 'true');
    expect(onChange).not.toHaveBeenCalled();
  });

  it('gives the group to the chosen player, leaves marked fragments and keeps the list order', () => {
    const { onChange } = show();
    const order = rows().map((r) => r.textContent?.slice(0, 12));
    fireEvent.click(tile('0:50–1:30'));
    fireEvent.keyDown(window, { key: '1' });
    ready();
    const next = last(onChange);
    expect(decided(next, 1)).toEqual({ track_id: 1, player_id: 'p3' });
    expect(decided(next, 8)).toEqual({ track_id: 8, player_id: 'p3' });
    expect(decided(next, 2)).toBeUndefined();
    expect(rows().map((r) => r.textContent?.slice(0, 12))).toEqual(order);
    // Следующая ниже не разобранная — третья: вторая уже у игрока 2.
    expect(row(3)).toHaveAttribute('aria-pressed', 'true');
  });

  it('skips a fragment seen together with the chosen player and shows the blocker', () => {
    const { onChange, onInspect } = show();
    fireEvent.click(row(3));
    fireEvent.keyDown(window, { key: '2' });
    ready();
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByRole('status', { name: 'Не назначено' })).toHaveTextContent('мешает фрагмент 0:00–0:40');
    fireEvent.click(screen.getByRole('button', { name: 'Показать мешающий' }));
    expect(onInspect).toHaveBeenCalledWith({ ids: [3], blockers: [1] });
  });

  it('takes the first free placeholder as a new player, or offers the list when none is free', () => {
    show();
    fireEvent.click(row(3));
    fireEvent.click(screen.getByRole('button', { name: 'Новый игрок' }));
    expect(screen.getByRole('button', { name: '1 · №3 Север · игрок 3' })).toHaveAttribute('aria-pressed', 'true');
  });

  it('offers the placeholders of the side when all are taken', () => {
    show([...base, { track_id: 5, player_id: 'p3' }]);
    fireEvent.click(row(3));
    fireEvent.click(screen.getByRole('button', { name: 'Новый игрок' }));
    const list = screen.getByRole('group', { name: 'Заглушки состава' });
    fireEvent.click(within(list).getByRole('button', { name: 'Север · игрок 2' }));
    expect(screen.getByRole('button', { name: '3 · Север · игрок 2' })).toHaveAttribute('aria-pressed', 'true');
  });

  it('excludes a group as not a match player', () => {
    const { onChange } = show();
    fireEvent.click(row(3));
    fireEvent.click(screen.getByRole('button', { name: 'Исключить группу' }));
    ready();
    expect(decided(last(onChange), 3)).toEqual({ track_id: 3, excluded_reason: 'Не игрок матча' });
  });

  it('opens the frames of a fragment and closes them without assigning', async () => {
    vi.mocked(api).mockResolvedValue({
      frames: [0, 1, 2].map((i) => ({ at_s: 50 + i * 20, image: `data:image/jpeg;base64,${i}` })),
    });
    const { onChange } = show();
    fireEvent.click(screen.getByRole('button', { name: 'Кадры фрагмента 0:50–1:30' }));
    const dialog = screen.getByRole('dialog', { name: 'Кадры 0:50–1:30' });
    expect(await within(dialog).findByText('середина · 1:10')).toBeInTheDocument();
    expect(api).toHaveBeenCalledWith(
      '/matches/match/analysis/runs/run/track-glimpse/2',
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(onChange).not.toHaveBeenCalled();
  });
});

describe('labelling modes', () => {
  const review = (value: typeof run, view?: { item: number; page: number }) => {
    localStorage.clear();
    sessionStorage.clear();
    render(
      <MemoryRouter>
        <IdentityReview run={{ ...value, assignments: base }} actorId="admin" editable onSave={vi.fn()} view={view} />
      </MemoryRouter>,
    );
    return screen.getByRole('group', { name: 'Сопоставлять' });
  };

  it('opens on groups, the first mode, when the processor made them', () => {
    const modes = review(run);
    expect(within(modes).getAllByRole('button')[0]).toHaveTextContent('Группы');
    expect(within(modes).getByRole('button', { name: 'Группы' })).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByRole('region', { name: 'Группы разметки' })).toBeInTheDocument();
  });

  it('hides groups and opens on the grid for a run without them', () => {
    const modes = review(smallRun);
    expect(within(modes).queryByRole('button', { name: 'Группы' })).toBeNull();
    expect(within(modes).getByRole('button', { name: 'Сетка' })).toHaveAttribute('aria-pressed', 'true');
  });

  it('opens a linked fragment in the fragments mode', () => {
    const modes = review(run, { item: 1, page: 1 });
    expect(within(modes).getByRole('button', { name: /По фрагментам/ })).toHaveAttribute('aria-pressed', 'true');
  });

  it('opens the actual remaining fragments of the selected team, bypassing a stale grid snapshot', () => {
    review(run);
    fireEvent.click(screen.getByRole('button', { name: 'Сетка' }));
    expect(screen.getByRole('button', { name: 'Север' })).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(screen.getByRole('button', { name: 'Группы' }));
    fireEvent.click(screen.getByRole('button', { name: 'Юг' }));
    fireEvent.click(screen.getByRole('button', { name: 'Остаток в сетке' }));
    expect(screen.getByRole('button', { name: 'Юг' })).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByLabelText('Показать')).toHaveValue('open');
    expect(tile('0:00–2:30')).toBeVisible();
  });

  it('collapses verified side settings without switching the reviewer out of the selected mode', () => {
    review({ ...run, side_map_verified: true });
    const tools = screen.getByRole('button', { name: 'Все инструменты разметки' });
    expect(tools).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('button', { name: 'Скачать черновик' })).toBeNull();
    fireEvent.click(tools);
    expect(screen.getByRole('button', { name: 'Скачать черновик' })).toBeVisible();
    fireEvent.click(tools);
    expect(screen.getByRole('region', { name: 'Группы разметки' })).toBeVisible();
  });
});
