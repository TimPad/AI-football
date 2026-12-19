import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { useState } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import type { AnalysisAssignment } from '../../api/domain';
import { IdentityQueue } from './IdentityQueue';
import { IdentityReview } from './IdentityReview';
import { base, openFocused, openTools, sideMap, smallRun } from './identityFixtures';
import { TrackSplitEditor } from './TrackSplitEditor';

const run = { ...smallRun, track_event_counts: { 3: 1, 2: 1, 6: 1 } };

function Harness({ onChange }: { onChange: (next: AnalysisAssignment[]) => void }) {
  const [assignments, setAssignments] = useState(base);
  return (
    <IdentityQueue
      run={run}
      assignments={assignments}
      sideMap={sideMap}
      absent={[]}
      disabled={false}
      onChange={(next) => {
        onChange(next);
        setAssignments(next);
      }}
    />
  );
}
const show = (onChange = vi.fn()) => {
  render(<Harness onChange={onChange} />);
  return onChange;
};
const last = (fn: ReturnType<typeof vi.fn>) => fn.mock.calls[fn.mock.calls.length - 1][0] as AnalysisAssignment[];
const key = (k: string) => fireEvent.keyDown(window, { key: k });

it('lets the reviewer confirm the two visible tracks of an automatic join', () => {
  const onJoin = vi.fn();
  const onBreakGroup = vi.fn();
  const args = {
    inspection: { ids: [3], group: [3, 5] },
    disabled: false,
    busy: false,
    onChooseVideo: vi.fn(),
    onSplit: vi.fn(),
    onJoin,
    onBreakGroup,
    onClose: vi.fn(),
  };
  const { rerender } = render(<TrackSplitEditor run={run} {...args} />);
  const combine = screen.getByRole('button', { name: 'Один игрок — объединить' });
  expect(combine).toBeEnabled();
  fireEvent.click(combine);
  expect(onJoin).toHaveBeenCalledWith([3, 5]);
  expect(onBreakGroup).not.toHaveBeenCalled();
  rerender(<TrackSplitEditor run={{ ...run, group_joins: [[3, 5]] }} {...args} />);
  expect(screen.getByText('Склейка подтверждена')).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Один игрок — объединить' })).not.toBeInTheDocument();
});

it('compares two separate tracks before joining them', () => {
  const onJoin = vi.fn();
  render(
    <TrackSplitEditor
      run={{ ...run, groups: [] }}
      inspection={{ ids: [3] }}
      disabled={false}
      busy={false}
      onChooseVideo={vi.fn()}
      onSplit={vi.fn()}
      onJoin={onJoin}
      onClose={vi.fn()}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: 'Склеить с другим треком' }));
  const pair = screen.getByRole('option', { name: /^Трек 3 → 5/ }) as HTMLOptionElement;
  fireEvent.change(screen.getByLabelText('Пара треков'), { target: { value: pair.value } });
  expect(screen.getByRole('img', { name: 'Кадр трека 3' })).toBeVisible();
  expect(screen.getByRole('img', { name: 'Кадр трека 5' })).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: 'Один игрок — объединить' }));
  expect(onJoin).toHaveBeenCalledWith([3, 5]);
});

it('shows only the selected conflicting pair and marks an automatic link separately', () => {
  const source = { ...run, tracks: run.tracks.map((t) => (t.track_id === 4 ? { ...t, intervals: [[215, 225]] } : t)) };
  const onSplit = vi.fn();
  const onBreakGroup = vi.fn();
  const onClose = vi.fn();
  render(
    <TrackSplitEditor
      run={source}
      inspection={{ ids: [3, 5], blockers: [1, 4], group: [3, 5] }}
      assignments={base}
      disabled={false}
      busy={false}
      onChooseVideo={vi.fn()}
      onSplit={onSplit}
      onBreakGroup={onBreakGroup}
      onClose={onClose}
    />,
  );
  expect(screen.getAllByRole('img').map((image) => image.getAttribute('alt'))).toEqual([
    'Кадр трека 3',
    'Кадр трека 1',
  ]);
  fireEvent.change(screen.getByLabelText('Пара с пересечением'), { target: { value: '1' } });
  expect(screen.getAllByRole('img').map((image) => image.getAttribute('alt'))).toEqual([
    'Кадр трека 5',
    'Кадр трека 4',
  ]);
  expect(screen.queryByLabelText('Момент разреза')).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Это разные игроки' })).toHaveClass('primary');
  expect(screen.getByText('Исправить трек', { exact: true }).closest('details')).not.toHaveAttribute('open');
  expect(screen.getByText('У трека 5 пока нет игрока.')).toBeVisible();
  fireEvent.click(screen.getByRole('button', { name: 'Это разные игроки' }));
  expect(onClose).toHaveBeenCalledOnce();
  expect(onSplit).not.toHaveBeenCalled();
  expect(onBreakGroup).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText('Исправить трек', { exact: true }));
  fireEvent.click(screen.getByRole('button', { name: 'Проверить склейку' }));
  expect(screen.getAllByRole('img').map((image) => image.getAttribute('alt'))).toEqual([
    'Кадр трека 3',
    'Кадр трека 5',
  ]);
  fireEvent.click(screen.getByRole('checkbox', { name: 'На кадрах разные игроки' }));
  fireEvent.click(screen.getByRole('button', { name: 'Разъединить отмеченные треки · 1' }));
  expect(onBreakGroup).toHaveBeenCalledWith([3]);
});

describe('identity queue', () => {
  it('keeps the unassigned part of an otherwise labelled chain in the queue', () => {
    const partial = { ...run, groups: [[1, 2]], track_event_counts: { 2: 3 } };
    const props = { run: partial, sideMap, absent: [], disabled: false, onChange: vi.fn() };
    const { rerender } = render(<IdentityQueue {...props} assignments={base} />);
    const progress = screen.getByRole('status', { name: 'Прогресс очереди' });
    expect(progress).toHaveTextContent('осталось 4');
    fireEvent.click(screen.getByRole('button', { name: '1 · №7 Север · игрок 1' }));
    const next = last(props.onChange);
    expect(next).toEqual([...base, { track_id: 2, player_id: 'p1' }]);
    rerender(<IdentityQueue {...props} assignments={next} />);
    expect(progress).toHaveTextContent('осталось 3');
  });

  it('goes through event fragments first and keeps the order after a decision', () => {
    const onChange = show();
    expect(screen.getByText(/0:50–1:30 · 40 с/)).toBeInTheDocument();
    key('2');
    expect(last(onChange)).toContainEqual({ track_id: 2, player_id: 'p2' });
    expect(screen.getByText(/0:00–0:30 · 30 с/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: '1 · №7 Север · игрок 1' })).toBeDisabled();
    expect(screen.getByRole('status', { name: 'Прогресс очереди' })).toHaveTextContent('фрагмент 2 из 4 · осталось 3');
  });

  it('passes skipped fragments again at the end', () => {
    const onChange = show();
    key(' ');
    key('x');
    expect(last(onChange)).toContainEqual({ track_id: 3, excluded_reason: 'Не игрок матча' });
    key('x');
    key('2');
    expect(screen.getByText(/пропущено: 1/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Пройти пропущенные' }));
    expect(screen.getByText(/0:50–1:30 · 40 с/)).toBeInTheDocument();
  });

  it('undoes the last decision', () => {
    const onChange = show();
    key('2');
    key('Backspace');
    expect(last(onChange)).toEqual(base);
    expect(screen.getByText(/0:50–1:30 · 40 с/)).toBeInTheDocument();
  });

  it('undo does not give fragments back to a player marked absent', () => {
    const onChange = vi.fn();
    const props = { run, sideMap, disabled: false, onChange };
    const view = render(<IdentityQueue {...props} assignments={base} absent={[]} />);
    key('2');
    view.rerender(
      <IdentityQueue
        {...props}
        assignments={[
          { track_id: 4, player_id: 'p2' },
          { track_id: 2, player_id: 'p2' },
        ]}
        absent={['p1']}
      />,
    );
    key('Backspace');
    expect(last(onChange)).toEqual([{ track_id: 4, player_id: 'p2' }]);
  });

  it('highlights only a confident hint and never reorders the players', () => {
    show();
    expect(screen.getByRole('button', { name: '1 · №7 Север · игрок 1' })).toHaveClass('hinted');
    key(' ');
    expect(screen.getByRole('button', { name: '2 · Север · игрок 2' })).toHaveClass('hinted');
    key(' ');
    expect(screen.getByText('подсказки нет')).toBeInTheDocument();
    const names = screen.getAllByRole('button', { name: /Север · игрок/ }).map((b) => b.textContent);
    expect(names).toEqual(['1 · №7 Север · игрок 1', '2 · Север · игрок 2']);
  });
});

describe('review tab', () => {
  it('saves a selected player by UUID after explicit confirmation in the focused queue', async () => {
    vi.useFakeTimers();
    localStorage.clear();
    const save = vi.fn().mockResolvedValue(undefined);
    render(
      <MemoryRouter>
        <IdentityReview run={{ ...run, assignments: base }} actorId="admin" editable onSave={save} />
      </MemoryRouter>,
    );
    openFocused();
    expect(screen.getByRole('heading', { name: 'Трек 2' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Выбрать игрока' }));
    fireEvent.change(screen.getByLabelText('Игрок из состава'), { target: { value: 'p2' } });
    expect(save).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Подтвердить игрока' }));
    expect(save).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(2100);
    expect(save).toHaveBeenCalledTimes(1);
    expect(save.mock.calls[0][0].assignments).toContainEqual({ track_id: 2, player_id: 'p2' });
    expect(save.mock.calls[0][0].absent_players).toEqual([]);
    vi.useRealTimers();
  });

  it('offers a small sample on legacy runs and skipping never changes assignments', () => {
    localStorage.clear();
    const save = vi.fn();
    const legacy = {
      ...smallRun,
      tracks: Array.from({ length: 30 }, (_, i) => ({
        ...smallRun.tracks[0],
        track_id: i + 1,
        intervals: [[i * 10, i * 10 + 8]],
        appearance: null,
      })),
    };
    render(<IdentityReview run={legacy} actorId="admin" editable onSave={save} />);
    openFocused();
    const seen = new Set<string>();
    for (let i = 0; i < 3; i++) {
      const heading = screen.getByRole('heading', { name: /Трек \d+/ });
      seen.add(heading.textContent ?? '');
      expect(screen.getAllByRole('img')).toHaveLength(1);
      const zoom = screen.getByRole('button', { name: 'Увеличить кадры' });
      expect(zoom).toHaveAttribute('aria-pressed', 'false');
      fireEvent.click(zoom);
      expect(zoom).toHaveAttribute('aria-pressed', 'true');
      fireEvent.click(screen.getByRole('button', { name: 'Пропустить' }));
    }
    expect(seen.size).toBe(3);
    expect(screen.getByRole('heading', { name: 'Выборочная проверка завершена' })).toHaveFocus();
    expect(screen.getByRole('status', { name: 'Сохранение' })).toHaveTextContent('сохранено');
    expect(save).not.toHaveBeenCalled();
  });

  it('prioritizes an actual overlap and opens the track comparison for that player', () => {
    localStorage.clear();
    render(
      <IdentityReview
        run={{ ...run, assignments: [...base, { track_id: 3, player_id: 'p1' }] }}
        actorId="admin"
        editable
        onSave={vi.fn()}
        onSplit={vi.fn()}
      />,
    );
    openFocused();
    expect(screen.getByRole('heading', { name: 'Трек 3' })).toHaveAccessibleDescription('На каком треке этот игрок?');
    fireEvent.click(screen.getByRole('button', { name: 'Выбрать игрока' }));
    expect(screen.getByRole('option', { name: /№7.*пересечение/i })).toBeEnabled();
    expect(screen.getByRole('option', { name: 'Север · игрок 2' })).toBeEnabled();
    fireEvent.change(screen.getByLabelText('Игрок из состава'), { target: { value: 'p1' } });
    fireEvent.click(screen.getByRole('button', { name: 'Уточнить, к какому треку относится игрок' }));
    expect(screen.getByRole('button', { name: 'Назначить треку 3' })).toBeVisible();
  });

  it('lets the reviewer choose where to keep a duplicated player assignment', async () => {
    localStorage.clear();
    const save = vi.fn().mockResolvedValue(undefined);
    render(
      <IdentityReview
        run={{ ...run, assignments: [...base, { track_id: 3, player_id: 'p1' }] }}
        actorId="admin"
        editable
        onSave={save}
        onSplit={vi.fn()}
        autosaveMs={null}
      />,
    );
    openFocused();
    fireEvent.click(screen.getByRole('button', { name: 'Сверить треки 1 и 3' }));
    expect(screen.queryByRole('button', { name: 'Сохранить сопоставление' })).not.toBeInTheDocument();
    expect(save).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Назначить треку 1' }));
    fireEvent.click(screen.getByRole('button', { name: 'Сохранить сопоставление' }));
    await waitFor(() => expect(save).toHaveBeenCalledWith(expect.objectContaining({ assignments: base })));
  });

  it('moves the selected player from the wrong overlapping track to the right one in one save', async () => {
    localStorage.clear();
    const save = vi.fn().mockResolvedValue(undefined);
    render(
      <IdentityReview
        run={{ ...run, assignments: base, track_event_counts: { 3: 1 } }}
        actorId="admin"
        editable
        onSave={save}
        onSplit={vi.fn()}
        autosaveMs={null}
      />,
    );
    openTools();
    fireEvent.click(screen.getByRole('button', { name: 'Очередь' }));
    fireEvent.click(screen.getByRole('button', { name: /№7.*сверить пересечение/ }));
    fireEvent.click(screen.getByRole('button', { name: 'Перенести на трек 3' }));
    fireEvent.click(screen.getByRole('button', { name: 'Сохранить сопоставление' }));
    await waitFor(() =>
      expect(save).toHaveBeenCalledWith(
        expect.objectContaining({ assignments: [base[1], { track_id: 3, player_id: 'p1' }] }),
      ),
    );
  });

  it('opens both overlapping tracks and lets the reviewer split an assigned one', async () => {
    localStorage.clear();
    const source = { ...run, assignments: base, track_event_counts: { 3: 1 } };
    const older = source.tracks.find((t) => t.track_id === 1)!;
    const split = vi.fn().mockResolvedValue({
      ...source,
      tracks: [
        ...source.tracks.filter((t) => t.track_id !== 1),
        { ...older, track_id: 8, intervals: [[0, 12]], split_from: 1 },
        { ...older, track_id: 9, intervals: [[12, 40]], split_from: 1 },
      ],
    });
    render(
      <MemoryRouter>
        <IdentityReview run={source} actorId="admin" editable onSave={vi.fn()} onSplit={split} />
      </MemoryRouter>,
    );
    openTools();
    fireEvent.click(screen.getByRole('button', { name: 'Очередь' }));
    fireEvent.click(screen.getByRole('button', { name: /№7.*сверить пересечение/ }));
    fireEvent.click(screen.getByText('Исправить трек', { exact: true }));
    fireEvent.click(screen.getByRole('button', { name: 'Разделить трек 1' }));
    fireEvent.click(screen.getByText('Видео целиком и ввод времени'));
    const input = await screen.findByLabelText('Момент разреза');
    const add = screen.getByRole('button', { name: 'Добавить разрез' });
    const save = screen.getByRole('button', { name: 'Сохранить разрез' });
    for (const value of ['12', '0:40', '0:99']) {
      fireEvent.change(input, { target: { value } });
      fireEvent.click(add);
      expect(input).toHaveAttribute('aria-invalid', 'true');
      expect(input).toHaveFocus();
      expect(save).toBeDisabled();
    }
    fireEvent.change(input, { target: { value: '0:12,250' } });
    fireEvent.click(add);
    fireEvent.click(save);
    await waitFor(() =>
      expect(split).toHaveBeenCalledWith(
        { track_id: 1, cuts: [12.25] },
        expect.objectContaining({
          assignments: base,
        }),
      ),
    );
    expect(await screen.findByRole('button', { name: 'Трек после разреза · 9' })).toBeInTheDocument();
  });

  it('repairs both identities in place at the gap between observed intervals', async () => {
    localStorage.clear();
    const unrelated = { track_id: 7, player_id: 'p1' };
    const source = {
      ...run,
      assignments: [...base, unrelated, { track_id: 3, player_id: 'p1' }],
      tracks: run.tracks.map((t) =>
        t.track_id === 1
          ? {
              ...t,
              intervals: [
                [0, 25],
                [35, 45],
              ],
            }
          : t,
      ),
    };
    const split = vi.fn().mockResolvedValue(source);
    render(
      <MemoryRouter>
        <IdentityReview run={source} actorId="admin" editable onSave={vi.fn()} onSplit={split} />
      </MemoryRouter>,
    );
    openTools();
    fireEvent.click(screen.getByRole('button', { name: /По фрагментам/ }));
    fireEvent.click(screen.getByRole('button', { name: 'Сверить треки 1 и 3' }));
    fireEvent.click(screen.getByText('Исправить трек', { exact: true }));
    fireEvent.click(screen.getByRole('button', { name: 'Разделить трек 1' }));
    fireEvent.click(screen.getByText('Видео целиком и ввод времени'));
    fireEvent.click(await screen.findByRole('button', { name: /0:25.*0:35/ }));
    fireEvent.change(screen.getByLabelText('Игрок части 1'), { target: { value: 'p2' } });
    fireEvent.change(screen.getByLabelText('Игрок части 2'), { target: { value: 'p1' } });
    const save = screen.getByRole('button', { name: 'Сохранить разрез' });
    expect(save).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Снять недопустимые назначения (1)' }));
    fireEvent.click(save);
    await waitFor(() =>
      expect(split).toHaveBeenCalledWith(
        { track_id: 1, cuts: [30], part_player_ids: ['p2', 'p1'], use_player_teams: true },
        expect.objectContaining({ assignments: [...base, { track_id: 3, player_id: 'p1' }] }),
      ),
    );
  });

  it('finds assignments the server would reject and removes them with one button', async () => {
    vi.useFakeTimers();
    try {
      localStorage.clear();
      const save = vi.fn().mockResolvedValue(undefined);
      // Игрок «Севера» на фрагменте команды B (Юг): сервер ответит «другая сторона матча».
      const wrong = [...base, { track_id: 7, player_id: 'p1' }];
      render(
        <MemoryRouter>
          <IdentityReview run={{ ...run, assignments: wrong }} actorId="admin" editable onSave={save} />
        </MemoryRouter>,
      );
      expect(screen.getByRole('alert', { name: 'Неверные назначения' })).toHaveTextContent('сервер не примет: 1');
      fireEvent.click(screen.getByRole('button', { name: 'Снять их (1)' }));
      await vi.advanceTimersByTimeAsync(2100);
      expect(save).toHaveBeenCalledTimes(1);
      expect(save.mock.calls[0][0].assignments).toEqual(base);
    } finally {
      vi.useRealTimers();
    }
  });

  it('keeps who did not take part in the draft', () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    localStorage.clear();
    render(
      <MemoryRouter>
        <IdentityReview run={{ ...run, assignments: base }} actorId="admin" editable onSave={vi.fn()} />
      </MemoryRouter>,
    );
    openTools();
    fireEvent.click(screen.getByRole('button', { name: 'Игроки' }));
    fireEvent.click(screen.getByRole('checkbox', { name: 'Участвовал в матче: Север · игрок 1' }));
    fireEvent.click(screen.getByRole('button', { name: 'Очередь' }));
    expect(screen.queryByRole('button', { name: /№7 Север · игрок 1/ })).toBeNull();
    vi.restoreAllMocks();
  });
});
