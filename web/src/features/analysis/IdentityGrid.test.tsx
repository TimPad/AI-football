import { fireEvent, render, screen, within } from '@testing-library/react';
import { useState } from 'react';
import { describe, expect, it, vi } from 'vitest';
import type { AnalysisAssignment } from '../../api/domain';

vi.mock('../../api/client', async () => {
  const actual = await vi.importActual<typeof import('../../api/client')>('../../api/client');
  return { ...actual, api: vi.fn() };
});

import { api } from '../../api/client';
import { IdentityGrid } from './IdentityGrid';
import { base, smallRun as run, sideMap } from './identityFixtures';

function Harness({ onChange }: { onChange: (next: AnalysisAssignment[]) => void }) {
  const [assignments, setAssignments] = useState(base);
  return (
    <IdentityGrid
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
const tile = (span: string) => screen.getByRole('button', { name: `Фрагмент ${span}` });

describe('identity grid', () => {
  it('counts only playable tracks of this team and stops counting mixed chains as one tile', () => {
    const grouped = { ...run, groups: [[1, 2, 5]] };
    const props = { run: grouped, sideMap, absent: [], disabled: false, onChange: vi.fn() };
    const { rerender } = render(<IdentityGrid {...props} assignments={[]} />);
    expect(screen.getByText('−33%')).toBeVisible();
    expect(screen.getByRole('progressbar')).toHaveAttribute('max', '6');
    rerender(<IdentityGrid {...props} assignments={base} />);
    expect(screen.queryByText('−33%')).toBeNull();
    expect(screen.getByRole('progressbar')).toHaveAttribute('value', '2');
    expect(screen.getByRole('status', { name: 'Решения по фрагментам' })).toHaveTextContent(
      'Назначено 2 · исключено 0 · осталось 4',
    );
  });

  it('assigns with the brush on click and clears on a second click', () => {
    const onChange = show();
    fireEvent.click(screen.getByRole('button', { name: '2 · Север · игрок 2' }));
    fireEvent.click(tile('3:20–3:50'));
    expect(last(onChange)).toContainEqual({ track_id: 5, player_id: 'p2' });
    expect(tile('3:20–3:50')).toHaveTextContent('Север · игрок 2');
    fireEvent.click(tile('3:20–3:50'));
    expect(last(onChange).some((a) => a.track_id === 5)).toBe(false);
  });

  it('selects with Ctrl and gives the class key to every selected tile', () => {
    const onChange = show();
    fireEvent.click(tile('0:00–0:30'), { ctrlKey: true });
    fireEvent.click(tile('3:20–3:50'), { ctrlKey: true });
    expect(screen.getByRole('status', { name: 'Выделение' })).toHaveTextContent('выделено: 2');
    fireEvent.keyDown(window, { key: '2' });
    expect(last(onChange)).toEqual(
      expect.arrayContaining([
        { track_id: 3, player_id: 'p2' },
        { track_id: 5, player_id: 'p2' },
      ]),
    );
    expect(screen.getByRole('status', { name: 'Выделение' })).toHaveTextContent('выделено: 0');
  });

  it('selects a range with Shift and excludes it', () => {
    const onChange = show();
    fireEvent.click(tile('0:00–0:30'), { ctrlKey: true });
    fireEvent.click(tile('2:50–2:55'), { shiftKey: true });
    fireEvent.click(screen.getByRole('button', { name: 'X · Не игрок матча' }));
    const excluded = last(onChange)
      .filter((a) => a.excluded_reason === 'Не игрок матча')
      .map((a) => a.track_id);
    expect(excluded.sort()).toEqual([2, 3, 6]);
  });

  it('refuses a fragment seen together with the player and counts it', () => {
    const onChange = show();
    fireEvent.click(screen.getByRole('button', { name: '1 · №7 Север · игрок 1' }));
    fireEvent.click(tile('0:00–0:30'));
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByRole('status', { name: 'Не назначено' })).toHaveTextContent(
      'Не назначено из-за одновременности: 1 · 0:00–0:30: мешает фрагмент 0:00–0:40 этого игрока',
    );
  });

  it('keeps tiles in place until refresh', () => {
    show();
    fireEvent.click(screen.getByRole('button', { name: '2 · Север · игрок 2' }));
    fireEvent.click(tile('3:20–3:50'));
    expect(tile('3:20–3:50')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Обновить' }));
    expect(screen.queryByRole('button', { name: 'Фрагмент 3:20–3:50' })).toBeNull();
  });

  it('restores the team, page and tile order after remounting with saved assignments', () => {
    const storageKey = 'identity-grid-reload';
    sessionStorage.removeItem(storageKey);
    const away = run.tracks[6];
    const extended = {
      ...run,
      tracks: [
        run.tracks[0],
        ...Array.from({ length: 61 }, (_, i) => ({
          ...away,
          track_id: 100 + i,
          intervals: [[i * 10, i * 10 + 5]],
        })),
      ],
    };
    const onChange = vi.fn();
    const renderGrid = (assignments: AnalysisAssignment[]) =>
      render(
        <IdentityGrid
          run={extended}
          assignments={assignments}
          sideMap={sideMap}
          absent={[]}
          disabled={false}
          storageKey={storageKey}
          onChange={onChange}
        />,
      );
    const first = renderGrid([]);
    fireEvent.click(screen.getByRole('button', { name: 'Юг' }));
    fireEvent.click(screen.getByRole('button', { name: 'Дальше' }));
    expect(tile('10:00–10:05')).toBeInTheDocument();
    first.unmount();

    renderGrid([{ track_id: 160, player_id: 'p9' }]);
    expect(screen.getByRole('button', { name: 'Юг' })).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByLabelText('Показать')).toHaveValue('open');
    expect(screen.getByText('2 из 2')).toBeInTheDocument();
    expect(tile('10:00–10:05')).toHaveTextContent('Юг · игрок 1');
    expect(onChange).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Обновить' }));
    expect(screen.queryByRole('button', { name: 'Фрагмент 10:00–10:05' })).not.toBeInTheDocument();
    sessionStorage.removeItem(storageKey);
  });

  it('drops the brush when the team changes', () => {
    const onChange = vi.fn();
    render(
      <IdentityGrid run={run} assignments={[]} sideMap={sideMap} absent={[]} disabled={false} onChange={onChange} />,
    );
    fireEvent.click(screen.getByRole('button', { name: '2 · Север · игрок 2' }));
    fireEvent.click(screen.getByRole('button', { name: 'Юг' }));
    fireEvent.click(tile('0:00–2:30'));
    expect(onChange).not.toHaveBeenCalled();
  });

  it('shows start, middle and end of a tile in the quick view and assigns it with a class key', async () => {
    vi.mocked(api).mockResolvedValue({
      frames: [0, 1, 2].map((i) => ({ at_s: 200 + i * 15, image: `data:image/jpeg;base64,${i}` })),
    });
    const onChange = show();
    fireEvent.click(screen.getByRole('button', { name: 'Кадры фрагмента 3:20–3:50' }));
    const dialog = screen.getByRole('dialog', { name: 'Кадры 3:20–3:50' });
    expect(await within(dialog).findByText('начало · 3:20')).toBeInTheDocument();
    expect(within(dialog).getByText('середина · 3:35')).toBeInTheDocument();
    expect(within(dialog).getByText('конец · 3:50')).toBeInTheDocument();
    expect(api).toHaveBeenCalledWith(
      '/matches/match/analysis/runs/run/track-glimpse/5',
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
    fireEvent.keyDown(window, { key: '2' });
    expect(last(onChange)).toContainEqual({ track_id: 5, player_id: 'p2' });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
  });

  it('closes the quick view with Escape without assigning', async () => {
    vi.mocked(api).mockResolvedValue(null);
    const onChange = show();
    fireEvent.click(screen.getByRole('button', { name: 'Кадры фрагмента 0:50–1:30' }));
    const dialog = screen.getByRole('dialog', { name: 'Кадры 0:50–1:30' });
    expect(await within(dialog).findByText('Кадры недоступны: нет записи или рамок трека.')).toBeInTheDocument();
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(onChange).not.toHaveBeenCalled();
  });

  it('pages through tiles in the quick view and moves on after assigning with a button', async () => {
    vi.mocked(api).mockResolvedValue({ frames: [] });
    const onChange = show();
    fireEvent.click(screen.getByRole('button', { name: 'Кадры фрагмента 0:50–1:30' }));
    expect(screen.getByRole('dialog', { name: 'Кадры 0:50–1:30' })).toHaveTextContent('Плитка 2 из 4 · не назначена');
    fireEvent.keyDown(window, { key: 'ArrowRight' });
    expect(screen.getByRole('dialog', { name: 'Кадры 2:50–2:55' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Предыдущая плитка' }));
    const dialog = screen.getByRole('dialog', { name: 'Кадры 0:50–1:30' });
    fireEvent.click(within(dialog).getByRole('button', { name: '2 · Север · игрок 2' }));
    expect(last(onChange)).toContainEqual({ track_id: 2, player_id: 'p2' });
    expect(screen.getByRole('dialog', { name: 'Кадры 2:50–2:55' })).toBeInTheDocument();
  });

  it('stays on a tile the player cannot take and says why', () => {
    vi.mocked(api).mockResolvedValue({ frames: [] });
    const onChange = show();
    fireEvent.click(screen.getByRole('button', { name: 'Кадры фрагмента 0:00–0:30' }));
    fireEvent.keyDown(window, { key: '1' });
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByRole('dialog', { name: 'Кадры 0:00–0:30' })).toHaveTextContent(
      'не назначено: мешает фрагмент 0:00–0:40 этого игрока',
    );
  });
});

describe('teams in frame preview', () => {
  function preview(taken = false) {
    vi.mocked(api).mockResolvedValue({ frames: [] });
    const onCommand = vi.fn().mockResolvedValue(undefined);
    const onPaint = vi.fn();
    const onChange = vi.fn();
    render(
      <IdentityGrid
        run={run}
        assignments={taken ? [...base, { track_id: 7, player_id: 'p9' }] : base}
        sideMap={sideMap}
        absent={['p2']}
        disabled={false}
        onCommand={onCommand}
        onPaint={onPaint}
        onChange={onChange}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Кадры фрагмента 0:50–1:30' }));
    const dialog = within(screen.getByRole('dialog'));
    return { dialog, onCommand, onPaint, onChange };
  }

  it('assigns an opponent through a team-changing command and keeps absent players hidden', async () => {
    const { dialog, onCommand, onChange } = preview();
    expect(dialog.getByRole('group', { name: 'Север' })).not.toHaveTextContent('игрок 2');
    fireEvent.click(within(dialog.getByRole('group', { name: 'Юг' })).getByRole('button', { name: /Юг · игрок 1/ }));
    expect(onCommand).toHaveBeenCalledWith([{ track_id: 2, cuts: [], parts: [{ player_id: 'p9' }] }]);
    expect(onChange).not.toHaveBeenCalled();
    expect(await screen.findByRole('dialog', { name: 'Кадры 2:50–2:55' })).toBeInTheDocument();
  });

  it('blocks overlapping opponents and opens per-frame editing without changing anything', () => {
    const { dialog, onCommand, onPaint, onChange } = preview(true);
    fireEvent.keyDown(window, { shiftKey: true, code: 'Digit1', key: '!' });
    expect(dialog.getByText(/мешает фрагмент 0:00–2:30/)).toBeInTheDocument();
    fireEvent.click(dialog.getByRole('button', { name: 'Разметить по кадрам' }));
    expect(onPaint).toHaveBeenCalledWith(expect.objectContaining({ trackIds: [2] }));
    expect(onChange).not.toHaveBeenCalled();
    expect(onCommand).not.toHaveBeenCalled();
  });

  it('keeps the same tile open and explains a failed team change', async () => {
    const { dialog, onCommand } = preview();
    onCommand.mockRejectedValueOnce(Error('Повторите попытку'));
    fireEvent.click(dialog.getByRole('button', { name: /Юг · игрок 1/ }));
    expect(await dialog.findByRole('alert')).toHaveTextContent('Повторите попытку');
    expect(screen.getByRole('dialog', { name: 'Кадры 0:50–1:30' })).toBeInTheDocument();
  });
});
