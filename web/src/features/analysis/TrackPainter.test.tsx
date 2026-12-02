import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { useState } from 'react';
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';

vi.mock('../../api/client', async () => {
  const actual = await vi.importActual<typeof import('../../api/client')>('../../api/client');
  return { ...actual, api: vi.fn() };
});

import { api } from '../../api/client';
import { ConflictsPanel } from './ConflictsPanel';
import { IdentityReview } from './IdentityReview';
import { openTools, smallRun } from './identityFixtures';
import { TrackPainter } from './TrackPainter';

const run = smallRun as unknown as AnalysisRun;

beforeAll(() => {
  // В jsdom нет PointerEvent: у MouseEvent есть button и shiftKey, которых достаточно раскраске.
  if (!('PointerEvent' in window))
    Object.defineProperty(window, 'PointerEvent', { value: class extends MouseEvent {}, configurable: true });
});

// Кадры трека каждые 5 с от начала до конца трека.
beforeEach(() => {
  vi.mocked(api).mockReset();
  vi.mocked(api).mockImplementation(async (path: string) => {
    const id = Number(/track-paint-frames\/(\d+)/.exec(path)?.[1]);
    const track = run.tracks.find((t) => t.track_id === id);
    if (!track) return null;
    const [from, to] = [track.intervals[0][0], track.intervals[track.intervals.length - 1][1]];
    const frames = Array.from({ length: Math.floor((to - from) / 5) + 1 }, (_, i) => ({
      at_s: from + i * 5,
      image: 'data:image/jpeg;base64,AA==',
    }));
    return { frames, step_s: 5 };
  });
});

function frame(time: string) {
  return screen.getByRole('button', { name: new RegExp(`^Кадр ${time}`) });
}

function Painter({
  trackIds,
  start = [],
  onCommand = vi.fn(async () => {}),
  onDraft = vi.fn(),
}: {
  trackIds: number[];
  start?: AnalysisAssignment[];
  onCommand?: (tracks: unknown) => Promise<unknown>;
  onDraft?: (next: AnalysisAssignment[]) => void;
}) {
  return (
    <TrackPainter
      run={run}
      panes={[{ trackIds }]}
      assignments={start}
      sideMap={run.side_map}
      absent={[]}
      team="A"
      disabled={false}
      onDraft={onDraft}
      onCommand={onCommand}
    />
  );
}

describe('раскраска кадров', () => {
  it('кадры закрашены текущей подписью; кисть с клавиши, провод и Shift-диапазон режут трек', async () => {
    const onCommand = vi.fn(async () => {});
    render(<Painter trackIds={[1]} start={[{ track_id: 1, player_id: 'p1' }]} onCommand={onCommand} />);
    await screen.findByRole('button', { name: /^Кадр 0:00,0/ });
    expect(frame('0:20,0')).toHaveAttribute('aria-label', 'Кадр 0:20,0, №7');
    // Клавиша 2 — второй игрок своей команды, Shift + 1 — первый игрок другой команды.
    fireEvent.keyDown(window, { key: '2', code: 'Digit2' });
    fireEvent.pointerDown(frame('0:20,0'), { button: 0 });
    fireEvent.pointerUp(window);
    fireEvent.pointerDown(frame('0:35,0'), { button: 0, shiftKey: true });
    fireEvent.pointerUp(window);
    fireEvent.keyDown(window, { key: '!', code: 'Digit1', shiftKey: true });
    fireEvent.pointerDown(frame('0:40,0'), { button: 0 });
    fireEvent.pointerUp(window);
    expect(screen.getByLabelText('Итог раскраски')).toHaveTextContent(
      'Трек 1: 0:00,0–0:17,5 №7 Север · игрок 1 · 0:17,5–0:37,5 Север · игрок 2 · 0:37,5–0:40,0 Юг · игрок 1',
    );
    fireEvent.click(screen.getByRole('button', { name: /Сохранить и дальше/ }));
    await waitFor(() => expect(onCommand).toHaveBeenCalledTimes(1));
    expect(onCommand).toHaveBeenCalledWith([
      { track_id: 1, cuts: [17.5, 37.5], parts: [{ player_id: 'p1' }, { player_id: 'p2' }, { player_id: 'p9' }] },
    ]);
  });

  it('весь трек одним игроком своей команды — решение черновика, без команды сервера', async () => {
    const onDraft = vi.fn();
    const onCommand = vi.fn(async () => {});
    render(<Painter trackIds={[2]} onDraft={onDraft} onCommand={onCommand} />);
    await screen.findByRole('button', { name: /^Кадр 0:50,0/ });
    fireEvent.pointerDown(frame('0:50,0'), { button: 0 });
    expect(screen.getByRole('status')).toHaveTextContent('Сначала выберите кисть.');
    fireEvent.keyDown(window, { key: '1', code: 'Digit1' });
    fireEvent.click(screen.getByRole('button', { name: /Весь фрагмент — №7 Север · игрок 1/ }));
    fireEvent.keyDown(window, { key: 'Enter', code: 'Enter' });
    await waitFor(() => expect(onDraft).toHaveBeenCalledWith([{ track_id: 2, player_id: 'p1' }]));
    expect(onCommand).not.toHaveBeenCalled();
  });

  it('другой игрок соперника и «не игрок» становятся частями со стороной и причиной', async () => {
    const onCommand = vi.fn(async () => {});
    render(<Painter trackIds={[1]} onCommand={onCommand} />);
    await screen.findByRole('button', { name: /^Кадр 0:00,0/ });
    fireEvent.keyDown(window, { key: 'c', code: 'KeyC' });
    fireEvent.pointerDown(frame('0:00,0'), { button: 0 });
    fireEvent.pointerMove(window, { clientX: 0, clientY: 0 });
    fireEvent.pointerUp(window);
    fireEvent.keyDown(window, { key: 'ч', code: 'KeyX' });
    fireEvent.pointerDown(frame('0:25,0'), { button: 0 });
    fireEvent.pointerDown(frame('0:40,0'), { button: 0, shiftKey: true });
    fireEvent.pointerUp(window);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /Сохранить и дальше/ }));
    });
    expect(onCommand).toHaveBeenCalledWith([
      { track_id: 1, cuts: [2.5, 22.5], parts: [{ side: 'away' }, {}, { excluded_reason: 'Не игрок матча' }] },
    ]);
  });
});

function Conflicts() {
  // Треки 1 (0:00–0:40) и 3 (0:00–0:30) у одного игрока: пересечение 30 с.
  const [assignments, setAssignments] = useState<AnalysisAssignment[]>([
    { track_id: 1, player_id: 'p1' },
    { track_id: 3, player_id: 'p1' },
  ]);
  return (
    <ConflictsPanel
      run={run}
      assignments={assignments}
      sideMap={run.side_map}
      absent={[]}
      disabled={false}
      onDraft={setAssignments}
      onCommand={async () => {}}
    />
  );
}

describe('вкладка «Конфликты»', () => {
  it('показывает оба трека рядом и после перекраски дубля считает конфликт решённым', async () => {
    render(<Conflicts />);
    expect(screen.getByText(/в двух треках одновременно, 0:00–0:30/)).toBeInTheDocument();
    expect(screen.getByRole('status', { name: 'Конфликты' })).toHaveTextContent('Конфликт 1 из 1 · решено 0');
    await screen.findAllByRole('button', { name: /^Кадр 0:00,0/ });
    expect(screen.getByText(/Останется пересечение одного игрока: 30 с/)).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'x', code: 'KeyX' });
    expect(screen.getByText(/^Трек 3 ·/)).toBeInTheDocument();
    fireEvent.click(screen.getAllByRole('button', { name: /Весь фрагмент — не игрок/ })[1]);
    expect(screen.getByText('Пересечения игрока после сохранения не будет.')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Сохранить и дальше/ }));
    expect(await screen.findByLabelText('Конфликт решён')).toHaveTextContent('решён');
    expect(screen.getByRole('status', { name: 'Конфликты' })).toHaveTextContent('решено 1');
  });
});

describe('пересечение с треком вне раскраски', () => {
  it('«Показать трек рядом» открывает тот трек в той же раскраске, и пару можно сохранить вместе', async () => {
    // Трек 3 (0:00–0:30) у p1. Красим трек 1 (0:00–0:40) в p1 — новое назначение, сохранить нельзя.
    const onCommand = vi.fn(async () => {});
    const onDraft = vi.fn();
    render(
      <Painter trackIds={[1]} start={[{ track_id: 3, player_id: 'p1' }]} onCommand={onCommand} onDraft={onDraft} />,
    );
    await screen.findByRole('button', { name: /^Кадр 0:00,0/ });
    fireEvent.keyDown(window, { key: '1', code: 'Digit1' });
    fireEvent.click(screen.getByRole('button', { name: /Весь фрагмент — №7 Север/ }));
    expect(screen.getByRole('alert')).toHaveTextContent('№7 Север · игрок 1 в 0:00–0:30 ещё и в треке 3');
    expect(screen.getByRole('button', { name: /^Сохранить и дальше/ })).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Показать трек 3 рядом' }));
    await screen.findByText(/^Трек 3 ·/);
    expect(screen.getByText('Трек 1', { selector: '.paint-pane > div' })).toBeInTheDocument();
    expect(screen.getByText(/Останется пересечение одного игрока: 30 с/)).toBeInTheDocument();
    // Трек 3 — дубль: «не игрок» целиком; пересечения нет, сохраняются оба трека.
    fireEvent.keyDown(window, { key: 'x', code: 'KeyX' });
    fireEvent.click(screen.getAllByRole('button', { name: /Весь фрагмент — не игрок/ })[1]);
    expect(screen.getByText('Пересечения игрока после сохранения не будет.')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /^Сохранить и дальше/ }));
    await waitFor(() =>
      expect(onDraft).toHaveBeenCalledWith([
        { track_id: 1, player_id: 'p1' },
        { track_id: 3, excluded_reason: 'Не игрок матча' },
      ]),
    );
  });

  it('пересечение, которое было до раскраски, не мешает сохранить', async () => {
    const onDraft = vi.fn();
    render(
      <Painter
        trackIds={[1]}
        start={[
          { track_id: 1, player_id: 'p1' },
          { track_id: 3, player_id: 'p1' },
        ]}
        onDraft={onDraft}
      />,
    );
    await screen.findByRole('button', { name: /^Кадр 0:00,0/ });
    expect(screen.getByText(/Так было и до раскраски, сохранить можно/)).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Delete', code: 'Delete' });
    fireEvent.pointerDown(frame('0:40,0'), { button: 0 });
    expect(frame('0:40,0')).toHaveAttribute('aria-label', 'Кадр 0:40,0');
    expect(screen.getByRole('button', { name: /^Сохранить и дальше/ })).toBeEnabled();
  });
});

describe('раскраска в разметке', () => {
  it('«Раскрасить» у плитки сетки открывает раскраску, а разрез уходит одной командой', async () => {
    const onPaint = vi.fn(async () => run);
    sessionStorage.clear();
    render(<IdentityReview run={run} actorId="paint" editable onSave={vi.fn()} onPaint={onPaint} />);
    openTools();
    fireEvent.click(screen.getByRole('button', { name: 'Сетка' }));
    expect(screen.getByRole('button', { name: /^Конфликты · 0/ })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Раскрасить кадры фрагмента 0:00–0:40' }));
    await screen.findByRole('button', { name: /^Кадр 0:00,0/ });
    expect(screen.getByRole('region', { name: 'Сетка разметки', hidden: true }).closest('[hidden]')).not.toBeNull();
    fireEvent.keyDown(window, { key: '1', code: 'Digit1' });
    fireEvent.pointerDown(frame('0:00,0'), { button: 0 });
    fireEvent.pointerDown(frame('0:15,0'), { button: 0, shiftKey: true });
    fireEvent.keyDown(window, { key: '!', code: 'Digit1', shiftKey: true });
    fireEvent.pointerDown(frame('0:20,0'), { button: 0 });
    fireEvent.pointerDown(frame('0:40,0'), { button: 0, shiftKey: true });
    fireEvent.pointerUp(window);
    fireEvent.keyDown(window, { key: 'Enter', code: 'Enter' });
    await waitFor(() => expect(onPaint).toHaveBeenCalledTimes(1));
    expect(onPaint).toHaveBeenCalledWith(
      [{ track_id: 1, cuts: [17.5], parts: [{ player_id: 'p1' }, { player_id: 'p9' }] }],
      expect.objectContaining({ side_map: run.side_map }),
    );
    await waitFor(() => expect(screen.queryByRole('region', { name: 'Раскраска кадров' })).not.toBeInTheDocument());
  });
});
