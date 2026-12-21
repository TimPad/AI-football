import { act, fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import type { AnalysisRun } from '../../api/domain';
import { smallRun } from './identityFixtures';
import { TrackThumb } from './TrackThumb';

const run = smallRun as unknown as AnalysisRun;
const whole = run.tracks[0];

describe('track thumbnail', () => {
  it('only requests a thumbnail when the tile stays in view, including after scrolling back', () => {
    vi.useFakeTimers();
    let visible: (on: boolean) => void;
    vi.stubGlobal(
      'IntersectionObserver',
      class {
        constructor(callback: (entries: { isIntersecting: boolean }[]) => void) {
          visible = (on) => callback([{ isIntersecting: on }]);
        }
        observe() {}
        disconnect() {}
      },
    );
    try {
      render(<TrackThumb run={run} track={whole} className="tile" />);
      const image = screen.getByRole('img');
      expect(image).not.toHaveAttribute('src');
      act(() => {
        visible(true);
        visible(false);
        vi.advanceTimersByTime(500);
      });
      expect(image).not.toHaveAttribute('src');
      act(() => {
        visible(true);
        vi.advanceTimersByTime(500);
      });
      expect(image).toHaveAttribute('src', '/api/v1/matches/match/analysis/runs/run/thumbs/1');
    } finally {
      vi.unstubAllGlobals();
      vi.useRealTimers();
    }
  });

  it('asks the server for a split part even without a package frame and falls back on error', () => {
    render(<TrackThumb run={run} track={{ ...whole, track_id: 40, thumb: null, split_from: 1 }} />);
    const image = screen.getByRole('img', { name: 'Фрагмент 40' });
    expect(image).toHaveAttribute('src', '/api/v1/matches/match/analysis/runs/run/thumbs/40');
    fireEvent.error(image);
    expect(screen.getByText('Кадр недоступен')).toBeInTheDocument();
  });

  it('shows the placeholder for a whole track without a package frame', () => {
    render(<TrackThumb run={run} track={{ ...whole, thumb: null, split_from: null }} />);
    expect(screen.queryByRole('img')).not.toBeInTheDocument();
    expect(screen.getByText('Кадр недоступен')).toBeInTheDocument();
  });
});
