import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { GlimpseDialog } from './CandidateGlimpse';
import { smallRun } from './identityFixtures';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

function pendingFrames() {
  const calls: { url: string; signal: AbortSignal; finish: () => void }[] = [];
  vi.stubGlobal(
    'fetch',
    (url: string, init: RequestInit) =>
      new Promise<Response>((resolve) => {
        calls.push({
          url,
          signal: init.signal as AbortSignal,
          finish: () => resolve(Response.json({ frames: [{ at_s: 2, image: 'data:image/jpeg;base64,YQ==' }] })),
        });
      }),
  );
  return calls;
}

describe('frame review under load', () => {
  it('keeps scrolling inside the preview until it closes, even when the frames fit', () => {
    pendingFrames();
    const { unmount } = render(<GlimpseDialog run={smallRun} title="Кадры" trackIds={[3]} onClose={() => {}} />);
    const dialog = screen.getByRole('dialog');
    const backdrop = dialog.parentElement as HTMLElement;
    expect(fireEvent.wheel(backdrop, { deltaY: 100 })).toBe(false);
    expect(fireEvent.wheel(dialog, { deltaY: 100 })).toBe(false);
    expect(fireEvent.keyDown(document.activeElement as HTMLElement, { key: 'PageDown' })).toBe(false);
    Object.defineProperty(dialog, 'scrollHeight', { value: 800 });
    Object.defineProperty(dialog, 'clientHeight', { value: 500 });
    expect(fireEvent.wheel(dialog, { deltaY: 100 })).toBe(true);
    unmount();
    expect(fireEvent.wheel(document.body, { deltaY: 100 })).toBe(true);
  });

  it('skips tiles passed over quickly, without starting a video seek', async () => {
    vi.useFakeTimers();
    const calls = pendingFrames();
    const { unmount } = render(<GlimpseDialog run={smallRun} title="Кадры" trackIds={[3]} onClose={() => {}} />);
    unmount();
    await act(() => vi.advanceTimersByTimeAsync(1000));
    expect(calls).toHaveLength(0);
  });

  it('loads one fragment at a time in playback order and cancels outstanding work on close', async () => {
    const calls = pendingFrames();
    const props = { run: { ...smallRun, id: 'close' }, title: 'Кадры', trackIds: [2, 1], onClose: () => {} };
    const first = render(<GlimpseDialog {...props} />);
    await waitFor(() => expect(calls.length).toBeGreaterThan(0));
    expect(calls.map((c) => c.url)).toEqual(['/api/v1/matches/match/analysis/runs/close/track-glimpse/1']);
    first.unmount();
    expect(calls[0].signal.aborted).toBe(true);
    await act(async () => calls[0].finish());
    expect(calls).toHaveLength(1);

    // Reopening retries unfinished work. Completed images remain available without a second seek.
    const second = render(<GlimpseDialog {...props} />);
    await waitFor(() => expect(calls).toHaveLength(2));
    await act(async () => calls[1].finish());
    expect(await screen.findByRole('img', { name: /Фрагмент 1,/ })).toBeVisible();
    await waitFor(() => expect(calls[2].url).toMatch(/track-glimpse\/2$/));
    second.unmount();
    expect(calls[2].signal.aborted).toBe(true);
    render(<GlimpseDialog {...props} trackIds={[1]} />);
    expect(screen.getByRole('img', { name: /Фрагмент 1,/ })).toBeVisible();
    expect(calls).toHaveLength(3);
  });

  it('does not pull the page back to the opener on close', () => {
    pendingFrames();
    render(<button type="button">Открыть</button>);
    const opener = screen.getByRole('button');
    opener.focus();
    const focus = vi.spyOn(opener, 'focus');
    const { unmount } = render(<GlimpseDialog run={smallRun} title="Кадры" trackIds={[5]} onClose={() => unmount()} />);
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(opener).toHaveFocus();
    expect(focus).toHaveBeenCalledWith({ preventScroll: true });
  });
});
