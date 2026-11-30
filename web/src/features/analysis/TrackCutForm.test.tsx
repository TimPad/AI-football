import { fireEvent, render, screen, within } from '@testing-library/react';
import { expect, it, vi } from 'vitest';
import { TrackCutForm } from './TrackCutForm';

it('shows the surrounding pictures and saves the selected frame timestamp', async () => {
  const image = 'data:image/jpeg;base64,AA==';
  const overview = { frames: [{ at_s: 363.125667, image }], previous: null, page: 1, pages: 2 };
  const dense = { ...overview, previous: { at_s: 363.092334, image } };
  const fetchFrames = vi
    .spyOn(globalThis, 'fetch')
    .mockImplementation(async (url) => Response.json(String(url).includes('dense=true') ? dense : overview));
  const onCut = vi.fn();
  try {
    render(
      <TrackCutForm
        intervals={[[361, 366]]}
        framesUrl="/frames"
        videoUrl="/local-preview.mp4"
        players={[]}
        onChooseVideo={vi.fn()}
        disabled={false}
        onCut={onCut}
      />,
    );
    expect(screen.getByRole('button', { name: 'Сохранить разрез' })).toBeDisabled();
    expect(screen.queryByLabelText('Исходная запись матча')).not.toBeInTheDocument();
    const panel = await screen.findByRole('region', { name: 'Раскадровка трека' });
    fireEvent.click(within(panel).getByRole('button', { name: '6:03,126' }));
    expect(await screen.findByRole('img', { name: 'Предыдущий кадр с рамкой трека' })).toHaveAttribute('src', image);
    expect(screen.getByRole('img', { name: 'Выбранный кадр с рамкой трека' })).toHaveAttribute('src', image);
    fireEvent.click(screen.getByRole('button', { name: 'Разрезать перед этим кадром' }));
    expect(onCut).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Убрать разрез перед этим кадром' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Сохранить разрез' }));
    expect(onCut).toHaveBeenCalledWith([363.125667], undefined);
  } finally {
    fetchFrames.mockRestore();
  }
});

it('sets the cut to the exact timestamp of the selected review frame', () => {
  const onCut = vi.fn();
  render(
    <TrackCutForm
      intervals={[[361, 366]]}
      frameTimes={[361.2, 363.125667, 365.8]}
      players={[]}
      onChooseVideo={vi.fn()}
      disabled={false}
      onCut={onCut}
    />,
  );

  fireEvent.click(screen.getByRole('button', { name: /6:03,126/ }));
  expect(screen.getByRole('status')).toHaveTextContent('Разрезов: 1 · частей: 2');
  expect(onCut).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Сохранить разрез' }));
  expect(onCut).toHaveBeenCalledWith([363.125667], undefined);
});

it('uses the displayed time in the player only after explicitly marking the cut', () => {
  const onCut = vi.fn();
  render(
    <TrackCutForm
      intervals={[[361, 366]]}
      videoUrl="/local-preview.mp4"
      players={[]}
      onChooseVideo={vi.fn()}
      disabled={false}
      onCut={onCut}
    />,
  );

  const video = screen.getByLabelText('Исходная запись матча') as HTMLVideoElement;
  Object.defineProperty(video, 'duration', { value: 400 });
  Object.defineProperty(video, 'readyState', { value: 2 });
  vi.spyOn(video, 'pause').mockImplementation(() => {});
  fireEvent.loadedMetadata(video);
  expect(video.currentTime).toBe(361);
  video.currentTime = 363.7;
  fireEvent.timeUpdate(video);
  expect(screen.getByRole('button', { name: 'Сохранить разрез' })).toBeDisabled();
  fireEvent.click(screen.getByRole('button', { name: 'Здесь начинается другой игрок' }));
  expect(screen.getByRole('list', { name: 'Части трека' })).toHaveTextContent('6:03,700–6:06');
  fireEvent.click(screen.getByRole('button', { name: 'Сохранить разрез' }));
  expect(onCut).toHaveBeenCalledWith([363.7], undefined);
});

it('follows the current player box and clears it when the observation is missing', async () => {
  const fetchBoxes = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
    Response.json({
      hold_s: 0.038,
      boxes: [
        [361, 0.2, 0.3, 0.25, 0.6],
        [361.04, 0.5, 0.3, 0.55, 0.6],
        [362, 0.6, 0.4, 0.65, 0.7],
      ],
    }),
  );
  try {
    render(
      <TrackCutForm
        intervals={[[361, 363]]}
        videoUrl="/local-preview.mp4"
        boxesUrl="/track-boxes/266"
        trackId={266}
        players={[]}
        onChooseVideo={vi.fn()}
        disabled={false}
        onCut={vi.fn()}
      />,
    );
    const video = screen.getByLabelText('Исходная запись матча') as HTMLVideoElement;
    Object.defineProperty(video, 'readyState', { value: 2 });
    await screen.findByText(/Жёлтая рамка показывает трек 266/);
    video.currentTime = 361.039;
    fireEvent.timeUpdate(video);
    expect(screen.getByText('Трек 266').parentElement).toHaveStyle({ left: '50%' });
    video.currentTime = 361.1;
    fireEvent.timeUpdate(video);
    expect(screen.queryByText('Трек 266')).not.toBeInTheDocument();
    video.currentTime = 362;
    fireEvent.seeked(video);
    expect(screen.getByText('Трек 266').parentElement).toHaveStyle({ left: '60%' });
  } finally {
    fetchBoxes.mockRestore();
  }
});

it('cuts a track in several places and keeps the players of untouched parts when a cut is removed', () => {
  const onCut = vi.fn();
  const players = [
    { player_id: 'p1', shirt_number: '7', display_name: 'Лебедев' },
    { player_id: 'p2', shirt_number: '9', display_name: 'Швецов' },
  ];
  render(
    <TrackCutForm
      intervals={[[361, 366]]}
      frameTimes={[361.2, 363.125667, 365.8]}
      players={players}
      onChooseVideo={vi.fn()}
      disabled={false}
      onCut={onCut}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: /6:05,800/ }));
  fireEvent.click(screen.getByRole('button', { name: /6:03,126/ }));
  const parts = screen.getByRole('list', { name: 'Части трека' });
  expect(
    within(parts)
      .getAllByRole('listitem')
      .map((item) => item.textContent),
  ).toEqual([
    expect.stringContaining('Часть 1 · 6:01–6:03,126'),
    expect.stringContaining('Часть 2 · 6:03,126–6:05,800'),
    expect.stringContaining('Часть 3 · 6:05,800–6:06'),
  ]);
  fireEvent.change(screen.getByLabelText('Игрок части 1'), { target: { value: 'p1' } });
  fireEvent.change(screen.getByLabelText('Игрок части 3'), { target: { value: 'p2' } });
  fireEvent.click(screen.getByRole('button', { name: 'Сохранить разрезы (2)' }));
  expect(onCut).toHaveBeenLastCalledWith([363.125667, 365.8], ['p1', null, 'p2']);

  // Снятый разрез сливает часть с предыдущей: игрок первой части остаётся, игрок слитой — нет.
  fireEvent.click(screen.getByRole('button', { name: 'Убрать разрез в 6:05,800' }));
  expect(screen.getByLabelText('Игрок части 1')).toHaveValue('p1');
  fireEvent.click(screen.getByRole('button', { name: 'Сохранить разрез' }));
  expect(onCut).toHaveBeenLastCalledWith([363.125667], ['p1', null]);
});
