import { useEffect, useRef, useState } from 'react';
import { api } from '../../api/client';
import type { components } from '../../api/types';
import { clock } from './candidates';

type Frame = components['schemas']['ReviewFrame'];
type FramePage = components['schemas']['ReviewFramePage'];

export function cutTime(seconds: number) {
  const ms = Math.round(seconds * 1000);
  const fraction = ms % 1000;
  return fraction ? `${clock(Math.floor(ms / 1000))},${String(fraction).padStart(3, '0')}` : clock(ms / 1000);
}

export function TrackFramePicker({
  url,
  boundaries,
  disabled,
  onBoundary,
}: {
  url: string;
  /** Отмеченные разрезы: кадр разреза — первый кадр следующей части. */
  boundaries: number[];
  disabled: boolean;
  /** Поставить разрез перед кадром или снять уже поставленный. */
  onBoundary: (at: number) => void;
}) {
  const [query, setQuery] = useState<{ dense: boolean; page: number; near_s?: number }>({ dense: false, page: 1 });
  const [result, setResult] = useState<FramePage | null>();
  const [selected, setSelected] = useState<number>();
  const [failed, setFailed] = useState(false);
  const [retry, setRetry] = useState(0);
  const activeFrame = useRef<HTMLButtonElement>(null);
  const restoreFocus = useRef(false);
  useEffect(() => {
    const controller = new AbortController();
    const params = new URLSearchParams({ page: String(query.page), dense: String(query.dense) });
    if (query.near_s !== undefined) params.set('near_s', String(query.near_s));
    setResult(undefined);
    setFailed(false);
    api<FramePage | null>(`${url}?${params}`, { signal: controller.signal }).then(
      (frames) => {
        if (!controller.signal.aborted) setResult(frames);
      },
      () => {
        if (!controller.signal.aborted) setFailed(true);
      },
    );
    return () => controller.abort();
  }, [url, query, retry]);
  useEffect(() => {
    if (result?.frames.length && restoreFocus.current) {
      activeFrame.current?.focus({ preventScroll: true });
      restoreFocus.current = false;
    }
  }, [result]);

  if (failed) {
    return (
      <div className="row wrap">
        <p role="status">Не удалось загрузить раскадровку.</p>
        <button type="button" onClick={() => setRetry((attempt) => attempt + 1)}>
          Загрузить заново
        </button>
      </div>
    );
  }
  if (result === undefined) return <p role="status">Загружаем кадры трека…</p>;
  if (!result?.frames?.length) return <p role="status">Кадры трека недоступны. Откройте исходное видео ниже.</p>;

  const frames = result.frames;
  const match = frames.findIndex((frame) => frame.at_s === selected);
  const index = Math.max(0, match);
  const current = frames[index];
  const previous = frames[index - 1] ?? result.previous;
  const dense = query.dense;
  const first = frames[0];
  const last = frames[frames.length - 1];
  const isCut = (time: number) => boundaries.includes(time);

  function pick(frame: Frame) {
    setSelected(frame.at_s);
    if (!dense) {
      restoreFocus.current = true;
      setQuery({ page: 1, dense: true, near_s: frame.at_s });
    }
  }

  function go(page: number) {
    setSelected(undefined);
    restoreFocus.current = true;
    setQuery({ dense, page });
  }

  return (
    <section className="track-frames" aria-label="Раскадровка трека">
      <p className="small">
        {dense
          ? 'Найдите первый кадр, где в жёлтой рамке другой игрок, и поставьте разрез. Разрезов может быть несколько.'
          : 'Нажмите на кадр, чтобы увидеть соседние кадры.'}
      </p>
      {dense && (
        <div className="track-frame-comparison">
          <figure>
            {previous ? (
              <img src={previous.image} alt="Предыдущий кадр с рамкой трека" />
            ) : (
              <span className="track-frame-empty">Начало трека</span>
            )}
            <figcaption>
              {isCut(current.at_s) ? 'До разреза' : 'Предыдущий кадр'} {previous && `· ${cutTime(previous.at_s)}`}
            </figcaption>
          </figure>
          <figure>
            <img src={current.image} alt="Выбранный кадр с рамкой трека" />
            <figcaption>
              {isCut(current.at_s) ? 'После разреза' : 'Выбранный кадр'} · {cutTime(current.at_s)}
            </figcaption>
          </figure>
        </div>
      )}
      <ul className="track-frame-grid">
        {frames.map((frame) => (
          <li key={frame.at_s}>
            <button
              ref={current === frame ? activeFrame : undefined}
              type="button"
              aria-pressed={dense ? current === frame : undefined}
              onClick={() => pick(frame)}
            >
              <img src={frame.image} alt="" decoding="async" />
              <span className="num">{cutTime(frame.at_s)}</span>
              {isCut(frame.at_s) && <span className="track-frame-cut">Разрез</span>}
            </button>
          </li>
        ))}
      </ul>
      <div className="row wrap track-frame-pages">
        {dense && (
          <button
            type="button"
            onClick={() => {
              restoreFocus.current = true;
              setQuery({ dense: false, page: 1, near_s: current.at_s });
            }}
          >
            К обзору трека
          </button>
        )}
        <button type="button" disabled={result.page <= 1} onClick={() => go(result.page - 1)}>
          Предыдущие кадры
        </button>
        <button type="button" disabled={result.page >= result.pages} onClick={() => go(result.page + 1)}>
          Следующие кадры
        </button>
        <span className="muted small num">
          {cutTime(first.at_s)}–{cutTime(last.at_s)} · {result.page} из {result.pages}
        </span>
      </div>
      {dense && (
        <button
          className={boundaries.length ? undefined : 'primary'}
          type="button"
          disabled={disabled || !previous}
          onClick={() => onBoundary(current.at_s)}
        >
          {isCut(current.at_s) ? 'Убрать разрез перед этим кадром' : 'Разрезать перед этим кадром'}
        </button>
      )}
    </section>
  );
}
