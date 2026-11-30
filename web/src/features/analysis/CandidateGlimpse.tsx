import { type ReactNode, useEffect, useState } from 'react';
import { api } from '../../api/client';
import type { AnalysisRun } from '../../api/domain';
import type { components } from '../../api/types';
import { Modal } from '../../components/ui';
import { clock } from './candidates';
import { cutTime } from './TrackFramePicker';

type Glimpse = components['schemas']['TrackGlimpse'];
type Track = AnalysisRun['tracks'][number];
const PLACES = ['начало', 'середина', 'конец'];

// Кадры трека не меняются, пока не меняются его отрезки: запрос по номеру и отрезкам кешируется, чтобы листание
// плиток и заранее загруженная следующая плитка не ждали сервер повторно.
const cache = new Map<string, Promise<Glimpse | null>>();
const CACHE_SIZE = 120;
function glimpseOf(run: AnalysisRun, track: Track): Promise<Glimpse | null> {
  const key = `${run.id}:${track.track_id}:${JSON.stringify(track.intervals)}`;
  let found = cache.get(key);
  if (!found) {
    found = api<Glimpse | null>(`/matches/${run.match_id}/analysis/runs/${run.id}/track-glimpse/${track.track_id}`);
    found.catch(() => cache.delete(key));
    cache.set(key, found);
    if (cache.size > CACHE_SIZE) cache.delete(cache.keys().next().value as string);
  }
  return found;
}

const seconds = (s: number) => `${s < 10 ? s.toFixed(1).replace('.', ',') : Math.round(s)} с`;
const spanOf = (t: Track) => [t.intervals[0]?.[0] ?? 0, t.intervals[t.intervals.length - 1]?.[1] ?? 0] as const;

function TrackGlimpseRow({ run, track }: { run: AnalysisRun; track: Track }) {
  const [glimpse, setGlimpse] = useState<Glimpse | null | 'failed'>();
  useEffect(() => {
    let alive = true;
    setGlimpse(undefined);
    glimpseOf(run, track).then(
      (value) => alive && setGlimpse(value),
      () => alive && setGlimpse('failed'),
    );
    return () => {
      alive = false;
    };
  }, [run, track]);
  const [from, to] = spanOf(track);
  const observed = track.intervals.reduce((s, [a, b]) => s + b - a, 0);
  const frames = glimpse && glimpse !== 'failed' ? glimpse.frames : [];
  return (
    <li className="glimpse-track">
      <h3>
        Фрагмент {track.track_id}{' '}
        <span className="muted small num">
          {clock(from)}–{clock(to)} · {seconds(observed)}
        </span>
      </h3>
      {glimpse === undefined ? (
        <ol className="glimpse-frames loading" aria-label={`Кадры фрагмента ${track.track_id} загружаются`}>
          {PLACES.map((place) => (
            <li key={place}>
              <span className="glimpse-skeleton" />
              <span className="muted small">{place}</span>
            </li>
          ))}
        </ol>
      ) : !frames.length ? (
        <p className="muted small">Кадры недоступны: нет записи или рамок трека.</p>
      ) : (
        <ol className="glimpse-frames" aria-label={`Кадры фрагмента ${track.track_id}`}>
          {frames.map((frame, i) => (
            <li key={frame.at_s}>
              <img src={frame.image} alt={`Фрагмент ${track.track_id}, ${cutTime(frame.at_s)}`} />
              <span className="muted small num">
                {frames.length === PLACES.length ? `${PLACES[i]} · ` : ''}
                {cutTime(frame.at_s)}
              </span>
            </li>
          ))}
        </ol>
      )}
    </li>
  );
}

// Стык двух соседних фрагментов: пауза между ними или перекрытие — здесь чаще всего склейка ошибается.
function Seam({ before, after }: { before: Track; after: Track }) {
  const gap = spanOf(after)[0] - spanOf(before)[1];
  return (
    <li className={`glimpse-seam${gap < 0 ? ' overlap' : ''}`} aria-label="Стык фрагментов">
      {gap < 0 ? `Склейка с перекрытием ${seconds(-gap)}` : `Склейка · пауза ${seconds(gap)}`} — сравните конец{' '}
      {before.track_id} и начало {after.track_id}
    </li>
  );
}

// Быстрый просмотр: начало, середина и конец каждого фрагмента по времени — видно, один ли человек на всей
// склейке (неверная склейка или подмена внутри трека). Листание и назначение — снаружи, через props.
export function GlimpseDialog({
  run,
  trackIds,
  title,
  status,
  actions,
  hint,
  prefetch = [],
  onPrev,
  onNext,
  onClose,
}: {
  run: AnalysisRun;
  trackIds: number[];
  title: string;
  status?: ReactNode;
  actions?: ReactNode;
  hint?: string;
  /** Треки следующей плитки: их кадры загружаются заранее. */
  prefetch?: number[];
  onPrev?: () => void;
  onNext?: () => void;
  onClose: () => void;
}) {
  const byId = new Map(run.tracks.map((t) => [t.track_id, t]));
  const tracks = trackIds
    .map((id) => byId.get(id))
    .filter((t): t is Track => !!t)
    .sort((a, b) => spanOf(a)[0] - spanOf(b)[0]);
  const prefetchKey = prefetch.join(',');
  // biome-ignore lint/correctness/useExhaustiveDependencies: заранее грузим, только когда меняется следующая плитка
  useEffect(() => {
    for (const id of prefetch) {
      const track = byId.get(id);
      if (track) void glimpseOf(run, track).catch(() => undefined);
    }
  }, [run, prefetchKey]);
  return (
    <Modal title={title} className="glimpse" onClose={onClose}>
      {(status || onPrev || onNext) && (
        <div className="glimpse-head">
          <span className="muted small">{status}</span>
          {(onPrev || onNext) && (
            <div className="row">
              <button type="button" disabled={!onPrev} onClick={onPrev} aria-label="Предыдущая плитка">
                ← <span className="glimpse-key-text">Предыдущая</span>
              </button>
              <button type="button" disabled={!onNext} onClick={onNext} aria-label="Следующая плитка">
                <span className="glimpse-key-text">Следующая</span> →
              </button>
            </div>
          )}
        </div>
      )}
      <ol className="glimpse-tracks">
        {tracks.flatMap((track, i) => [
          ...(i > 0 ? [<Seam key={`seam-${track.track_id}`} before={tracks[i - 1]} after={track} />] : []),
          <TrackGlimpseRow key={track.track_id} run={run} track={track} />,
        ])}
      </ol>
      {actions && (
        <div className="glimpse-actions" role="group" aria-label="Назначить плитку">
          {actions}
        </div>
      )}
      {hint && <p className="muted small">{hint}</p>}
    </Modal>
  );
}
