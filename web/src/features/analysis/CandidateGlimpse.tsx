import { type ReactNode, useEffect, useMemo, useState } from 'react';
import { api } from '../../api/client';
import type { AnalysisRun } from '../../api/domain';
import type { components } from '../../api/types';
import { Modal } from '../../components/ui';
import { clock } from './candidates';
import { cutTime } from './TrackFramePicker';

type Glimpse = components['schemas']['TrackGlimpse'];
type Track = AnalysisRun['tracks'][number];
const PLACES = ['начало', 'середина', 'конец'];

// В кеш попадают только готовые кадры. Прерванный запрос нельзя переиспользовать при повторном открытии.
const cache = new Map<string, Glimpse>();
const CACHE_SIZE = 120;
const OPEN_DELAY_MS = 120;
type Preview = Glimpse | null | 'failed';

const seconds = (s: number) => `${s < 10 ? s.toFixed(1).replace('.', ',') : Math.round(s)} с`;
const spanOf = (t: Track) => [t.intervals[0]?.[0] ?? 0, t.intervals[t.intervals.length - 1]?.[1] ?? 0] as const;

function TrackGlimpseRow({ track, glimpse }: { track: Track; glimpse?: Preview }) {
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
              <img decoding="async" src={frame.image} alt={`Фрагмент ${track.track_id}, ${cutTime(frame.at_s)}`} />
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

type Row = { track: Track; url: string; key: string };

function GlimpseTracks({ rows }: { rows: Row[] }) {
  const [results, setResults] = useState(
    () => new Map<string, Preview | undefined>(rows.map(({ key }) => [key, cache.get(key)])),
  );
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    // Одна перемотка видео за раз. При смене плитки не начинаем чтение остальных фрагментов.
    async function load() {
      for (const { key, url } of rows) {
        if (signal.aborted) return;
        if (cache.has(key)) continue;
        let value: Preview;
        try {
          value = await api<Glimpse | null>(url, { signal: AbortSignal.any([signal, AbortSignal.timeout(30000)]) });
        } catch {
          value = 'failed';
        }
        if (signal.aborted) return;
        if (value && value !== 'failed') {
          cache.set(key, value);
          if (cache.size > CACHE_SIZE) cache.delete(cache.keys().next().value as string);
        }
        setResults((previous) => new Map(previous).set(key, value));
      }
    }
    const timer = window.setTimeout(load, OPEN_DELAY_MS);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [rows]);
  return (
    <ol className="glimpse-tracks">
      {rows.flatMap(({ track, key }, i) => [
        ...(i > 0 ? [<Seam key={`seam-${track.track_id}`} before={rows[i - 1].track} after={track} />] : []),
        <TrackGlimpseRow key={key} track={track} glimpse={results.get(key)} />,
      ])}
    </ol>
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
  onPrev?: () => void;
  onNext?: () => void;
  onClose: () => void;
}) {
  const byId = useMemo(() => new Map(run.tracks.map((t) => [t.track_id, t])), [run.tracks]);
  const rows = useMemo(
    () =>
      trackIds
        .map((id) => byId.get(id))
        .filter((t): t is Track => !!t)
        .sort((a, b) => spanOf(a)[0] - spanOf(b)[0])
        .map((track) => {
          const url = `/matches/${run.match_id}/analysis/runs/${run.id}/track-glimpse/${track.track_id}`;
          return { track, url, key: `${url}:${JSON.stringify(track.intervals)}` };
        }),
    [byId, trackIds, run.match_id, run.id],
  );
  return (
    <Modal title={title} className="glimpse" localScroll onClose={onClose}>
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
      <GlimpseTracks key={rows.map((row) => row.key).join('|')} rows={rows} />
      {hint && <p className="muted small">{hint}</p>}
      {actions && (
        <div className="glimpse-actions" role="group" aria-label="Назначить плитку">
          {actions}
        </div>
      )}
    </Modal>
  );
}
