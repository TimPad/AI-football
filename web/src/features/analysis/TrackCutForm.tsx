import { useEffect, useId, useRef, useState } from 'react';
import { clock } from './candidates';
import { cutTime, TrackFramePicker } from './TrackFramePicker';
import { TrackVideo } from './TrackVideo';

function readTime(value: string): number | null {
  const parts = /^(\d+):([0-5]\d)(?:[,.](\d{1,3}))?$/.exec(value.trim());
  if (!parts) return null;
  const seconds = Number(parts[1]) * 60 + Number(parts[2]) + Number((parts[3] ?? '').padEnd(3, '0')) / 1000;
  return Number.isFinite(seconds) ? seconds : null;
}

type Player = { player_id: string; shirt_number: string | null; display_name: string; side?: 'home' | 'away' };
/** Игрок каждой части трека по порядку времени (null — без игрока). */
export type PartPlayers = (string | null)[];
/** Столько разрезов сервер принимает за одну команду (schemas.MAX_TRACK_CUTS). */
export const MAX_TRACK_CUTS = 9;
const FIRST_PART = 'start';

export function TrackCutForm({
  intervals,
  frameTimes = [],
  framesUrl,
  boxesUrl,
  trackId,
  videoUrl,
  players,
  teams,
  sourceVideo,
  onChooseVideo,
  disabled,
  blocked,
  onCut,
}: {
  intervals: number[][];
  frameTimes?: number[] | null;
  framesUrl?: string;
  boxesUrl?: string;
  trackId?: number;
  videoUrl?: string;
  players: Player[];
  teams?: Record<string, { name: string }>;
  sourceVideo?: File;
  onChooseVideo: (file: File) => void;
  disabled: boolean;
  blocked?: boolean;
  onCut: (cuts: number[], players?: PartPlayers) => void;
}) {
  const [value, setValue] = useState('');
  const [cuts, setCuts] = useState<number[]>([]);
  // Игрок привязан к началу своей части: новый разрез не сдвигает уже выбранных игроков на соседние части.
  const [partPlayers, setPartPlayers] = useState<Record<string, string>>({});
  const [error, setError] = useState('');
  const [fallbackOpen, setFallbackOpen] = useState(false);
  const [localUrl, setLocalUrl] = useState<string>();
  const [failedVideo, setFailedVideo] = useState<string>();
  const start = intervals[0][0];
  const end = intervals[intervals.length - 1][1];
  const [position, setPosition] = useState(start);
  const visibleFrame = useRef<number>(undefined);
  const videoSrc = localUrl ?? videoUrl;
  const showVideo = videoSrc && videoSrc !== failedVideo;
  const player = useRef<HTMLVideoElement>(null);
  const field = useRef<HTMLInputElement>(null);
  const fieldId = useId();
  const hintId = useId();
  const errorId = useId();
  useEffect(() => {
    if (!sourceVideo) {
      setLocalUrl(undefined);
      return;
    }
    const objectUrl = URL.createObjectURL(sourceVideo);
    setLocalUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [sourceVideo]);

  const firstMs = Math.ceil(start * 1000);
  const lastMs = Math.floor(end * 1000);
  const min = (firstMs / 1000 > start ? firstMs : firstMs + 1) / 1000;
  const max = (lastMs / 1000 < end ? lastMs : lastMs - 1) / 1000;
  if (min > max) return <p className="muted small">Трек слишком короткий для разреза.</p>;
  const frames = (frameTimes ?? []).filter((time) => Number.isFinite(time));
  const playerOption = (p: Player) => (
    <option key={p.player_id} value={p.player_id}>
      {p.shirt_number ? `№${p.shirt_number} · ` : ''}
      {p.display_name}
    </option>
  );
  const gaps = intervals.slice(1).flatMap(([next], i) => {
    const previous = intervals[i][1];
    const middle = Math.round((previous + next) * 500) / 1000;
    return middle > previous && middle < next ? [{ previous, next, middle }] : [];
  });
  const bounds = [start, ...cuts, end];
  const parts = bounds.slice(0, -1).map((from, i) => ({
    key: i === 0 ? FIRST_PART : String(from),
    from,
    until: bounds[i + 1],
  }));
  const hasCut = (time: number) => cuts.includes(time);

  function seek(time: number) {
    const video = player.current;
    if (video && Number.isFinite(video.duration)) {
      video.pause();
      visibleFrame.current = undefined;
      video.currentTime = Math.max(0, Math.min(time, video.duration));
      setPosition(video.currentTime);
    }
  }
  function addCut(time: number) {
    setError('');
    if (!(time > start && time < end)) {
      setError('Выберите время внутри трека.');
      return;
    }
    if (hasCut(time)) return;
    if (cuts.length >= MAX_TRACK_CUTS) {
      setError(`За один раз — не больше ${MAX_TRACK_CUTS} разрезов. Сохраните эти и разрежите нужный отрезок ещё раз.`);
      return;
    }
    setCuts([...cuts, time].sort((a, b) => a - b));
  }
  function removeCut(time: number) {
    setError('');
    setCuts(cuts.filter((cut) => cut !== time));
    setPartPlayers(({ [String(time)]: _, ...rest }) => rest);
  }
  function toggleCut(time: number) {
    if (hasCut(time)) removeCut(time);
    else addCut(time);
  }
  function choose(time: number) {
    const chosen = Math.max(min, Math.min(max, time));
    toggleCut(chosen);
    seek(chosen);
  }
  function addTyped() {
    const typed = readTime(value);
    if (typed === null) {
      setError('Введите минуты и секунды, например 15:33.');
      field.current?.focus();
      return;
    }
    if (!(typed > start && typed < end)) {
      setError('Выберите время внутри трека.');
      field.current?.focus();
      return;
    }
    addCut(typed);
    setValue('');
  }

  const fallback = (
    <>
      {showVideo ? (
        <div className="track-cut-viewer">
          <TrackVideo
            key={videoSrc}
            src={videoSrc}
            boxesUrl={localUrl ? undefined : boxesUrl}
            trackId={trackId}
            intervals={intervals}
            videoRef={player}
            visibleFrame={visibleFrame}
            onReady={() => seek(cuts[cuts.length - 1] ?? start)}
            onPosition={setPosition}
            onError={() => setFailedVideo(videoSrc)}
          />
          <div className="row wrap track-video-controls">
            <button type="button" onClick={() => seek(start)}>
              К началу трека
            </button>
            <button
              type="button"
              onClick={() => seek((player.current?.currentTime ?? position) - 0.1)}
              aria-label="Назад на 0,1 секунды"
            >
              −0,1 с
            </button>
            <button
              type="button"
              onClick={() => seek((player.current?.currentTime ?? position) + 0.1)}
              aria-label="Вперёд на 0,1 секунды"
            >
              +0,1 с
            </button>
            <span className="num">Сейчас {cutTime(position)}</span>
          </div>
          <button
            className={cuts.length ? undefined : 'primary'}
            type="button"
            disabled={disabled || position <= start || position >= end}
            onClick={() => {
              const video = player.current;
              if (!video || video.seeking || video.readyState < 2) return;
              const time = visibleFrame.current ?? video.currentTime;
              if (time <= start || time >= end) return;
              video.pause();
              addCut(time);
            }}
          >
            Здесь начинается другой игрок
          </button>
        </div>
      ) : (
        <div className="track-cut-viewer">
          <label className="field track-video-file">
            <span>Открыть исходное видео с компьютера</span>
            <input
              type="file"
              accept="video/*"
              disabled={disabled}
              onChange={(e) => {
                const file = e.currentTarget.files?.[0];
                if (file) onChooseVideo(file);
              }}
            />
          </label>
          {failedVideo === localUrl && localUrl && (
            <p className="track-split-error" role="alert">
              Браузер не открыл файл. Выберите исходную запись в MP4.
            </p>
          )}
        </div>
      )}
      {frames.length > 0 && (
        <fieldset className="track-cut-marks">
          <legend className="small">Отметьте первые кадры, на которых появился другой игрок.</legend>
          <div className="row wrap">
            {frames.map((time, i) => (
              <button
                key={time}
                type="button"
                disabled={disabled || time < min || time > max}
                aria-pressed={hasCut(time)}
                onClick={() => choose(time)}
              >
                {i + 1} · {cutTime(time)}
              </button>
            ))}
          </div>
        </fieldset>
      )}
      {gaps.length > 0 && (
        <div className="track-gap-list">
          <div className="row wrap">
            {gaps.map(({ previous, next, middle }) => (
              <button
                key={next}
                type="button"
                disabled={disabled}
                aria-pressed={hasCut(middle)}
                onClick={() => choose(middle)}
              >
                Пауза {clock(previous)}–{clock(next)}
              </button>
            ))}
          </div>
        </div>
      )}
      <div className="field">
        <label htmlFor={fieldId}>Момент разреза</label>
        <div className="row">
          <input
            ref={field}
            id={fieldId}
            name="cut-time"
            type="text"
            placeholder={clock((min + max) / 2)}
            autoComplete="off"
            spellCheck={false}
            value={value}
            disabled={disabled}
            aria-invalid={!!error}
            aria-describedby={error ? `${hintId} ${errorId}` : hintId}
            onChange={(e) => {
              setValue(e.target.value);
              setError('');
            }}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                addTyped();
              }
            }}
          />
          <button type="button" disabled={disabled || !value.trim()} onClick={addTyped}>
            Добавить разрез
          </button>
        </div>
        <small className="muted" id={hintId}>
          Минуты и секунды · от {cutTime(min)} до {cutTime(max)}
        </small>
      </div>
      {error && (
        <p id={errorId} className="track-split-error small" role="alert">
          {error}
        </p>
      )}
    </>
  );

  return (
    <form
      noValidate
      aria-label="Момент смены игрока"
      onSubmit={(e) => {
        e.preventDefault();
        if (disabled || blocked) return;
        if (!cuts.length) {
          setError('Отметьте хотя бы один разрез.');
          return;
        }
        const chosen = parts.map((part) => partPlayers[part.key] || null);
        onCut(cuts, chosen.some(Boolean) ? chosen : undefined);
      }}
    >
      {framesUrl && <TrackFramePicker url={framesUrl} boundaries={cuts} disabled={disabled} onBoundary={toggleCut} />}
      {cuts.length > 0 && (
        <p className="track-cut-boundary num" role="status">
          Разрезов: {cuts.length} · частей: {parts.length}. Кадр разреза становится первым кадром следующей части.
        </p>
      )}
      {framesUrl ? (
        <details className="track-cut-fallback" onToggle={(e) => setFallbackOpen(e.currentTarget.open)}>
          <summary>Видео целиком и ввод времени</summary>
          {fallbackOpen && fallback}
        </details>
      ) : (
        fallback
      )}
      {error && (
        <p id={errorId} className="track-split-error small" role="alert">
          {error}
        </p>
      )}
      {cuts.length > 0 && (
        <ol className="track-cut-parts" aria-label="Части трека">
          {parts.map((part, i) => (
            <li key={part.key}>
              <span className="num">
                Часть {i + 1} · {cutTime(part.from)}–{cutTime(part.until)}
              </span>
              {players.length > 0 && (
                <select
                  aria-label={`Игрок части ${i + 1}`}
                  disabled={disabled}
                  value={partPlayers[part.key] ?? ''}
                  onChange={(e) => {
                    const chosen = e.target.value;
                    setPartPlayers((current) => ({ ...current, [part.key]: chosen }));
                  }}
                >
                  <option value="">Оставить без игрока</option>
                  {teams
                    ? Object.entries(teams).map(([side, team]) => (
                        <optgroup key={side} label={team.name}>
                          {players.filter((p) => p.side === side).map(playerOption)}
                        </optgroup>
                      ))
                    : players.map(playerOption)}
                </select>
              )}
              {i > 0 && (
                <button type="button" disabled={disabled} onClick={() => removeCut(part.from)}>
                  Убрать разрез в {cutTime(part.from)}
                </button>
              )}
            </li>
          ))}
        </ol>
      )}
      <button
        type="submit"
        className={cuts.length ? 'primary' : undefined}
        disabled={disabled || blocked || !cuts.length}
      >
        {cuts.length > 1 ? `Сохранить разрезы (${cuts.length})` : 'Сохранить разрез'}
      </button>
      <p className="muted small">Метрики движения разделённых частей потребуют пересчёта.</p>
    </form>
  );
}
