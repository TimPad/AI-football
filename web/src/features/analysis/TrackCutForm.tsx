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
export type PartPlayers = [string | null, string | null];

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
  onCut: (at: number, players?: PartPlayers) => void;
}) {
  const [value, setValue] = useState('');
  const [frameTime, setFrameTime] = useState<number>();
  const [before, setBefore] = useState('');
  const [after, setAfter] = useState('');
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
  const at = frameTime ?? readTime(value);
  const validBoundary = at !== null && at > start && at < end;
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

  function setTime(next: string, frame?: number) {
    setValue(next);
    setFrameTime(frame);
    setError('');
  }
  function seek(time: number) {
    const video = player.current;
    if (video && Number.isFinite(video.duration)) {
      video.pause();
      visibleFrame.current = undefined;
      video.currentTime = Math.max(0, Math.min(time, video.duration));
      setPosition(video.currentTime);
    }
  }
  function choose(time: number) {
    const chosen = Math.max(min, Math.min(max, time));
    setTime(cutTime(chosen), chosen);
    seek(chosen);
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
            onReady={() => seek(frameTime ?? start)}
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
            className={at === null ? 'primary' : undefined}
            type="button"
            disabled={disabled || position <= start || position >= end}
            onClick={() => {
              const video = player.current;
              if (!video || video.seeking || video.readyState < 2) return;
              const time = visibleFrame.current ?? video.currentTime;
              if (time <= start || time >= end) return;
              video.pause();
              setTime(cutTime(time), time);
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
          <legend className="small">Выберите первый кадр, на котором появился другой игрок.</legend>
          <div className="row wrap">
            {frames.map((time, i) => (
              <button
                key={time}
                type="button"
                disabled={disabled || time < min || time > max}
                aria-pressed={at === time}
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
                aria-pressed={at === middle}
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
        <input
          ref={field}
          id={fieldId}
          name="cut-time"
          type="text"
          placeholder={clock((min + max) / 2)}
          autoComplete="off"
          spellCheck={false}
          required
          value={value}
          disabled={disabled}
          aria-invalid={!!error}
          aria-describedby={error ? `${hintId} ${errorId}` : hintId}
          onChange={(e) => setTime(e.target.value)}
        />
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
        if (validBoundary) {
          onCut(at, before || after ? [before || null, after || null] : undefined);
        } else {
          setError(at === null ? 'Введите минуты и секунды, например 15:33.' : 'Выберите время внутри трека.');
          field.current?.focus();
        }
      }}
    >
      {framesUrl && (
        <TrackFramePicker
          url={framesUrl}
          boundary={frameTime ?? null}
          disabled={disabled}
          onBoundary={(time) => setTime(cutTime(time), time)}
        />
      )}
      {validBoundary && (
        <p className="track-cut-boundary num" role="status">
          Граница в {cutTime(at)} · этот кадр станет первым во второй части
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
      {players.length > 0 && (
        <div className="track-part-players">
          {(
            [
              ['Игрок до разреза', before, setBefore],
              ['Игрок после разреза', after, setAfter],
            ] as const
          ).map(([label, current, set]) => (
            <label className="field" key={label}>
              <span>{label}</span>
              <select
                name={label === 'Игрок до разреза' ? 'before' : 'after'}
                disabled={disabled}
                value={current}
                onChange={(e) => set(e.target.value)}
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
            </label>
          ))}
        </div>
      )}
      <button
        type="submit"
        className={validBoundary ? 'primary' : undefined}
        disabled={disabled || blocked || (!!framesUrl && at === null && !value.trim())}
      >
        Сохранить разрез
      </button>
      <p className="muted small">Метрики движения разделённых частей потребуют пересчёта.</p>
    </form>
  );
}
