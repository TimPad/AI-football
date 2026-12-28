import {
  ArrowLeft,
  ArrowRight,
  Check,
  ChevronLeft,
  ChevronRight,
  Eye,
  Link2,
  Pause,
  Play,
  RotateCcw,
  Tags,
} from 'lucide-react';
import { type CSSProperties, Fragment, useEffect, useRef, useState } from 'react';
import type { Glass } from '../../components/useGlass';
import { useMedia } from '../../components/useMedia';

const views = {
  eyes: 'От первого лица',
  back: 'Со спины',
  follow: 'За игрой',
  goal: 'Из-за ворот',
  top: 'Сверху',
  free: 'Свободно',
};
type View = keyof typeof views;
type Clip = { frames: { people: number[][] }[]; fps: number };
type Actor = { id: number; label: string; start: number; team: number };
type Engine = {
  load(data: Clip): Actor[];
  watch(
    mode: 'eyes' | 'back',
    id: number | null,
    fov: number,
    legacy?: boolean,
  ): { id: number; start: number | null } | null;
  seek(time: number): void;
  preset(mode: View): void;
  move(index: number, value: number): void;
  destroy(): void;
};
type PlayerModule = {
  create(
    canvas: HTMLCanvasElement,
    onFree: (xyz: number[]) => void,
    onPick: (id: number) => void,
    onHeight: (height: number | null) => void,
    labels: HTMLDivElement,
    byPerson: boolean,
  ): Engine;
};
type Props = {
  glass?: Glass;
  initialEyes: string | null;
  initialBack: string | null;
  root: string;
  match: string;
  number: number;
  starts: number[];
  archiveFrom?: number;
  choose: (number: number) => void;
};

function clock(s: number) {
  return `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
}

export default function ReplayPlayer({
  glass,
  root,
  match,
  number,
  starts,
  archiveFrom,
  choose,
  initialEyes,
  initialBack,
}: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const labels = useRef<HTMLDivElement>(null);
  const [showLabels, setShowLabels] = useState(true);
  const engine = useRef<Engine | null>(null);
  const cursor = useRef(0);
  const [people, setPeople] = useState<Actor[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [height, setHeight] = useState<number | null>(null);
  const [fov, setFov] = useState(112);
  const fieldAngle = useRef(112);
  const [view, setView] = useState<View>('follow');
  const [xyz, setXyz] = useState<number[]>([]);
  const [adjusting, setAdjusting] = useState(false);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [time, setTime] = useState(0);
  const [clip, setClip] = useState<Clip | null>(null);
  const [retry, setRetry] = useState(0);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState('');
  const duration = clip ? (clip.frames.length - 1) / clip.fps : 0;
  const url = `${root}/${match}/${number}.json`;

  useEffect(
    () => () => {
      engine.current?.destroy();
      engine.current = null;
    },
    [],
  );
  useEffect(() => {
    const request = new AbortController();
    const { signal } = request;
    setError('');
    setClip(null);
    setCopied('');
    setAdjusting(false);
    setTime(0);
    cursor.current = 0;
    async function load() {
      const moduleUrl = `${root}/engine.js${retry ? `?retry=${retry}` : ''}`;
      const [mod, data]: [PlayerModule, Clip] = await Promise.all([
        import(/* @vite-ignore */ moduleUrl),
        fetch(url, { signal, cache: retry ? 'reload' : 'default' }).then((res) => {
          if (!res.ok) throw Error();
          return res.json();
        }),
      ]);
      if (signal.aborted || !canvas.current || !labels.current) return;
      if (!canvas.current.getContext('webgl2', { antialias: true })) {
        setError('Для свободной камеры нужен WebGL 2. Проверьте аппаратное ускорение в браузере.');
        return;
      }
      engine.current ??= mod.create(
        canvas.current,
        (position) => {
          setView('free');
          setXyz(position);
        },
        (id) => {
          setAdjusting(false);
          setSelected(id);
          setView('eyes');
          engine.current?.watch('eyes', id, fieldAngle.current);
          canvas.current?.focus({ preventScroll: true });
        },
        setHeight,
        labels.current,
        true,
      );
      const roster = engine.current.load(data);
      setPeople(roster);
      const initialMode = initialBack ? 'back' : 'eyes';
      const token = initialBack || initialEyes;
      // Original numeric links refer to an episode-local actor. New links distinguish
      // confirmed roster entries from unnamed figures, without exposing internal IDs.
      const requested =
        token && /^[pt]?[1-9]\d{0,3}$/.test(token)
          ? engine.current.watch(
              initialMode,
              token.startsWith('p') ? -Number(token.slice(1)) : Number(token.replace(/^t/, '')) - 1,
              fieldAngle.current,
              /^\d/.test(token),
            )
          : null;
      if (requested) {
        setSelected(requested.id);
        cursor.current = requested.start ?? 0;
        setTime(cursor.current);
        setView(initialMode);
      } else {
        setSelected(null);
        setView('follow');
      }
      setClip(data);
      setPlaying(true);
    }
    load().catch(() => {
      if (!signal.aborted) setError('Не удалось открыть повтор. Проверьте подключение и попробуйте ещё раз.');
    });
    return () => request.abort();
  }, [url, root, retry, initialEyes, initialBack]);

  useEffect(() => {
    if (!playing || !duration) return;
    let last = performance.now(),
      handle = 0,
      display = 0;
    const animate = (now: number) => {
      const next = cursor.current + Math.min(0.25, Math.max(0, now - last) / 1000) * speed;
      last = now;
      cursor.current = next > duration ? 0 : next;
      engine.current?.seek(cursor.current);
      if (now - display >= 50) {
        setTime(cursor.current);
        display = now;
      }
      handle = requestAnimationFrame(animate);
    };
    handle = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(handle);
  }, [playing, speed, duration]);

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(''), 2600);
    return () => window.clearTimeout(timer);
  }, [copied]);

  function seek(t: number) {
    setPlaying(false);
    cursor.current = Math.min(duration, Math.max(0, t));
    engine.current?.seek(cursor.current);
    setTime(cursor.current);
  }
  function watch(mode: 'eyes' | 'back', id: number | null, angle = fieldAngle.current) {
    const target = engine.current?.watch(mode, id, angle);
    if (!target) return;
    if (target.start !== null) {
      cursor.current = target.start;
      setTime(target.start);
    }
    setSelected(target.id);
    setView(mode);
    setAdjusting(false);
  }
  function preset(mode: View) {
    if (mode === 'eyes' || mode === 'back') {
      watch(mode, selected);
      return;
    }
    if (mode !== 'free') setAdjusting(false);
    engine.current?.preset(mode);
    setView(mode);
  }
  async function share() {
    try {
      const link = new URL(window.location.href);
      link.searchParams.delete('eyes');
      link.searchParams.delete('back');
      if ((view === 'eyes' || view === 'back') && selected !== null)
        link.searchParams.set(view, selected < 0 ? `p${-selected}` : `t${selected + 1}`);
      await navigator.clipboard.writeText(link.href);
      setCopied('Ссылка скопирована');
    } catch {
      setCopied('Не удалось скопировать ссылку');
    }
  }
  const personal = view === 'eyes' || view === 'back';
  const narrow = useMedia('(max-width: 380px)');
  const person = people.find((p) => p.id === selected)?.label;
  const host = glass ? '' : undefined;
  const buttonGlass = glass && <glass.ControlGlass />;
  const playLabel = playing ? 'Пауза' : 'Воспроизвести';
  return (
    <>
      <div className="vr-head">
        <button
          type="button"
          data-glass-host={host}
          title="Предыдущий эпизод"
          aria-label="Предыдущий эпизод"
          disabled={number === 1}
          onClick={() => choose(number - 1)}
        >
          {buttonGlass}
          <ChevronLeft aria-hidden="true" />
        </button>
        <select aria-label="Эпизод и время в записи" value={number} onChange={(e) => choose(Number(e.target.value))}>
          {starts.map((start, i) => (
            <option key={start} value={i + 1}>
              {glass && narrow ? `${i + 1}/${starts.length}` : `Повтор ${i + 1} из ${starts.length}`} ·{' '}
              {archiveFrom && i + 1 >= archiveFrom
                ? start === 0
                  ? 'другая запись'
                  : 'архив ' + clock(start)
                : clock(start)}
            </option>
          ))}
        </select>
        <button
          type="button"
          data-glass-host={host}
          title="Следующий эпизод"
          aria-label="Следующий эпизод"
          disabled={number === starts.length}
          onClick={() => choose(number + 1)}
        >
          {buttonGlass}
          <ChevronRight aria-hidden="true" />
        </button>
        <button
          className="vr-label-toggle"
          type="button"
          data-glass-host={host}
          aria-label="Подписи игроков"
          title={showLabels ? 'Скрыть подписи игроков' : 'Показать подписи игроков'}
          aria-pressed={showLabels}
          onClick={() => setShowLabels(!showLabels)}
        >
          {glass && <glass.ControlGlass tinted={showLabels} />}
          <Tags aria-hidden="true" />
          <span>Подписи</span>
        </button>
        <button
          className="vr-share"
          type="button"
          data-glass-host={host}
          title="Скопировать ссылку на повтор"
          aria-label="Скопировать ссылку на повтор"
          onClick={share}
        >
          {buttonGlass}
          {copied ? <Check /> : <Link2 />}
          <span>Поделиться</span>
        </button>
      </div>
      {copied && (
        <p className="vr-note" role="status">
          {copied}
        </p>
      )}
      <div className="vr-stage" data-glass-skip={host}>
        <canvas
          ref={canvas}
          aria-label="3D-повтор. Вращайте камеру мышью или пальцем"
          tabIndex={0}
          onKeyDown={(e) => {
            if (!clip) return;
            if (e.key === ' ') {
              e.preventDefault();
              setPlaying(!playing);
            }
            if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
              e.preventDefault();
              seek(cursor.current + (e.key === 'ArrowRight' ? 1 : -1) / clip.fps);
            }
          }}
        />
        <div ref={labels} className="vr-labels" hidden={!clip || !showLabels} />
        {!clip && (
          <div className="vr-message" role="status">
            {error || 'Загружаем 3D-сцену…'}
            {error && (
              <button type="button" onClick={() => setRetry(retry + 1)}>
                Попробовать ещё раз
              </button>
            )}
          </div>
        )}
        {clip && (
          <span className="vr-tag">
            {personal
              ? height === null
                ? 'Вне кадра · общий план'
                : view === 'back'
                  ? `${person} · со спины`
                  : `${person} · ${height.toFixed(2).replace('.', ',')} м`
              : `3D · ${views[view]}`}
          </span>
        )}
        {clip && (
          <button
            type="button"
            className="vr-xyz"
            aria-label="Координаты камеры"
            aria-expanded={adjusting}
            onClick={() => {
              if (!adjusting) preset('free');
              setAdjusting(!adjusting);
            }}
          >
            XYZ
          </button>
        )}
      </div>
      {personal && clip && (
        <div className="vr-head vr-eyes">
          <select
            aria-label={view === 'back' ? 'Игрок со спины' : 'Глазами игрока'}
            value={selected ?? ''}
            onChange={(e) => watch(view, Number(e.target.value))}
          >
            {people.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
          {view === 'eyes' && (
            <select
              aria-label="Угол обзора"
              value={fov}
              onChange={(e) => {
                const v = Number(e.target.value);
                fieldAngle.current = v;
                setFov(v);
                watch('eyes', selected, v);
              }}
            >
              {[80, 95, 112, 125].map((v) => (
                <option key={v} value={v}>
                  {v}°
                </option>
              ))}
            </select>
          )}
          <button type="button" onClick={() => preset('follow')}>
            Общий план
          </button>
        </div>
      )}
      {adjusting && clip && (
        <div className="vr-coords">
          {['X', 'Y', 'Z'].map((axis, i) => (
            <label key={axis}>
              <span>
                {axis} · {xyz[i].toFixed(1)} м
              </span>
              <input
                type="range"
                min={Math.min(i === 2 ? 0.2 : -12, Math.floor(xyz[i]))}
                max={Math.max([52, 34, 40][i], Math.ceil(xyz[i]))}
                step="0.1"
                value={xyz[i]}
                aria-label={['Длина поля X', 'Ширина поля Y', 'Высота камеры Z'][i]}
                onChange={(e) => engine.current?.move(i, Number(e.target.value))}
              />
            </label>
          ))}
        </div>
      )}
      <div className="vr-transport" data-glass-host={host}>
        {glass && <glass.ControlGlass track />}
        <button
          type="button"
          className="vr-play"
          data-glass-host={host}
          aria-label={playLabel}
          title={playLabel}
          disabled={!clip}
          onClick={() => setPlaying(!playing)}
        >
          {glass && <glass.ControlGlass tinted />}
          {playing ? <Pause aria-hidden="true" /> : <Play aria-hidden="true" />}
        </button>
        <button
          type="button"
          className="vr-frame"
          title="На кадр назад"
          aria-label="На кадр назад"
          disabled={!clip}
          onClick={() => clip && seek(cursor.current - 1 / clip.fps)}
        >
          <ArrowLeft aria-hidden="true" />
        </button>
        <button
          type="button"
          className="vr-frame"
          title="На кадр вперёд"
          aria-label="На кадр вперёд"
          disabled={!clip}
          onClick={() => clip && seek(cursor.current + 1 / clip.fps)}
        >
          <ArrowRight aria-hidden="true" />
        </button>
        <input
          type="range"
          min={0}
          max={duration}
          step="any"
          disabled={!clip}
          value={time}
          style={glass ? ({ '--played': `${duration ? (time / duration) * 100 : 0}%` } as CSSProperties) : undefined}
          aria-label="Время повтора"
          onChange={(e) => seek(Number(e.target.value))}
        />
        <span className="vr-time">
          {time.toFixed(1)} / {duration.toFixed(1)} с
        </span>
        <select value={speed} aria-label="Скорость повтора" onChange={(e) => setSpeed(Number(e.target.value))}>
          {[0.25, 0.5, 1, 1.5].map((x) => (
            <option key={x} value={x}>
              {String(x).replace('.', ',')}×
            </option>
          ))}
        </select>
      </div>
      <fieldset className="vr-modes" aria-label="Камера" data-glass-host={host}>
        {glass && <glass.SelectionGlass backdrop=".viewer-replay" value={view} />}
        {(Object.keys(views) as View[]).map((mode) => (
          <button type="button" disabled={!clip} aria-pressed={view === mode} key={mode} onClick={() => preset(mode)}>
            {glass && view === mode && <span data-glass-highlight="" aria-hidden="true" />}
            {mode === 'eyes' && <Eye aria-hidden="true" />}
            {/* Линза рисует каждый текстовый узел в одну строку. На телефонах слова могут переноситься. */}
            {glass ? (
              <span>
                {views[mode].split(' ').map((word, i) => (
                  <Fragment key={word}>
                    {i > 0 && ' '}
                    <span>{word}</span>
                  </Fragment>
                ))}
              </span>
            ) : (
              views[mode]
            )}
          </button>
        ))}
        <button
          type="button"
          title="Сбросить камеру"
          aria-label="Сбросить камеру"
          disabled={!clip}
          onClick={() => preset('follow')}
        >
          <RotateCcw aria-hidden="true" />
        </button>
      </fieldset>
      <div className="vr-help">
        {personal ? (
          <span>
            {view === 'eyes' && 'Взгляд рассчитан по позе и движению мяча. '}Выберите игрока в списке. Когда он вне
            кадра, камера временно показывает общий план.
          </span>
        ) : (
          <>
            <span className="vr-mouse">
              Нажмите на игрока или его подпись для вида от первого лица. Вращайте мышью, приближайте колёсиком. Для
              сдвига зажмите Shift. На поле работают WASD и Q/E для высоты.
            </span>
            <span className="vr-touch">
              Нажмите на игрока или его подпись для вида от первого лица. Одним пальцем вращайте камеру, двумя
              перемещайте и меняйте масштаб.
            </span>
          </>
        )}
        <span>
          № — игровой номер из протокола. ID обозначает фигуру только в этом повторе.
          {archiveFrom && ' Для архива указано начало эпизода в записи. '} Позиции игроков и мяча восстановлены
          автоматически и могут быть неточными.{' '}
          <a href={`${root}/credits.txt`} target="_blank" rel="noreferrer">
            Авторы 3D
          </a>
        </span>
      </div>
    </>
  );
}
