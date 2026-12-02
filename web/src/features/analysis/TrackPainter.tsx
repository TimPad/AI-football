import { type CSSProperties, memo, type ReactNode, useEffect, useMemo, useRef, useState } from 'react';
import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import { ErrorBox } from '../../components/ui';
import { clock } from './candidates';
import {
  brushAt,
  CLEAR,
  EXCLUDE,
  frameKey,
  HANDOFF_S,
  initialLabels,
  OPPONENT,
  type PaintedTrack,
  type PaintFrame,
  type PaintLabels,
  paintResult,
  remainingOverlap,
  shortName,
  tenths,
} from './paint';
import { type QueuePlayer, queuePlayers } from './queue';
import { lookIndex } from './similar';
import { usePaintFrames } from './usePaintFrames';
import './painter.css';

/** Колонка раскраски: один трек или цепочка склейки; overlap — отрезок видео, общий с соседней колонкой. */
export type PaintPane = { trackIds: number[]; title?: ReactNode; overlap?: [number, number] };
const X_COLOR = '#6e7781';
const OPPONENT_COLOR = '#9a6700';

type Cell = { frame: PaintFrame; index: number; seam: boolean };

const FrameCell = memo(function FrameCell({
  cell,
  pane,
  brush,
  color,
  name,
  overlap,
}: {
  cell: Cell;
  pane: number;
  brush: string | undefined;
  color: string | undefined;
  name: string;
  overlap: boolean;
}) {
  return (
    <>
      {cell.seam && <li className="paint-seam">стык склейки · трек {cell.frame.trackId}</li>}
      <li>
        <button
          type="button"
          className={`paint-frame${brush ? ' set' : ''}${brush === EXCLUDE ? ' x' : ''}${overlap ? ' overlap' : ''}`}
          style={{ '--c': color ?? 'transparent' } as CSSProperties}
          data-pane={pane}
          data-index={cell.index}
          aria-label={`Кадр ${tenths(cell.frame.at)}${name ? `, ${name}` : ''}`}
        >
          <img src={cell.frame.image} alt="" draggable={false} decoding="async" />
          <span className="paint-time num">{tenths(cell.frame.at)}</span>
          {name && <span className="paint-who">{name}</span>}
        </button>
      </li>
    </>
  );
});

// Раскраска кадров трека кистью игрока: провод мышью, Shift + щелчок — диапазон. Итог — части треков с игроком
// каждой части; сохраняется кнопкой или Enter (разрез необратим), без разреза — решением черновика.
export function TrackPainter({
  run,
  panes: givenPanes,
  assignments,
  sideMap,
  absent,
  team,
  disabled,
  busy,
  excludeReason,
  heading,
  status,
  children,
  saveLabel = 'Сохранить и дальше',
  unchangedLabel,
  onDraft,
  onCommand,
  onDone,
  onPrev,
  onNext,
  onClose,
  onExactCut,
}: {
  run: AnalysisRun;
  panes: PaintPane[];
  assignments: AnalysisAssignment[];
  sideMap: AnalysisRun['side_map'];
  absent: string[];
  team: 'A' | 'B';
  disabled: boolean;
  busy?: boolean;
  excludeReason?: string;
  heading?: ReactNode;
  status?: ReactNode;
  children?: ReactNode;
  saveLabel?: string;
  /** Надпись кнопки, когда раскраска ничего не меняет (очередь: «Верно, дальше»). */
  unchangedLabel?: string;
  onDraft: (next: AnalysisAssignment[]) => void;
  onCommand: (tracks: PaintedTrack[]) => Promise<unknown>;
  onDone?: () => void;
  onPrev?: () => void;
  onNext?: () => void;
  onClose?: () => void;
  onExactCut?: (trackId: number) => void;
}) {
  // Трек того же игрока в то же время, открытый рядом по кнопке у предупреждения: красится и сохраняется вместе.
  const [extra, setExtra] = useState<{ trackId: number; from: number; span: [number, number] }[]>([]);
  const paneKey = JSON.stringify([givenPanes.map((pane) => [pane.trackIds, pane.overlap]), extra]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: колонки меняются только с составом треков (paneKey)
  const panes: PaintPane[] = useMemo(
    () => [
      ...givenPanes.map((pane) => ({
        ...pane,
        title: pane.title ?? (extra.length ? `Трек ${pane.trackIds.join(', ')}` : undefined),
        overlap: pane.overlap ?? extra.find((x) => pane.trackIds.includes(x.from))?.span,
      })),
      ...extra.map((x) => {
        const t = run.tracks.find((track) => track.track_id === x.trackId);
        const span = t ? `${clock(t.intervals[0][0])}–${clock(t.intervals[t.intervals.length - 1][1])}` : '';
        return { trackIds: [x.trackId], title: `Трек ${x.trackId} · ${span}`, overlap: x.span };
      }),
    ],
    [paneKey],
  );
  const allIds = panes.flatMap((pane) => pane.trackIds);
  const loaded = usePaintFrames(run, allIds);
  const index = useMemo(() => lookIndex(run), [run]);
  const other = team === 'A' ? 'B' : 'A';
  const own = queuePlayers(index, run.context.rosters, sideMap[team], absent, assignments);
  const rivals = queuePlayers(index, run.context.rosters, sideMap[other], absent, assignments);
  const otherName = run.context.teams[sideMap[other]]?.name ?? 'соперника';
  const colors = useMemo(() => {
    const people = [...own, ...rivals];
    const out: Record<string, string> = { [EXCLUDE]: X_COLOR, [OPPONENT]: OPPONENT_COLOR };
    people.forEach((p, i) => {
      out[p.id] = `hsl(${Math.round((i * 360) / Math.max(1, people.length))} 70% 42%)`;
    });
    return out;
  }, [own, rivals]);
  const label = (brush: string | null | undefined) => {
    if (!brush || brush === CLEAR) return '';
    if (brush === EXCLUDE) return 'не игрок';
    if (brush === OPPONENT) return `игрок ${otherName}`;
    return shortName(run, brush);
  };
  // На кадре — только номер, если он есть: полное имя не помещается.
  const tag = (brush: string | null | undefined) => {
    const p = brush ? run.context.rosters.find((x) => x.player_id === brush) : undefined;
    return p?.shirt_number ? `№${p.shirt_number}` : label(brush);
  };
  // Правки человека поверх начальной закраски (текущие решения на момент загрузки кадров); null — без правок.
  const [edited, setEdited] = useState<PaintLabels | null>(null);
  const first = useRef<{ frames?: PaintFrame[]; labels: PaintLabels | null }>({ labels: null });
  const [brush, setBrush] = useState<string | null>(null);
  const [needBrush, setNeedBrush] = useState(false);
  const [error, setError] = useState<unknown>();
  const [sending, setSending] = useState(false);
  const last = useRef<{ pane: number; index: number } | null>(null);
  const stroke = useRef<number | null>(null);
  const frames = loaded.frames;
  if (frames && first.current.frames !== frames) first.current = { frames, labels: initialLabels(frames, assignments) };
  // Правки поверх начальной закраски: у трека, открытого рядом позже, кадры закрашены его текущим решением.
  const labels = first.current.labels ? { ...first.current.labels, ...(edited ?? {}) } : null;
  const setLabels = (change: (current: PaintLabels) => PaintLabels) =>
    setEdited((current) => change({ ...(first.current.labels ?? {}), ...(current ?? {}) }));
  const cells: Cell[][] = useMemo(
    () =>
      panes.map((pane) => {
        const own = (frames ?? []).filter((f) => pane.trackIds.includes(f.trackId));
        return own.map((frame, i) => ({ frame, index: i, seam: i > 0 && own[i - 1].trackId !== frame.trackId }));
      }),
    [panes, frames],
  );
  const painted = allIds.filter((id) => !loaded.missing.includes(id));
  const result =
    frames && labels ? paintResult({ run, assignments, sideMap, team, excludeReason }, painted, frames, labels) : null;
  const locked = disabled || busy || sending;

  function paint(pane: number, from: number, to = from) {
    if (!brush) return;
    const chosen = brush;
    const list = cells[pane] ?? [];
    setLabels((current) => {
      const next = { ...current };
      for (let i = Math.min(from, to); i <= Math.max(from, to); i++)
        if (list[i]) next[frameKey(list[i].frame)] = chosen;
      return next;
    });
  }
  function paintPane(pane: number, onlyEmpty: boolean) {
    if (!brush || locked) return;
    const chosen = brush;
    setLabels((current) => {
      const next = { ...current };
      for (const cell of cells[pane] ?? []) {
        const key = frameKey(cell.frame);
        if (!onlyEmpty || !next[key] || next[key] === CLEAR) next[key] = chosen;
      }
      return next;
    });
  }
  const blocked = !!result && (result.problems.length > 0 || result.clashes.some((c) => c.fresh));
  async function save() {
    if (!result || locked || blocked) return;
    setError(undefined);
    if (result.unchanged) {
      onDone?.();
      return;
    }
    if (result.assignments) {
      onDraft(result.assignments);
      onDone?.();
      return;
    }
    if (!result.command) return;
    setSending(true);
    try {
      await onCommand(result.command);
      onDone?.();
    } catch (e) {
      setError(e);
    } finally {
      setSending(false);
    }
  }
  const saveRef = useRef(save);
  saveRef.current = save;

  useEffect(() => {
    function hit(e: PointerEvent) {
      const el = (e.target as Element | null)?.closest?.('[data-pane]') as HTMLElement | null;
      return el ? { pane: Number(el.dataset.pane), index: Number(el.dataset.index) } : null;
    }
    function down(e: PointerEvent) {
      const at = hit(e);
      if (!at || (e.button ?? 0) !== 0) return;
      e.preventDefault();
      if (locked) return;
      if (!brush) {
        setNeedBrush(true);
        return;
      }
      const prev = last.current;
      if (e.shiftKey && prev && prev.pane === at.pane) paint(at.pane, prev.index, at.index);
      else paint(at.pane, at.index);
      last.current = at;
      stroke.current = at.pane;
    }
    function move(e: PointerEvent) {
      if (stroke.current === null) return;
      const el = document.elementFromPoint?.(e.clientX, e.clientY)?.closest('[data-pane]') as HTMLElement | null;
      if (!el || Number(el.dataset.pane) !== stroke.current) return;
      const at = { pane: stroke.current, index: Number(el.dataset.index) };
      if (last.current?.index !== at.index) paint(at.pane, at.index);
      last.current = at;
    }
    function up() {
      stroke.current = null;
    }
    window.addEventListener('pointerdown', down);
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
    window.addEventListener('pointercancel', up);
    return () => {
      window.removeEventListener('pointerdown', down);
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      window.removeEventListener('pointercancel', up);
    };
  });

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.target instanceof HTMLElement && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const digit = /^Digit(\d)$/.exec(e.code);
      if (digit) {
        const p = (e.shiftKey ? rivals : own)[(Number(digit[1]) + 9) % 10];
        if (!p) return;
        choose(p.id);
      } else if (e.code === 'KeyC') choose(OPPONENT);
      else if (e.key === 'Delete' || e.key === 'Backspace') choose(CLEAR);
      else if (e.code === 'KeyX') choose(EXCLUDE);
      // Enter — сохранить, даже если фокус остался на кисти; на других кнопках Enter нажимает их.
      else if (
        e.key === 'Enter' &&
        !(e.target instanceof HTMLButtonElement && !e.target.classList.contains('paint-brush'))
      )
        void saveRef.current();
      else if (e.key === 'ArrowLeft' && onPrev) onPrev();
      else if (e.key === 'ArrowRight' && onNext) onNext();
      else if (e.key === 'Escape' && onClose) onClose();
      else return;
      e.preventDefault();
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });
  function choose(value: string) {
    setBrush(value);
    setNeedBrush(false);
  }

  const brushButton = (p: QueuePlayer, i: number, shift: boolean) => (
    <button
      type="button"
      key={p.id}
      className="paint-brush"
      style={{ '--c': colors[p.id] } as CSSProperties}
      aria-pressed={brush === p.id}
      title={p.label}
      onClick={() => choose(p.id)}
    >
      {label(p.id)}
      {i < 10 && <kbd>{`${shift ? '⇧' : ''}${(i + 1) % 10}`}</kbd>}
    </button>
  );
  const overlap = result ? remainingOverlap(run, result.plans) : 0;
  const parts = result?.plans.filter((plan) => plan.parts.length > 1 || plan.parts[0].brush);

  return (
    <section className="surface track-painter" aria-label="Раскраска кадров">
      <div className="row wrap paint-head">
        <div className="paint-heading">{heading}</div>
        <div className="row">
          {status}
          {onPrev && (
            <button type="button" aria-label="Предыдущий" onClick={onPrev}>
              ←
            </button>
          )}
          {onNext && (
            <button type="button" aria-label="Следующий" onClick={onNext}>
              →
            </button>
          )}
          {onClose && (
            <button type="button" onClick={onClose}>
              Закрыть
            </button>
          )}
        </div>
      </div>
      <p className="muted small">
        Выберите кисть и проведите по кадрам с зажатой кнопкой мыши или щёлкайте по одному; Shift + щелчок закрашивает
        всё от прошлого щелчка. Если на кадре двое — красьте тем, кто в жёлтой рамке.
      </p>
      <div className={`paint-brushes${needBrush ? ' need' : ''}`} role="group" aria-label="Кисть">
        <div className="paint-team">
          <span className="muted small">{run.context.teams[sideMap[team]]?.name} · клавиши 1–0</span>
          <div className="row wrap">{own.map((p, i) => brushButton(p, i, false))}</div>
        </div>
        <div className="paint-team">
          <span className="muted small">
            {otherName}
            {rivals.length ? ' · Shift + 1–0' : ''}
          </span>
          <div className="row wrap">
            {rivals.map((p, i) => brushButton(p, i, true))}
            <button
              type="button"
              className="paint-brush"
              style={{ '--c': OPPONENT_COLOR } as CSSProperties}
              aria-pressed={brush === OPPONENT}
              onClick={() => choose(OPPONENT)}
            >
              {rivals.length ? `Другой игрок ${otherName}` : `Игрок ${otherName}`}
              <kbd>C</kbd>
            </button>
          </div>
        </div>
        <div className="row wrap">
          <button
            type="button"
            className="paint-brush"
            style={{ '--c': X_COLOR } as CSSProperties}
            aria-pressed={brush === EXCLUDE}
            onClick={() => choose(EXCLUDE)}
          >
            Не игрок или дубль
            <kbd>X</kbd>
          </button>
          <button
            type="button"
            className="paint-brush clear"
            aria-pressed={brush === CLEAR}
            title="Снять закраску: кадр без решения"
            onClick={() => choose(CLEAR)}
          >
            Снять
            <kbd>Delete</kbd>
          </button>
          {needBrush && (
            <span className="small" role="status">
              Сначала выберите кисть.
            </span>
          )}
        </div>
      </div>
      {loaded.error ? (
        <div className="row wrap">
          <ErrorBox error={loaded.error} />
          <button type="button" onClick={loaded.retry}>
            Загрузить заново
          </button>
        </div>
      ) : !frames ? (
        <p role="status">Загружаем кадры…</p>
      ) : (
        <div className={`paint-panes${panes.length > 1 ? ' pair' : ''}`}>
          {panes.map((pane, p) => (
            <div key={pane.trackIds.join(',')} className="paint-pane">
              {pane.title && <div className="small">{pane.title}</div>}
              {cells[p].length ? (
                <ul className="paint-frames">
                  {cells[p].map((cell) => {
                    const value = labels ? (brushAt(labels, cell.frame) ?? undefined) : undefined;
                    return (
                      <FrameCell
                        key={frameKey(cell.frame)}
                        cell={cell}
                        pane={p}
                        brush={value}
                        color={value ? colors[value] : undefined}
                        name={tag(value)}
                        overlap={!!pane.overlap && cell.frame.at >= pane.overlap[0] && cell.frame.at <= pane.overlap[1]}
                      />
                    );
                  })}
                </ul>
              ) : (
                <p className="muted small">Кадры недоступны: нет записи или рамок трека.</p>
              )}
              <div className="row wrap">
                <button type="button" disabled={locked || !brush} onClick={() => paintPane(p, true)}>
                  Остальные кадры — {label(brush) || 'кисть'}
                </button>
                <button type="button" disabled={locked || !brush} onClick={() => paintPane(p, false)}>
                  Весь фрагмент — {label(brush) || 'кисть'}
                </button>
                {onExactCut && pane.trackIds.length === 1 && (
                  <button type="button" disabled={locked} onClick={() => onExactCut(pane.trackIds[0])}>
                    Точный разрез по видео
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
      {loaded.missing.length > 0 && frames && (
        <p className="muted small">Без кадров и без изменений: треки {loaded.missing.join(', ')}.</p>
      )}
      {children}
      {result && (
        <section className="paint-summary small" aria-label="Итог раскраски">
          {result.unchanged ? (
            <span className="muted">Решения не меняются.</span>
          ) : (
            parts?.map((plan) => (
              <p key={plan.trackId} className="num">
                <b>Трек {plan.trackId}</b>
                {plan.parts.length === 1
                  ? ` целиком — ${label(plan.parts[0].brush)}`
                  : `: ${plan.parts.map((part) => `${tenths(part.from)}–${tenths(part.until)} ${label(part.brush) || 'без решения'}`).join(' · ')}`}
              </p>
            ))
          )}
          {panes.length > 1 &&
            (overlap > 3 ? (
              <p className="paint-warn">Останется пересечение одного игрока: {Math.round(overlap)} с.</p>
            ) : (
              <p className="paint-ok">Пересечения игрока после сохранения не будет.</p>
            ))}
          {result.problems.map((text) => (
            <p key={text} className="paint-warn" role="alert">
              {text}
            </p>
          ))}
          {result.clashes.map((c) => (
            <div
              key={`${c.trackId}:${c.otherTrackId}`}
              className={`paint-clash row wrap${c.fresh ? ' fresh' : ''}`}
              role={c.fresh ? 'alert' : undefined}
            >
              <span>
                {label(c.playerId)} в {clock(c.span[0])}–{clock(c.span[1])} ещё и в треке {c.otherTrackId} — один
                человек не может быть в двух местах дольше {HANDOFF_S} с.{' '}
                {c.fresh
                  ? 'Так сохранить нельзя: откройте тот трек рядом и перекрасьте неверные кадры в одном из них.'
                  : 'Так было и до раскраски, сохранить можно; разобрать — откройте тот трек рядом.'}
              </span>
              <button
                type="button"
                className={c.fresh ? 'primary' : undefined}
                disabled={locked}
                onClick={() =>
                  setExtra((current) =>
                    current.some((x) => x.trackId === c.otherTrackId)
                      ? current
                      : [...current, { trackId: c.otherTrackId, from: c.trackId, span: c.span }],
                  )
                }
              >
                Показать трек {c.otherTrackId} рядом
              </button>
            </div>
          ))}
        </section>
      )}
      <ErrorBox error={error} />
      <div className="row wrap">
        <button
          type="button"
          disabled={locked || !labels}
          onClick={() => {
            setEdited(null);
            last.current = null;
          }}
        >
          Вернуть как было
        </button>
        <span className="paint-spacer" />
        {result?.command && <span className="muted small">Разрез необратим: у частей будут новые номера треков.</span>}
        <button type="button" className="primary" disabled={locked || !result || blocked} onClick={() => void save()}>
          {sending ? 'Сохраняется…' : result?.unchanged && unchangedLabel ? unchangedLabel : saveLabel}
          <kbd>Enter</kbd>
        </button>
      </div>
    </section>
  );
}
