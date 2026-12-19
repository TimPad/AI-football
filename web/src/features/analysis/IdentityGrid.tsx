import { useEffect, useMemo, useRef, useState } from 'react';
import { errorText } from '../../api/client';
import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import { GlimpseDialog } from './CandidateGlimpse';
import { CandidateThumb } from './CandidateThumb';
import { type Candidate, candidatesOf, clock, decisionOf, gridGroups, trackTopology } from './candidates';
import { GroupingProgress } from './GroupingProgress';
import { applyClass, gridOrder, PAGE_TILES, rangeKeys } from './grid';
import type { PaintedTrack } from './paint';
import { queuePlayers } from './queue';
import { lookIndex, trackSpan } from './similar';
import type { TrackInspection } from './TrackSplitEditor';
import { useMatchModel } from './useMatchModel';

const EXCLUDE_KEYS = ['x', 'X', 'ч', 'Ч'];
type Click = { ctrlKey: boolean; metaKey: boolean; shiftKey: boolean };
type GridView = {
  team: 'A' | 'B';
  show: string;
  similarTo: string | null;
  page: number;
  tiles: string[];
  topology: string;
};
const COMMON_FILTERS = ['open', 'excluded', 'all'];

function readView(key: string | undefined): GridView | null {
  if (!key) return null;
  try {
    const saved = JSON.parse(sessionStorage.getItem(key) ?? 'null') as GridView | null;
    return saved &&
      (saved.team === 'A' || saved.team === 'B') &&
      typeof saved.show === 'string' &&
      (saved.similarTo === null || typeof saved.similarTo === 'string') &&
      Number.isSafeInteger(saved.page) &&
      saved.page >= 0 &&
      Array.isArray(saved.tiles) &&
      typeof saved.topology === 'string'
      ? saved
      : null;
  } catch {
    return null;
  }
}

// Сетка: кадры выбранного класса, кисть класса (щелчок присваивает, повторный снимает) и массовый выбор
// (Ctrl/⌘, Shift, «выделить все»). Плитка — снимок: после присвоения кадр остаётся на месте до «Обновить».
export function IdentityGrid({
  run,
  assignments,
  sideMap,
  absent,
  disabled,
  storageKey,
  openTeam,
  onInspect,
  onPaint,
  onCommand,
  onChange,
}: {
  run: AnalysisRun;
  assignments: AnalysisAssignment[];
  sideMap: AnalysisRun['side_map'];
  absent: string[];
  disabled: boolean;
  storageKey?: string;
  openTeam?: 'A' | 'B';
  onInspect?: (inspection: TrackInspection) => void;
  /** Раскраска кадров плитки: разрез трека и метки частей. */
  onPaint?: (candidate: Candidate) => void;
  onCommand?: (tracks: PaintedTrack[]) => Promise<void>;
  onChange: (next: AnalysisAssignment[]) => void;
}) {
  const index = useMemo(() => lookIndex(run), [run]);
  const candidates = useMemo(() => candidatesOf(run, gridGroups(run, assignments)), [run, assignments]);
  const byKey = useMemo(() => new Map(candidates.map((c) => [c.key, c])), [candidates]);
  const names = useMemo(
    () =>
      new Map(run.context.rosters.map((p) => [p.player_id, p.shirt_number ? `№${p.shirt_number}` : p.display_name])),
    [run],
  );
  const topology = trackTopology(run);
  const [restored] = useState(() => {
    if (openTeam) return null;
    const saved = readView(storageKey);
    if (!saved) return null;
    const players = queuePlayers(index, run.context.rosters, sideMap[saved.team], absent, assignments);
    const show = COMMON_FILTERS.includes(saved.show) || players.some((p) => p.id === saved.show) ? saved.show : 'open';
    const similarTo = players.some((p) => p.id === saved.similarTo && p.mean) ? saved.similarTo : null;
    return {
      ...saved,
      show,
      similarTo,
      useTiles: saved.topology === topology && saved.show === show && saved.similarTo === similarTo,
    };
  });
  const [team, setTeam] = useState<'A' | 'B'>(openTeam ?? restored?.team ?? 'A');
  const own = candidates.filter((c) => c.team === team);
  const [show, setShow] = useState(restored?.show ?? 'open');
  const [similarTo, setSimilarTo] = useState<string | null>(restored?.similarTo ?? null);
  const [requestedPage, setPage] = useState(restored?.useTiles ? restored.page : 0);
  const [snapshot, setTiles] = useState(() =>
    restored?.useTiles
      ? [...new Set(restored.tiles.filter((key) => byKey.get(key)?.team === team))]
      : gridOrder(index, candidates, team, assignments, show, similarTo),
  );
  // After a team correction the old team's brush must never reach the moved tile.
  const tiles = useMemo(() => snapshot.filter((key) => byKey.get(key)?.team === team), [snapshot, byKey, team]);
  const [brush, setBrush] = useState<string | null>(null);
  const [selected, setSelected] = useState<string[]>([]);
  const [anchor, setAnchor] = useState<string | null>(null);
  // Плитка в окне быстрого просмотра (начало, середина и конец каждого фрагмента).
  const [peek, setPeek] = useState<string | null>(null);
  const [moving, setMoving] = useState(false);
  const [moveError, setMoveError] = useState('');
  const other = team === 'A' ? 'B' : 'A';
  const rivals = peek ? queuePlayers(index, run.context.rosters, sideMap[other], absent, []) : [];
  const [clashed, setClashed] = useState<string[]>([]);
  const [blockedBy, setBlockedBy] = useState<Record<string, number>>({});
  const lastTopology = useRef(topology);
  // Отрезок фрагмента, который мешает назначению: человек видит, с чем именно одновременность.
  const blockText = (key: string) => {
    const span = blockedBy[key] != null ? trackSpan(index, blockedBy[key]) : null;
    return span ? `мешает фрагмент ${clock(span[0])}–${clock(span[1])} этого игрока` : 'игрок на площадке в это время';
  };
  const players = queuePlayers(index, run.context.rosters, sideMap[team], absent, assignments);
  const model = useMatchModel(
    index,
    candidates,
    team,
    players.map((p) => p.id),
    assignments,
  );
  const pages = Math.max(1, Math.ceil(tiles.length / PAGE_TILES));
  const page = Math.min(requestedPage, pages - 1);
  const visible = tiles.slice(page * PAGE_TILES, (page + 1) * PAGE_TILES);
  useEffect(() => {
    if (!storageKey) return;
    try {
      sessionStorage.setItem(storageKey, JSON.stringify({ team, show, similarTo, page, tiles, topology }));
    } catch {}
  }, [storageKey, team, show, similarTo, page, tiles, topology]);

  function refresh(next: { team?: 'A' | 'B'; show?: string; similarTo?: string | null } = {}) {
    const t = next.team ?? team;
    const s = next.show ?? (t !== team && !COMMON_FILTERS.includes(show) ? 'open' : show);
    const sim = next.similarTo === undefined ? (t === team ? similarTo : null) : next.similarTo;
    // Кисть — игрок одной команды: на кадрах другой она назначила бы игрока чужой стороне.
    if (t !== team) setBrush(null);
    setTeam(t);
    setShow(s);
    setSimilarTo(sim);
    setPage(0);
    setSelected([]);
    setAnchor(null);
    setClashed([]);
    setTiles(gridOrder(index, candidates, t, assignments, s, sim, model));
  }
  function apply(keys: string[], value: string) {
    const picked = keys.flatMap((k) => {
      const c = byKey.get(k);
      return c?.team === team ? [c] : [];
    });
    const { next, skipped, blockedBy: by } = applyClass(index, assignments, picked, value);
    setClashed(skipped);
    setBlockedBy(by);
    if (next !== assignments) onChange(next);
    return skipped;
  }
  // Быстрый просмотр: листание плиток (страница сетки идёт за плиткой) и назначение с переходом к следующей.
  const peekIndex = peek ? tiles.indexOf(peek) : -1;
  const peekPrev = peekIndex > 0 ? tiles[peekIndex - 1] : null;
  const peekNext = peekIndex >= 0 && peekIndex < tiles.length - 1 ? tiles[peekIndex + 1] : null;
  function peekAt(key: string | null) {
    setMoveError('');
    setPeek(key);
    if (key) setPage(Math.floor(tiles.indexOf(key) / PAGE_TILES));
  }
  function peekAssign(value: string) {
    if (!peek || disabled || moving) return;
    setMoveError('');
    // Не назначено из-за одновременности — остаёмся на плитке: причина видна в окне.
    if (apply([peek], value).includes(peek)) return;
    peekAt(peekNext);
  }
  async function moveTile(playerId: string) {
    if (!peeked || !onCommand || disabled || moving) return;
    setMoveError('');
    const check = applyClass(index, assignments, [peeked], playerId);
    setClashed(check.skipped);
    setBlockedBy(check.blockedBy);
    if (check.skipped.length) return;
    setMoving(true);
    try {
      // Change the side and the UUID atomically. A plain assignment cannot cross teams.
      await onCommand(peeked.trackIds.map((track_id) => ({ track_id, cuts: [], parts: [{ player_id: playerId }] })));
      setSelected((keys) => keys.filter((key) => key !== peeked.key));
      setAnchor((key) => (key === peeked.key ? null : key));
      setPeek((key) => (key === peeked.key ? peekNext : key));
    } catch (error) {
      setMoveError(errorText(error));
    } finally {
      setMoving(false);
    }
  }
  // Кнопка или клавиша класса: меняет кисть; при выделении — присваивает класс всем выделенным.
  function choose(value: string) {
    if (disabled) return;
    setBrush(value);
    if (!selected.length) return;
    apply(selected, value);
    setSelected([]);
    setAnchor(null);
  }
  function click(key: string, e: Click) {
    if (e.shiftKey && anchor) {
      setSelected((s) => [...new Set([...s, ...rangeKeys(tiles, anchor, key)])]);
      return;
    }
    if (e.ctrlKey || e.metaKey) {
      setSelected((s) => (s.includes(key) ? s.filter((k) => k !== key) : [...s, key]));
      setAnchor(key);
      return;
    }
    const c = byKey.get(key);
    if (disabled || brush === null || !c) return;
    const d = decisionOf(assignments, c.trackIds);
    const same = (brush === 'exclude' && d.kind === 'excluded') || (d.kind === 'player' && d.playerId === brush);
    apply([key], same ? '' : brush);
  }
  useEffect(() => {
    if (lastTopology.current !== topology) {
      lastTopology.current = topology;
      refresh();
    }
  });
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.target instanceof HTMLElement && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const player = players.find((p) => p.key && p.key === e.key);
      if (peek) {
        if (moving || e.repeat) return;
        if (e.shiftKey && /^Digit[0-9]$/.test(e.code)) {
          const rival = rivals.find((p) => p.key === e.code.slice(-1));
          if (rival) void moveTile(rival.id);
          e.preventDefault();
          return;
        }
        // В быстром просмотре: ← → — соседние плитки, клавиша класса — назначить и открыть следующую.
        const value = player ? player.id : EXCLUDE_KEYS.includes(e.key) ? 'exclude' : e.key === 'Delete' ? '' : null;
        if (e.key === 'ArrowLeft' && peekPrev) peekAt(peekPrev);
        else if (e.key === 'ArrowRight' && peekNext) peekAt(peekNext);
        else if (value !== null && !disabled) peekAssign(value);
        else return;
        e.preventDefault();
        return;
      }
      if (disabled) return;
      if (player) choose(player.id);
      else if (EXCLUDE_KEYS.includes(e.key)) choose('exclude');
      else if (e.key === 'Delete') choose('');
      else if (e.key === 'Escape') setSelected([]);
      else return;
      e.preventDefault();
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });
  const peeked = peek ? byKey.get(peek) : undefined;
  const label = (c: Candidate) => {
    const d = decisionOf(assignments, c.trackIds);
    if (d.kind === 'player') return names.get(d.playerId ?? '') ?? '';
    if (d.kind === 'excluded') return 'не игрок';
    return d.kind === 'mixed' ? 'разные' : '';
  };

  return (
    <section className="identity-grid" aria-label="Сетка разметки">
      <div className="similar-head">
        <div className="segmented review-mode" role="group" aria-label="Команда">
          {(['A', 'B'] as const).map((t) => (
            <button type="button" key={t} aria-pressed={team === t} onClick={() => refresh({ team: t })}>
              {run.context.teams[sideMap[t]].name}
            </button>
          ))}
        </div>
        <label className="field">
          <span>Показать</span>
          <select aria-label="Показать" value={show} onChange={(e) => refresh({ show: e.target.value })}>
            <option value="open">Неназначенные</option>
            {players.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
            <option value="excluded">Не игроки матча</option>
            <option value="all">Все</option>
          </select>
        </label>
        <label className="field">
          <span>Порядок</span>
          <select
            aria-label="Порядок"
            value={similarTo ?? ''}
            onChange={(e) => refresh({ similarTo: e.target.value || null })}
          >
            <option value="">По времени</option>
            {players
              .filter((p) => p.mean)
              .map((p) => (
                <option key={p.id} value={p.id}>
                  Похожие на {p.label}
                </option>
              ))}
          </select>
        </label>
        <button type="button" onClick={() => refresh()}>
          Обновить
        </button>
      </div>
      <GroupingProgress tracks={own.flatMap((c) => c.trackIds)} cards={own.length} assignments={assignments} />
      <div className="grid-brush" role="group" aria-label="Кисть">
        {players.map((p) => (
          <button
            type="button"
            key={p.id}
            aria-pressed={brush === p.id}
            disabled={disabled}
            onClick={() => choose(p.id)}
          >
            {p.key ? `${p.key} · ` : ''}
            {p.label}
          </button>
        ))}
        <button type="button" aria-pressed={brush === 'exclude'} disabled={disabled} onClick={() => choose('exclude')}>
          X · Не игрок матча
        </button>
        <button type="button" aria-pressed={brush === ''} disabled={disabled} onClick={() => choose('')}>
          Delete · Снять
        </button>
      </div>
      <div className="row wrap">
        <span className="muted small num" role="status" aria-label="Выделение">
          выделено: {selected.length}
        </span>
        <button type="button" disabled={!visible.length} onClick={() => setSelected(visible)}>
          Выделить все на странице
        </button>
        <button type="button" disabled={!selected.length} onClick={() => setSelected([])}>
          Снять выделение
        </button>
      </div>
      {visible.length ? (
        <ul className="grid-tiles">
          {visible.map((key) => {
            const c = byKey.get(key);
            if (!c) return null;
            const on = selected.includes(key);
            const bad = clashed.includes(key);
            return (
              <li key={key}>
                <button
                  type="button"
                  className={`grid-tile${on ? ' selected' : ''}${bad ? ' clash' : ''}`}
                  aria-label={`Фрагмент ${clock(c.span[0])}–${clock(c.span[1])}`}
                  aria-pressed={on}
                  title={bad ? blockText(key) : undefined}
                  onClick={(e) => click(key, e)}
                >
                  <CandidateThumb run={run} index={index} candidate={c} className="tile" />
                  <span className="grid-label">{label(c) || '—'}</span>
                  <span className="muted small num">
                    {clock(c.span[0])}–{clock(c.span[1])}
                  </span>
                </button>
                <div className="grid-actions">
                  <button
                    type="button"
                    className="grid-peek"
                    aria-label={`Кадры фрагмента ${clock(c.span[0])}–${clock(c.span[1])}`}
                    title="Начало, середина и конец каждого фрагмента"
                    onClick={() => peekAt(key)}
                  >
                    Кадры
                  </button>
                  {onPaint && (
                    <button
                      type="button"
                      className="grid-paint"
                      disabled={disabled}
                      aria-label={`Раскрасить кадры фрагмента ${clock(c.span[0])}–${clock(c.span[1])}`}
                      title="Раскрасить кадры по игрокам: разрез трека на части"
                      onClick={() => onPaint(c)}
                    >
                      Раскрасить
                    </button>
                  )}
                </div>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="muted">Кадров этого класса нет.</p>
      )}
      {peek && peeked && (
        <GlimpseDialog
          run={run}
          trackIds={peeked.trackIds}
          title={`Кадры ${clock(peeked.span[0])}–${clock(peeked.span[1])}`}
          status={[
            `Плитка ${peekIndex + 1} из ${tiles.length}`,
            label(peeked) ? `сейчас: ${label(peeked)}` : 'не назначена',
            ...(clashed.includes(peek) ? [`не назначено: ${blockText(peek)}`] : []),
          ].join(' · ')}
          prefetch={peekNext ? byKey.get(peekNext)?.trackIds : undefined}
          onPrev={!moving && peekPrev ? () => peekAt(peekPrev) : undefined}
          onNext={!moving && peekNext ? () => peekAt(peekNext) : undefined}
          onClose={() => peekAt(null)}
          actions={
            moving ? (
              <span role="status">Сохраняем команду и игрока…</span>
            ) : disabled ? undefined : (
              <>
                <div className="glimpse-scope">
                  <strong>Назначить всю плитку</strong>
                  {onPaint && (
                    <button
                      type="button"
                      onClick={() => {
                        peekAt(null);
                        onPaint(peeked);
                      }}
                    >
                      Разметить по кадрам
                    </button>
                  )}
                </div>
                {moveError && (
                  <p role="alert" className="warning">
                    {moveError}
                  </p>
                )}
                <div className="glimpse-rosters">
                  {([team, other] as const).map((code) => {
                    const opponent = code !== team;
                    const roster = opponent ? rivals : players;
                    const decision = decisionOf(assignments, peeked.trackIds);
                    return (
                      <fieldset key={code} disabled={opponent && !onCommand}>
                        <legend>{run.context.teams[sideMap[code]].name}</legend>
                        <span className="muted small">{opponent ? 'Смена · Shift + 1–0' : 'Текущая · 1–0'}</span>
                        <div className="glimpse-players">
                          {!roster.length && <span className="muted small">Нет участников</span>}
                          {roster.map((p) => (
                            <button
                              type="button"
                              key={p.id}
                              className="glimpse-player"
                              aria-pressed={decision.kind === 'player' && decision.playerId === p.id}
                              onClick={() => (opponent ? void moveTile(p.id) : peekAssign(p.id))}
                            >
                              {p.key ? `${opponent ? '⇧' : ''}${p.key} · ` : ''}
                              {p.label}
                            </button>
                          ))}
                        </div>
                      </fieldset>
                    );
                  })}
                </div>
                <button
                  type="button"
                  aria-pressed={decisionOf(assignments, peeked.trackIds).kind === 'excluded'}
                  onClick={() => peekAssign('exclude')}
                >
                  X · Не игрок матча
                </button>
                <button type="button" onClick={() => peekAssign('')}>
                  Снять
                </button>
              </>
            )
          }
          hint={
            onPaint
              ? 'Выбор соперника меняет команду всей плитки. Если игрок меняется внутри трека, выберите «Разметить по кадрам».'
              : '← → — соседние плитки, Esc — закрыть.'
          }
        />
      )}
      {clashed.length > 0 && (
        <div className="warning small">
          <p role="status" aria-label="Не назначено">
            Не назначено из-за одновременности: {clashed.length}
            {clashed.slice(0, 3).map((key) => {
              const c = byKey.get(key);
              return c ? ` · ${clock(c.span[0])}–${clock(c.span[1])}: ${blockText(key)}` : '';
            })}
            {clashed.length > 3 ? ' · …' : ''}
          </p>
          {onInspect && (
            <div className="row wrap">
              {clashed.slice(0, 3).map((key) => {
                const candidate = byKey.get(key);
                const other = blockedBy[key];
                return candidate && other != null ? (
                  <button
                    type="button"
                    key={key}
                    disabled={disabled}
                    onClick={() => onInspect({ ids: candidate.trackIds, blockers: [other] })}
                  >
                    Проверить треки {candidate.trackIds.join(', ')} и {other}
                  </button>
                ) : null;
              })}
            </div>
          )}
        </div>
      )}
      {pages > 1 && (
        <div className="row">
          <button type="button" disabled={page === 0} onClick={() => setPage(page - 1)}>
            Назад
          </button>
          <span className="muted small num">
            {page + 1} из {pages}
          </span>
          <button type="button" disabled={page >= pages - 1} onClick={() => setPage(page + 1)}>
            Дальше
          </button>
        </div>
      )}
    </section>
  );
}
