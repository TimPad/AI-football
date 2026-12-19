import { useEffect, useMemo, useRef, useState } from 'react';
import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import { CandidateThumb } from './CandidateThumb';
import { assignGroup, candidatesOf, clock, decisionOf, gridGroups, trackTopology } from './candidates';
import { available, confidentHint, eventCount, queueOrder, queuePlayers } from './queue';
import { blocker, clash, lookIndex, trackSpan } from './similar';
import type { TrackInspection } from './TrackSplitEditor';
import { useMatchModel } from './useMatchModel';

type Step = { key: string; before: AnalysisAssignment[] };
const EXCLUDE_KEYS = ['x', 'X', 'ч', 'Ч'];

// Очередь разметки: один неназначенный фрагмент команды за раз, кнопки игроков в постоянном порядке. Порядок —
// снимок по приоритету: после решения ничего не перестраивается, пропущенные проходят отдельным кругом.
export function IdentityQueue({
  run,
  assignments,
  sideMap,
  absent,
  disabled,
  inspecting,
  onInspect,
  onChange,
}: {
  run: AnalysisRun;
  assignments: AnalysisAssignment[];
  sideMap: AnalysisRun['side_map'];
  absent: string[];
  disabled: boolean;
  inspecting?: boolean;
  onInspect?: (inspection: TrackInspection) => void;
  onChange: (next: AnalysisAssignment[]) => void;
}) {
  const index = useMemo(() => lookIndex(run), [run]);
  // После «Групп» у части цепочки уже может быть игрок. В очередь попадает только свободная часть.
  const candidates = useMemo(() => candidatesOf(run, gridGroups(run, assignments)), [run, assignments]);
  const byKey = useMemo(() => new Map(candidates.map((c) => [c.key, c])), [candidates]);
  const [team, setTeam] = useState<'A' | 'B'>('A');
  const [order, setOrder] = useState(() => queueOrder(candidates, 'A', assignments, run.track_event_counts));
  const [pos, setPos] = useState(0);
  const [skipped, setSkipped] = useState<string[]>([]);
  const [history, setHistory] = useState<Step[]>([]);
  const grouping = trackTopology(run);
  const lastGrouping = useRef(grouping);
  const open = (key: string) => {
    const candidate = byKey.get(key);
    return !!candidate && decisionOf(assignments, candidate.trackIds).kind === 'none';
  };
  const at = order.findIndex((k, i) => i >= pos && open(k) && !skipped.includes(k));
  const current = at >= 0 ? byKey.get(order[at]) : undefined;
  const players = queuePlayers(index, run.context.rosters, sideMap[team], absent, assignments);
  const model = useMatchModel(
    index,
    candidates,
    team,
    players.map((p) => p.id),
    assignments,
  );
  const hint = current ? confidentHint(index, players, current, model) : null;
  const left = order.filter(open).length;
  const events = current ? eventCount(current, run.track_event_counts) : 0;

  function restart(nextTeam: 'A' | 'B', keys?: string[]) {
    setTeam(nextTeam);
    setOrder(keys ?? queueOrder(candidates, nextTeam, assignments, run.track_event_counts));
    setPos(0);
    setSkipped([]);
    setHistory([]);
  }
  function decide(value: string) {
    if (!current || disabled) return;
    setHistory((h) => [...h, { key: current.key, before: assignments }]);
    setPos(at + 1);
    onChange(assignGroup(assignments, current.trackIds, value));
  }
  function choosePlayer(player: (typeof players)[number]) {
    if (!current || disabled) return;
    if (available(index, player, current)) decide(player.id);
    else
      onInspect?.({ ids: current.trackIds, blockers: player.own.filter((id) => clash(index, [id], current.trackIds)) });
  }
  function skip() {
    if (!current) return;
    setSkipped((s) => [...s, current.key]);
    setPos(at + 1);
  }
  function undo() {
    const step = history[history.length - 1];
    if (!step || disabled) return;
    setHistory((h) => h.slice(0, -1));
    setPos(Math.max(0, order.indexOf(step.key)));
    // Не участвовавшему после решения фрагменты не возвращаются: сервер такую разметку не примет.
    onChange(step.before.filter((a) => !a.player_id || !absent.includes(a.player_id)));
  }
  useEffect(() => {
    if (lastGrouping.current !== grouping) {
      lastGrouping.current = grouping;
      restart(team);
    }
  });
  useEffect(() => {
    if (inspecting) return;
    function onKey(e: KeyboardEvent) {
      if (e.target instanceof HTMLElement && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const player = players.find((p) => p.key && p.key === e.key);
      if (player) {
        e.preventDefault();
        choosePlayer(player);
      } else if (EXCLUDE_KEYS.includes(e.key)) {
        e.preventDefault();
        decide('exclude');
      } else if (e.key === ' ') {
        e.preventDefault();
        skip();
      } else if (e.key === 'Backspace') {
        e.preventDefault();
        undo();
      }
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  return (
    <section className="identity-queue" aria-label="Очередь разметки">
      <div className="similar-head">
        <div className="segmented review-mode" role="group" aria-label="Команда">
          {(['A', 'B'] as const).map((t) => (
            <button type="button" key={t} aria-pressed={team === t} onClick={() => restart(t)}>
              {run.context.teams[sideMap[t]].name}
            </button>
          ))}
        </div>
        <span className="muted small num" role="status" aria-label="Прогресс очереди">
          {current ? `фрагмент ${at + 1} из ${order.length} · ` : ''}осталось {left}
        </span>
      </div>
      {current ? (
        <div className="queue-body">
          <CandidateThumb run={run} index={index} candidate={current} className="queue" />
          <div className="queue-side">
            <p className="queue-title num">
              {clock(current.span[0])}–{clock(current.span[1])} · {Math.round(current.seconds)} с
              {current.goalkeeper ? ' · вратарь' : ''}
              {events > 0 ? ` · Пасы и удары: ${events}` : ''}
            </p>
            <p className="muted small">
              {hint ? `похож на ${players.find((p) => p.id === hint)?.label} (уверенно)` : 'подсказки нет'}
            </p>
            <div className="queue-players" role="group" aria-label="Игрок фрагмента">
              {players.map((p) => {
                const free = available(index, p, current);
                const by = free ? null : blocker(index, p.own, current.trackIds);
                const span = by != null ? trackSpan(index, by) : null;
                return (
                  <button
                    type="button"
                    key={p.id}
                    className={`queue-player${p.id === hint ? ' hinted' : ''}`}
                    disabled={disabled || (!free && !onInspect)}
                    title={
                      free
                        ? undefined
                        : span
                          ? `На площадке в это время: фрагмент ${clock(span[0])}–${clock(span[1])}`
                          : 'На площадке в это время'
                    }
                    onClick={() => choosePlayer(p)}
                  >
                    {p.key ? `${p.key} · ` : ''}
                    {p.label}
                    {!free && onInspect ? ' · сверить пересечение' : ''}
                  </button>
                );
              })}
            </div>
            <div className="row wrap">
              <button type="button" disabled={disabled} onClick={() => decide('exclude')}>
                X · Не игрок матча
              </button>
              <button type="button" onClick={skip}>
                Пробел · Пропустить
              </button>
              <button type="button" disabled={disabled || !history.length} onClick={undo}>
                Назад
              </button>
              {onInspect && (
                <button type="button" disabled={disabled} onClick={() => onInspect({ ids: current.trackIds })}>
                  {current.trackIds.length > 1 ? 'Проверить склейку' : 'Разрезать трек'}
                </button>
              )}
            </div>
          </div>
        </div>
      ) : (
        <div className="row wrap">
          <p className="muted">
            Все фрагменты команды в очереди размечены{skipped.length ? `, пропущено: ${skipped.length}` : ''}.
          </p>
          {skipped.length > 0 && (
            <button type="button" onClick={() => restart(team, skipped.filter(open))}>
              Пройти пропущенные
            </button>
          )}
          <button type="button" disabled={disabled || !history.length} onClick={undo}>
            Назад
          </button>
        </div>
      )}
    </section>
  );
}
