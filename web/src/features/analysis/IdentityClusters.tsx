import { useEffect, useMemo, useRef, useState } from 'react';
import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import { GlimpseDialog } from './CandidateGlimpse';
import { CandidateThumb } from './CandidateThumb';
import { type Candidate, clock, decisionOf, type GroupDecision } from './candidates';
import {
  type Cluster,
  clusterProgress,
  clusterStatus,
  clustersOf,
  finishCluster,
  nextPlaceholder,
  placeholders,
  strictClusters,
} from './clusters';
import { GroupingProgress } from './GroupingProgress';
import { queuePlayers } from './queue';
import { lookIndex, trackSpan } from './similar';
import type { TrackInspection } from './TrackSplitEditor';

const EXCLUDE_KEYS = ['x', 'X', 'ч', 'Ч'];
const fragmentsText = (n: number) => {
  const tail = n % 100 >= 11 && n % 100 <= 14 ? 'ов' : n % 10 === 1 ? '' : n % 10 >= 2 && n % 10 <= 4 ? 'а' : 'ов';
  return `${n} фрагмент${tail}`;
};

// «Группы»: обработчик собрал похожие фрагменты (analytics/track_clusters), человек называет группу целиком,
// отметив «не он» на чужих плитках. Порядок списка — снимок при открытии или смене команды; остатки — в «Сетке».
export function IdentityClusters({
  run,
  assignments,
  sideMap,
  absent,
  disabled,
  onRemaining,
  onInspect,
  onPaint,
  onChange,
}: {
  run: AnalysisRun;
  assignments: AnalysisAssignment[];
  sideMap: AnalysisRun['side_map'];
  absent: string[];
  disabled: boolean;
  onRemaining?: (team: 'A' | 'B') => void;
  onInspect?: (inspection: TrackInspection) => void;
  /** Раскраска кадров фрагмента: разрез трека и метки частей. */
  onPaint?: (candidate: Candidate) => void;
  onChange: (next: AnalysisAssignment[]) => void;
}) {
  const index = useMemo(() => lookIndex(run), [run]);
  const [team, setTeam] = useState<'A' | 'B'>('A');
  const [strict, setStrict] = useState(true);
  const lists = useMemo(() => {
    const build = (side: 'A' | 'B') => {
      const original = clustersOf(run, side);
      return { original, strict: strictClusters(original, index, side) };
    };
    return { A: build('A'), B: build('B') };
  }, [run, index]);
  const listFor = (side: 'A' | 'B', refine: boolean) => (refine ? lists[side].strict : lists[side].original);
  const clusters = useMemo(
    () => new Map((strict ? lists[team].strict : lists[team].original).map((c) => [c.id, c])),
    [lists, team, strict],
  );
  const [snapshot, setSnapshot] = useState(() => lists.A.strict.map((c) => c.id));
  const shown = snapshot.flatMap((id) => {
    const cluster = clusters.get(id);
    return cluster ? [cluster] : [];
  });
  const [openId, setOpenId] = useState<number | null>(() => snapshot[0] ?? null);
  const listRef = useRef<HTMLOListElement>(null);
  const current = openId != null ? clusters.get(openId) : undefined;
  const [marked, setMarked] = useState<Set<number>>(new Set());
  const [choice, setChoice] = useState<string | null>(() => (current ? presetOf(current) : null));
  const [picking, setPicking] = useState(false);
  const [clashed, setClashed] = useState<number[]>([]);
  const [blockedBy, setBlockedBy] = useState<Record<number, number>>({});
  const [peek, setPeek] = useState<number | null>(null);
  const side = sideMap[team];
  const players = queuePlayers(index, run.context.rosters, side, absent, assignments);
  const stubs = placeholders(run, side).filter((p) => !absent.includes(p.id));
  const names = useMemo(
    () =>
      new Map(
        run.context.rosters.map((p) => [
          p.player_id,
          `${p.shirt_number ? `№${p.shirt_number} ` : ''}${p.display_name}`,
        ]),
      ),
    [run],
  );
  const progress = clusterProgress(run, team, shown, assignments);
  const statuses = new Map(shown.map((cluster) => [cluster.id, clusterStatus(assignments, cluster)]));
  const mixed = shown.filter((c) => statuses.get(c.id)?.kind === 'mixed');
  const nextMixed = mixed[mixed.findIndex((c) => c.id === openId) + 1] ?? mixed[0];

  function presetOf(cluster: Cluster): string | null {
    const status = clusterStatus(assignments, cluster);
    return status.kind === 'player' ? (status.playerId ?? null) : status.kind === 'excluded' ? 'exclude' : null;
  }
  function open(cluster: Cluster | undefined) {
    if (cluster?.team === team) {
      listRef.current
        ?.querySelector(`[data-cluster="${cluster.id}"]`)
        ?.scrollIntoView?.({ block: 'nearest', inline: 'nearest' });
    }
    setOpenId(cluster?.id ?? null);
    setMarked(new Set());
    setChoice(cluster ? presetOf(cluster) : null);
    setPicking(false);
    setClashed([]);
    setBlockedBy({});
    setPeek(null);
  }
  function switchTeam(next: 'A' | 'B', refine = strict) {
    if (next === team && refine === strict) return;
    const list = listFor(next, refine);
    setStrict(refine);
    setTeam(next);
    setSnapshot(list.map((c) => c.id));
    open(list.find((c) => clusterStatus(assignments, c).kind === 'none') ?? list[0]);
  }
  function toggle(id: number) {
    if (disabled) return;
    setMarked((m) => {
      const next = new Set(m);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }
  function choose(value: string) {
    if (disabled) return;
    setChoice(value);
    setPicking(false);
  }
  function newPlayer() {
    const free = nextPlaceholder(run, side, assignments, absent);
    if (free) choose(free);
    else setPicking(true);
  }
  function ready() {
    if (!current || choice === null || disabled) return;
    const result = finishCluster(index, assignments, current, marked, choice);
    setClashed(result.skipped);
    setBlockedBy(result.blockedBy);
    if (result.next !== assignments) onChange(result.next);
    // Пропущенный фрагмент держит группу открытой: причина и мешающий фрагмент видны здесь.
    if (result.skipped.length) return;
    const below = shown.slice(shown.indexOf(current) + 1).find((c) => clusterStatus(result.next, c).kind === 'none');
    if (below) open(below);
  }
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (peek != null || disabled) return;
      if (e.target instanceof HTMLElement && ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const player = players.find((p) => p.key && p.key === e.key);
      if (player) choose(player.id);
      else if (EXCLUDE_KEYS.includes(e.key)) choose('exclude');
      else return;
      e.preventDefault();
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  const statusText = (status: GroupDecision) =>
    status.kind === 'player'
      ? (names.get(status.playerId ?? '') ?? '')
      : status.kind === 'excluded'
        ? 'исключена'
        : status.kind === 'mixed'
          ? 'смешанная'
          : 'не разобрана';
  const tileText = (id: number) => {
    const d = decisionOf(assignments, [id]);
    return d.kind === 'player' ? (names.get(d.playerId ?? '') ?? '') : d.kind === 'excluded' ? 'не игрок' : '—';
  };
  const blockText = (id: number) => {
    const span = blockedBy[id] != null ? trackSpan(index, blockedBy[id]) : null;
    return span ? `мешает фрагмент ${clock(span[0])}–${clock(span[1])} этого игрока` : 'игрок на площадке в это время';
  };
  const spanText = (c: Candidate) => `${clock(c.span[0])}–${clock(c.span[1])}`;
  const peeked = peek != null ? current?.fragments.find((c) => c.trackIds[0] === peek) : undefined;

  return (
    <section className="identity-clusters" aria-label="Группы разметки">
      <div className="similar-head">
        <div className="segmented review-mode" role="group" aria-label="Команда">
          {(['A', 'B'] as const).map((t) => (
            <button type="button" key={t} aria-pressed={team === t} onClick={() => switchTeam(t)}>
              {run.context.teams[sideMap[t]].name}
            </button>
          ))}
        </div>
        {lists[team].strict !== lists[team].original && (
          <label className="row small">
            <input type="checkbox" checked={strict} onChange={(event) => switchTeam(team, event.target.checked)} />
            Строгая группировка
          </label>
        )}
        <output className="muted small num" aria-label="Прогресс групп">
          Группы {progress.decided}/{progress.total} · с игроком {Math.round(progress.share * 100)}% времени треков
        </output>
      </div>
      <GroupingProgress tracks={progress.tracks} cards={progress.cards} assignments={assignments}>
        {nextMixed && (
          <button
            type="button"
            className="grouping-mixed"
            disabled={nextMixed === current}
            onClick={() => open(nextMixed)}
          >
            Разные решения · {mixed.length}
          </button>
        )}
        {onRemaining && progress.remaining > 0 && (
          <button type="button" onClick={() => onRemaining(team)}>
            Остаток в сетке
          </button>
        )}
      </GroupingProgress>
      {shown.length ? (
        <div className="clusters-layout">
          <ol key={team + String(strict)} ref={listRef} className="cluster-list" aria-label="Список групп">
            {shown.map((cluster) => {
              const status = statuses.get(cluster.id) ?? { kind: 'none' };
              return (
                <li key={cluster.id} data-cluster={cluster.id}>
                  <button
                    type="button"
                    className="cluster-row"
                    aria-pressed={openId === cluster.id}
                    onClick={() => open(cluster)}
                  >
                    <span className="cluster-thumbs" title="Типичные кадры группы">
                      {cluster.typical.map((c) => (
                        <CandidateThumb key={c.key} run={run} index={index} candidate={c} className="cluster-thumb" />
                      ))}
                    </span>
                    <span className="cluster-meta">
                      <span className="num">{clock(cluster.seconds)}</span>
                      <span className="muted small"> · {fragmentsText(cluster.fragments.length)} · </span>
                      <span className="cluster-status">{statusText(status)}</span>
                      {!!progress.pending.get(cluster.id) && status.kind !== 'none' && (
                        <span className="muted small"> · без решения {progress.pending.get(cluster.id)}</span>
                      )}
                    </span>
                  </button>
                </li>
              );
            })}
          </ol>
          {current && (
            <div className="cluster-detail">
              {strict && lists[team].strict !== lists[team].original && (
                <span className="muted small">
                  Проверено сходство каждой пары. Фрагменты из групп короче 20 с доступны в «Сетке».
                </span>
              )}
              {statuses.get(current.id)?.kind === 'mixed' && (
                <p className="warning small">В группе разные решения. Выбор коснётся только свободных фрагментов.</p>
              )}
              <div className="grid-brush" role="group" aria-label="Игрок группы">
                {players.map((p) => (
                  <button
                    type="button"
                    key={p.id}
                    aria-pressed={choice === p.id}
                    disabled={disabled}
                    onClick={() => choose(p.id)}
                  >
                    {p.key ? `${p.key} · ` : ''}
                    {p.label}
                  </button>
                ))}
                {stubs.length > 0 && (
                  <button type="button" disabled={disabled} onClick={newPlayer}>
                    Новый игрок
                  </button>
                )}
                <button
                  type="button"
                  aria-pressed={choice === 'exclude'}
                  disabled={disabled}
                  title="X · Не игрок матча"
                  onClick={() => choose('exclude')}
                >
                  Исключить группу
                </button>
              </div>
              {picking && (
                <div className="grid-brush" role="group" aria-label="Заглушки состава">
                  {stubs.map((p) => (
                    <button type="button" key={p.id} disabled={disabled} onClick={() => choose(p.id)}>
                      {p.label}
                    </button>
                  ))}
                </div>
              )}
              <div className="row wrap">
                <button type="button" className="primary" disabled={disabled || choice === null} onClick={ready}>
                  Группа готова
                </button>
                <span className="muted small">Сначала менее похожие кадры. Нажмите на чужие, чтобы пропустить их.</span>
              </div>
              {clashed.length > 0 && (
                <div className="warning small">
                  <p role="status" aria-label="Не назначено">
                    Не назначено из-за одновременности: {clashed.length}
                    {clashed.slice(0, 3).map((id) => {
                      const c = current.fragments.find((f) => f.trackIds[0] === id);
                      return c ? ` · ${spanText(c)}: ${blockText(id)}` : '';
                    })}
                    {clashed.length > 3 ? ' · …' : ''}
                  </p>
                  {onInspect && (
                    <div className="row wrap">
                      {clashed.slice(0, 3).map((id) =>
                        blockedBy[id] != null ? (
                          <button
                            type="button"
                            key={id}
                            disabled={disabled}
                            onClick={() => onInspect({ ids: [id], blockers: [blockedBy[id]] })}
                          >
                            Показать мешающий
                          </button>
                        ) : null,
                      )}
                    </div>
                  )}
                </div>
              )}
              <ul className="grid-tiles">
                {current.fragments.map((c) => {
                  const id = c.trackIds[0];
                  const off = marked.has(id);
                  return (
                    <li key={c.key}>
                      <button
                        type="button"
                        className={`grid-tile${off ? ' marked' : ''}${clashed.includes(id) ? ' clash' : ''}`}
                        aria-label={`Фрагмент ${spanText(c)}`}
                        aria-pressed={off}
                        onClick={() => toggle(id)}
                      >
                        <CandidateThumb run={run} index={index} candidate={c} className="tile" />
                        <span className="grid-label">
                          {tileText(id)}
                          {off ? ' · не он' : ''}
                        </span>
                        <span className="muted small num">{spanText(c)}</span>
                      </button>
                      <div className="grid-actions">
                        <button
                          type="button"
                          className="grid-peek"
                          aria-label={`Кадры фрагмента ${spanText(c)}`}
                          title="Начало, середина и конец фрагмента"
                          onClick={() => setPeek(id)}
                        >
                          Кадры
                        </button>
                        {onPaint && (
                          <button
                            type="button"
                            className="grid-paint"
                            disabled={disabled}
                            aria-label={`Раскрасить кадры фрагмента ${spanText(c)}`}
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
            </div>
          )}
        </div>
      ) : (
        <p className="muted">Групп от 20 с у этой команды нет — разметка в «Сетке».</p>
      )}
      {peeked && (
        <GlimpseDialog
          run={run}
          trackIds={peeked.trackIds}
          title={`Кадры ${spanText(peeked)}`}
          status={tileText(peeked.trackIds[0]) === '—' ? 'не назначен' : `сейчас: ${tileText(peeked.trackIds[0])}`}
          onClose={() => setPeek(null)}
        />
      )}
    </section>
  );
}
