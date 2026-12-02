import { useEffect, useState } from 'react';
import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import { clock, HANDOFF_S, identityConflicts } from './candidates';
import { DUPLICATE_REASON, overlapOf, type PaintedTrack } from './paint';
import { TrackPainter } from './TrackPainter';
import { prefetchPaintFrames } from './usePaintFrames';

type Track = AnalysisRun['tracks'][number];
/** Конфликт из снимка: игрок и отрезок видео, где он стоял в двух треках сразу. */
export type ConflictItem = { playerId: string; keep: number; drop: number; span: [number, number] };

/** Самый длинный общий отрезок двух треков. */
export function overlapSpan(a: Track | undefined, b: Track | undefined): [number, number] | null {
  return overlapOf(a?.intervals ?? [], b?.intervals ?? []);
}

export function conflictItems(run: AnalysisRun, assignments: AnalysisAssignment[]): ConflictItem[] {
  const byId = new Map(run.tracks.map((t) => [t.track_id, t]));
  return identityConflicts(run, assignments)
    .map((c) => ({ ...c, span: overlapSpan(byId.get(c.keep), byId.get(c.drop)) ?? [0, 0] }))
    .sort((a, b) => a.span[0] - b.span[0]);
}

/** Нынешняя пара того же игрока в отрезке конфликта (треки могли быть разрезаны); нет — конфликт решён. */
export function livePair(run: AnalysisRun, assignments: AnalysisAssignment[], item: ConflictItem) {
  return conflictItems(run, assignments).find(
    (c) => c.playerId === item.playerId && Math.min(c.span[1], item.span[1]) - Math.max(c.span[0], item.span[0]) > 0,
  );
}

// Вкладка «Конфликты»: один игрок в двух треках одновременно дольше 3 с — сервер не подтвердит такую версию.
// Оба трека рядом в раскраске: перекрасить неверные кадры. Список — снимок до «Обновить список».
export function ConflictsPanel({
  run,
  assignments,
  sideMap,
  absent,
  disabled,
  busy,
  onDraft,
  onCommand,
}: {
  run: AnalysisRun;
  assignments: AnalysisAssignment[];
  sideMap: AnalysisRun['side_map'];
  absent: string[];
  disabled: boolean;
  busy?: boolean;
  onDraft: (next: AnalysisAssignment[]) => void;
  onCommand: (tracks: PaintedTrack[]) => Promise<unknown>;
}) {
  const [items, setItems] = useState(() => conflictItems(run, assignments));
  const [at, setAt] = useState(0);
  const [advance, setAdvance] = useState(false);
  const byId = new Map(run.tracks.map((t) => [t.track_id, t]));
  const live = items.map((item) => livePair(run, assignments, item));
  const solved = live.filter((pair) => !pair).length;
  const index = Math.min(at, Math.max(0, items.length - 1));
  const item = items[index];
  const pair = live[index];
  // После сохранения — следующий нерешённый конфликт снимка (по кругу).
  useEffect(() => {
    if (!advance) return;
    setAdvance(false);
    const order = [...items.keys()].map((k) => (index + 1 + k) % items.length);
    const next = order.find((k) => livePair(run, assignments, items[k]));
    if (next !== undefined) setAt(next);
  }, [advance, items, index, run, assignments]);
  useEffect(() => {
    const following = live[index + 1];
    if (following) prefetchPaintFrames(run, [following.keep, following.drop]);
  });
  const name = (id: string) => {
    const p = run.context.rosters.find((x) => x.player_id === id);
    return p ? `${p.shirt_number ? `№${p.shirt_number} ` : ''}${p.display_name}` : 'Игрок';
  };
  const title = (id: number) => {
    const t = byId.get(id);
    if (!t) return `Трек ${id}`;
    const seconds = t.intervals.reduce((s, [a, b]) => s + b - a, 0);
    return `Трек ${id} · ${clock(t.intervals[0][0])}–${clock(t.intervals[t.intervals.length - 1][1])} · ${Math.round(seconds)} с`;
  };
  const refresh = () => {
    setItems(conflictItems(run, assignments));
    setAt(0);
  };
  const go = (step: number) => setAt(Math.max(0, Math.min(items.length - 1, index + step)));
  const status = (
    <span className="muted small num" role="status" aria-label="Конфликты">
      {items.length ? `Конфликт ${index + 1} из ${items.length} · решено ${solved}` : ''}
    </span>
  );
  if (!items.length)
    return (
      <section className="surface" aria-label="Конфликты">
        <p>Конфликтов нет: ни один игрок не стоит в двух треках одновременно дольше {HANDOFF_S} с.</p>
        <button type="button" onClick={refresh}>
          Обновить список
        </button>
      </section>
    );
  return (
    <section className="conflicts-panel" aria-label="Конфликты">
      <div className="row wrap">
        <button type="button" onClick={refresh}>
          Обновить список
        </button>
      </div>
      {pair ? (
        <TrackPainter
          key={`${pair.keep},${pair.drop}`}
          run={run}
          panes={[
            { trackIds: [pair.keep], title: title(pair.keep), overlap: pair.span },
            { trackIds: [pair.drop], title: title(pair.drop), overlap: pair.span },
          ]}
          assignments={assignments}
          sideMap={sideMap}
          absent={absent}
          team={(byId.get(pair.keep)?.team as 'A' | 'B') ?? 'A'}
          disabled={disabled}
          busy={busy}
          excludeReason={DUPLICATE_REASON}
          heading={
            <>
              <b>
                {name(pair.playerId)} — в двух треках одновременно, {clock(pair.span[0])}–{clock(pair.span[1])}
              </b>
              <span className="muted small">
                Кадры закрашены текущими решениями, у кадров время видео, общий отрезок помечен уголком. Перекрасьте
                неверные кадры. Если на обоих один человек (два трека на одного), закрасьте более короткий трек «Не
                игрок или дубль».
              </span>
            </>
          }
          status={status}
          onDraft={onDraft}
          onCommand={onCommand}
          onDone={() => setAdvance(true)}
          onPrev={index > 0 ? () => go(-1) : undefined}
          onNext={index < items.length - 1 ? () => go(1) : undefined}
        />
      ) : (
        <section className="surface" aria-label="Конфликт решён">
          <div className="row wrap paint-head">
            <span>
              <b>{name(item.playerId)}</b> · {clock(item.span[0])}–{clock(item.span[1])} ·{' '}
              <span className="paint-ok">решён</span>
            </span>
            <span className="row">
              {status}
              <button type="button" aria-label="Предыдущий" disabled={index === 0} onClick={() => go(-1)}>
                ←
              </button>
              <button type="button" aria-label="Следующий" disabled={index >= items.length - 1} onClick={() => go(1)}>
                →
              </button>
            </span>
          </div>
        </section>
      )}
    </section>
  );
}
