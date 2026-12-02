import { useEffect, useMemo, useState } from 'react';
import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import { CandidateThumb } from './CandidateThumb';
import { baseGroups, type Candidate, candidatesOf, clock, decisionOf } from './candidates';
import type { PaintedTrack } from './paint';
import { queuePlayers } from './queue';
import { lookIndex } from './similar';
import { type Suspect, scoreFragments, suspectQueue, type Trainer } from './suspects';
import { TrackPainter } from './TrackPainter';
import { makeTrainer } from './useMatchModel';
import { prefetchPaintFrames } from './usePaintFrames';

const REFERENCES = 3;
const okKey = (actorId: string, runId: string) => `aifootball:suspects-ok:v1:${actorId}:${runId}`;
const mark = (s: Suspect) => `${s.key}:${s.playerId}`;
const share = (p: number) => p.toFixed(2).replace('.', ',');

function readOk(key: string): string[] {
  try {
    const value = JSON.parse(localStorage.getItem(key) ?? '[]');
    return Array.isArray(value) ? value.filter((x) => typeof x === 'string') : [];
  } catch {
    return [];
  }
}

// Вкладка «Подозрительные»: фрагменты, которые модель матча, не видев их при обучении, считает больше похожими на
// другого игрока своей команды, чем на подписанного. Список — снимок до «Пересчитать»; «Верно» — отметка в браузере.
export function SuspectsPanel({
  run,
  actorId,
  assignments,
  sideMap,
  absent,
  disabled,
  busy,
  train,
  onDraft,
  onCommand,
}: {
  run: AnalysisRun;
  actorId: string;
  assignments: AnalysisAssignment[];
  sideMap: AnalysisRun['side_map'];
  absent: string[];
  disabled: boolean;
  busy?: boolean;
  /** Обучение модели; по умолчанию — в фоновом потоке браузера. */
  train?: Trainer;
  onDraft: (next: AnalysisAssignment[]) => void;
  onCommand: (tracks: PaintedTrack[]) => Promise<unknown>;
}) {
  const index = useMemo(() => lookIndex(run), [run]);
  const candidates = useMemo(() => candidatesOf(run, baseGroups(run)), [run]);
  const [items, setItems] = useState<Suspect[] | null>(null);
  const [progress, setProgress] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [at, setAt] = useState(0);
  const storage = okKey(actorId, run.id);
  const [ok, setOk] = useState(() => readOk(storage));
  // Пересчёт только по «Пересчитать»: очередь не перестраивается после каждого решения.
  // biome-ignore lint/correctness/useExhaustiveDependencies: снимок по кнопке, а не по каждому изменению разметки
  useEffect(() => {
    let live = true;
    const trainer = train ? { train, stop: () => {} } : makeTrainer();
    const fit = trainer.train;
    (async () => {
      const found: Suspect[] = [];
      for (const team of ['A', 'B'] as const) {
        const players = queuePlayers(index, run.context.rosters, sideMap[team], absent, assignments).map((p) => p.id);
        const name = run.context.teams[sideMap[team]]?.name ?? team;
        setProgress(`${name}: обучение`);
        const scored = await scoreFragments(index, candidates, team, players, assignments, fit, (done) =>
          live ? setProgress(`${name}: часть ${done} из 5`) : undefined,
        );
        found.push(...suspectQueue(scored));
      }
      return found.sort((a, b) => b.margin - a.margin);
    })().then((found) => {
      if (!live) return;
      setItems(found);
      const marks = readOk(storage);
      setAt(
        Math.max(
          0,
          found.findIndex((s) => !marks.includes(mark(s))),
        ),
      );
    });
    return () => {
      live = false;
      trainer.stop();
    };
  }, [attempt]);
  const list = items ?? [];
  const i = Math.min(at, Math.max(0, list.length - 1));
  const item = list[i];
  const byKey = new Map(candidates.map((c) => [c.key, c]));
  const checked = list.filter((s) => ok.includes(mark(s))).length;
  useEffect(() => {
    const following = list[i + 1];
    if (following) prefetchPaintFrames(run, following.trackIds);
  });
  const name = (id: string) => {
    const p = run.context.rosters.find((x) => x.player_id === id);
    return p ? `${p.shirt_number ? `№${p.shirt_number} ` : ''}${p.display_name}` : 'Игрок';
  };
  // Образцы игрока: самые длинные его фрагменты, кроме проверяемого.
  const samples = (playerId: string, except: string) =>
    candidates
      .filter((c) => c.key !== except && decisionOf(assignments, c.trackIds).playerId === playerId)
      .slice(0, REFERENCES);
  function confirm() {
    if (!item) return;
    const next = ok.includes(mark(item)) ? ok : [...ok, mark(item)];
    setOk(next);
    try {
      localStorage.setItem(storage, JSON.stringify(next));
    } catch {}
    const order = [...list.keys()].map((k) => (i + 1 + k) % list.length);
    const following = order.find((k) => !next.includes(mark(list[k])));
    if (following !== undefined) setAt(following);
  }
  const go = (step: number) => setAt(Math.max(0, Math.min(list.length - 1, i + step)));
  const status = (
    <span className="muted small num" role="status" aria-label="Подозрительные">
      {list.length ? `Фрагмент ${i + 1} из ${list.length} · проверено ${checked}` : ''}
    </span>
  );
  const recount = (
    <button type="button" onClick={() => setAttempt((n) => n + 1)} disabled={items === null}>
      Пересчитать
    </button>
  );
  if (items === null)
    return (
      <section className="surface" aria-label="Подозрительные">
        <p role="status">Модель матча проверяет подписи · {progress}</p>
      </section>
    );
  if (!list.length)
    return (
      <section className="surface" aria-label="Подозрительные">
        <p>
          Подозрительных подписей нет. Модели нужны признаки SigLIP в пакете и хотя бы два размеченных игрока в команде.
        </p>
        {recount}
      </section>
    );
  const current: Candidate | undefined = byKey.get(item.key);
  const decision = current ? decisionOf(assignments, current.trackIds) : null;
  const ref = (playerId: string, tag: string) => (
    <div className="suspect-ref">
      <span className="small">
        <span className="suspect-tag">{tag}</span> {name(playerId)}
      </span>
      <div className="row">
        {samples(playerId, item.key).map((c) => (
          <CandidateThumb key={c.key} run={run} index={index} candidate={c} className="small" />
        ))}
      </div>
    </div>
  );
  return (
    <section className="suspects-panel" aria-label="Подозрительные">
      <div className="row wrap">
        {recount}
        <span className="muted small">
          Порядок — по тому, насколько другой игрок команды вероятнее подписанного. Отметки «Верно» — в этом браузере.
        </span>
      </div>
      {current ? (
        <TrackPainter
          key={item.key}
          run={run}
          panes={[{ trackIds: current.trackIds }]}
          assignments={assignments}
          sideMap={sideMap}
          absent={absent}
          team={item.team}
          disabled={disabled}
          busy={busy}
          heading={
            <>
              <b>
                Фрагмент {clock(current.span[0])}–{clock(current.span[1])} · {Math.round(current.seconds)} с ·{' '}
                {decision?.kind === 'player' && decision.playerId === item.playerId
                  ? `подписан ${name(item.playerId)}`
                  : 'подпись уже изменена'}
              </b>
              <span className="muted small">
                Модель: похож на {name(item.rivalId)} ({share(item.pRival)}), на подписанного — {share(item.pPlayer)}.
                Подпись верна — Enter; иначе перекрасьте кадры.
              </span>
            </>
          }
          status={status}
          saveLabel="Сохранить и дальше"
          unchangedLabel="Верно, дальше"
          onDraft={onDraft}
          onCommand={onCommand}
          onDone={confirm}
          onPrev={i > 0 ? () => go(-1) : undefined}
          onNext={i < list.length - 1 ? () => go(1) : undefined}
        >
          <div className="suspect-refs">
            {ref(item.playerId, 'подписан')}
            {ref(item.rivalId, 'похож на')}
          </div>
        </TrackPainter>
      ) : (
        <section className="surface" aria-label="Фрагмент разобран">
          <div className="row wrap paint-head">
            <span>Фрагмент уже разрезан или изменена склейка.</span>
            <span className="row">
              {status}
              <button type="button" onClick={confirm}>
                Дальше
              </button>
            </span>
          </div>
        </section>
      )}
    </section>
  );
}
