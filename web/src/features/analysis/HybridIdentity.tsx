import { useEffect, useMemo, useState } from 'react';
import { api } from '../../api/client';
import type { AnalysisRun } from '../../api/domain';
import { ErrorBox } from '../../components/ui';
import { clock } from './candidates';
import { TrackThumb } from './TrackThumb';
import './hybrid.css';

type Team = 'A' | 'B';
type Seeds = Record<string, number[]>;
const reasons = {
  mixed: 'Возможна смена игрока внутри трека. Проверьте границы.',
  overlap: 'Возможно, у игрока уже есть вторая рамка. Проверьте оба трека.',
  manual: 'Оставлен для ручной проверки',
  weak: 'Недостаточно сходства',
  close: 'Похож на двух игроков',
  time: 'В это время есть другой трек',
  missing: 'Нет признаков для этих границ',
  examples: 'Нужны примеры других игроков',
};
type Plan = {
  revision: number;
  team: Team;
  token: string;
  examples: Seeds;
  available: Seeds;
  recommended?: Seeds;
  accepted: { track_id: number; player_id: string; score: number; evidence?: number[] }[];
  review: { track_id: number; reason: keyof typeof reasons }[];
  automatic: number[];
  saved: Seeds;
  screened: boolean;
  blocked_examples: { track_id: number; player_id: string; reason: 'mixed' | 'profile' | 'sparse' }[];
};
type Props = {
  run: AnalysisRun;
  disabled: boolean;
  onApply: (v: Record<string, unknown>) => Promise<AnalysisRun>;
  onView: (id: number) => void;
  onManual: (id: number, pid: string) => void;
  onFrames: (id: number) => void;
};
type Person = AnalysisRun['context']['rosters'][number];
const label = (p: Person) => [p.shirt_number && '№' + p.shirt_number, p.display_name].filter(Boolean).join(' · ');
const sideName = (run: AnalysisRun, t: Team) => run.context.teams[run.side_map[t]].name;

export function HybridIdentity(props: Props) {
  const { run } = props;
  const [team, setTeam] = useState<Team>(run.side_map.A === 'home' ? 'A' : 'B');
  const [note, setNote] = useState('');
  return (
    <section className="hybrid" aria-label="Автораспределение треков">
      <div className="row wrap hybrid-heading">
        <h3>По три примера на игрока</h3>
        <div className="segmented" role="group" aria-label="Команда для распределения">
          {(['A', 'B'] as const).map((t) => (
            <button
              type="button"
              key={t}
              className={team === t ? 'active' : ''}
              aria-pressed={team === t}
              disabled={props.disabled}
              onClick={() => {
                setTeam(t);
                setNote('');
              }}
            >
              {sideName(run, t)}
            </button>
          ))}
        </div>
      </div>
      {note && (
        <div role="status" className="hybrid-note">
          {note}
        </div>
      )}
      <TeamPlan key={run.id + ':' + run.revision + ':' + team} {...props} team={team} onNote={setNote} />
    </section>
  );
}

function TeamPlan({
  run,
  disabled,
  team,
  onApply,
  onView,
  onFrames,
  onManual,
  onNote,
}: Props & { team: Team; onNote: (s: string) => void }) {
  const [plan, setPlan] = useState<Plan>();
  const [comparison, setComparison] = useState<string>();
  const [selection, setSelection] = useState<Seeds>();
  const [deferred, setDeferred] = useState<number[]>([]);
  const [error, setError] = useState<unknown>();
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [page, setPage] = useState(0);
  const [editing, setEditing] = useState<number>();
  const [retry, setRetry] = useState(0);
  const tracks = useMemo(() => new Map(run.tracks.map((t) => [t.track_id, t])), [run.tracks]);
  const players = run.context.rosters
    .filter((p) => p.side === run.side_map[team] && !run.absent_players?.includes(p.player_id))
    .sort((a, b) => label(a).localeCompare(label(b), 'ru', { numeric: true }));
  const byId = new Map(players.map((p) => [p.player_id, label(p)]));
  const url = `/matches/${run.match_id}/analysis/runs/${run.id}/hybrid-preview`;
  useEffect(() => {
    let active = true;
    const ctrl = new AbortController();
    setLoading(true);
    setError(undefined);
    api<Plan>(url, {
      method: 'POST',
      signal: ctrl.signal,
      body: JSON.stringify({ team, expected_revision: run.revision, examples: selection }),
    })
      .then((p) => {
        if (!active) return;
        setPlan(p);
        setDeferred(p.accepted.filter((a) => a.evidence?.length).map((a) => a.track_id));
        setPage(0);
      })
      .catch((e) => {
        if (active) setError(e);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
      ctrl.abort();
    };
  }, [url, team, run.revision, selection, retry]);
  const locked = disabled || loading || saving;
  const reset = () => {
    setSelection(undefined);
    setRetry((v) => v + 1);
  };
  if (!plan)
    return loading ? (
      <p role="status">Сравниваем треки команды…</p>
    ) : (
      <div>
        <ErrorBox error={error} />
        <button type="button" onClick={reset}>
          Повторить расчёт
        </button>
      </div>
    );
  const count = Object.keys(plan.examples).length;
  const pending = plan.accepted.length - deferred.length;
  const remaining = plan.review.length + deferred.length;
  const saved = Object.keys(plan.saved).length;
  const blocked = plan.blocked_examples ?? [];
  const disputed = blocked.filter((x) => x.reason !== 'sparse');
  const img = (id: number) => {
    const t = tracks.get(id);
    if (!t) return null;
    return (
      <button
        type="button"
        className="hybrid-frame"
        disabled={locked}
        onClick={() => onFrames(id)}
        aria-label={`Кадры трека ${id}`}
      >
        <TrackThumb run={run} track={t} />
        <span>{clock(t.intervals[0]?.[0] ?? 0)}</span>
      </button>
    );
  };
  async function commit(undo: boolean) {
    if (!plan || locked || error) return;
    setSaving(true);
    onNote('');
    try {
      await onApply({ team, token: plan.token, examples: plan.examples, defer: deferred, undo });
      onNote(
        undo
          ? 'Автоматические назначения этой команды сняты. Ручная разметка сохранена.'
          : `${sideName(run, team)} · Подтверждено примеров — ${count * 3}. Назначено треков — ${pending}. На проверке — ${remaining}.`,
      );
    } catch (e) {
      setError(e);
    } finally {
      setSaving(false);
    }
  }
  return (
    <>
      <p>
        Проверьте три отобранных трека каждого игрока. Кадры открываются по нажатию. Заменить пример можно другим
        проверенным треком из ручной разметки.
      </p>
      <div className="hybrid-stats">
        <span>
          <b>
            {count} из {players.length}
          </b>{' '}
          с примерами
        </span>
        <span>
          <b>{pending}</b> к распределению
        </span>
        <span>
          <b>{remaining}</b> на проверку
        </span>
        <span>
          <b>{plan.automatic.length}</b> назначено автоматически
        </span>
      </div>
      {disabled && !saving && (
        <p className="muted">Перед распределением сохраните текущие правки или закройте просмотр кадров.</p>
      )}
      {count < players.length && (
        <p className="warning">
          Без трёх примеров назначения не получат{' '}
          {players
            .filter((p) => !plan.examples[p.player_id])
            .map((p) => label(p) + ' (' + Math.min(3, plan.available[p.player_id]?.length ?? 0) + '/3)')
            .join(', ')}
          . Если игрок участвовал, назначьте ему три трека вручную в разделе «На проверку» или в сетке.
        </p>
      )}
      {loading && <p role="status">Обновляем предварительный расчёт…</p>}
      {error != null && (
        <div>
          <ErrorBox error={error} />
          <button type="button" onClick={reset}>
            Вернуть исходные примеры
          </button>
        </div>
      )}
      {plan.screened === false && (
        <p className="warning">
          Для этой записи ещё не рассчитана смена игрока внутри трека. Проверьте примеры по кадрам.
        </p>
      )}
      {blocked.length > 0 && (
        <details className="hybrid-note">
          <summary>Отбор примеров · исключено {blocked.length}</summary>
          <p>Ручные назначения сохранены. Для {blocked.length - disputed.length} треков не хватило разных кадров.</p>
          {disputed.map(({ track_id: id, player_id: pid, reason }) => (
            <div className="row wrap" key={id}>
              <button type="button" disabled={locked} onClick={() => onFrames(id)}>
                Трек {id}
              </button>
              <span>
                {byId.get(pid)} ·{' '}
                {reason === 'profile' ? 'Больше похож на примеры другого игрока' : 'Возможна смена игрока в рамке'}
              </span>
            </div>
          ))}
        </details>
      )}
      <div className="hybrid-players">
        {players.map((p) => {
          const pid = p.player_id,
            ids = plan.examples[pid],
            alternative = plan.recommended?.[pid],
            available = plan.available[pid] ?? [];
          if (!ids) return null;
          return (
            <article className="hybrid-player" key={pid}>
              <div className="hybrid-heading row wrap">
                <strong>{label(p)}</strong>
                <small>{plan.saved[pid]?.join() === ids.join() ? 'Подтверждены' : '3 примера'}</small>
              </div>
              {alternative && alternative.some((i) => !ids.includes(i)) && (
                <>
                  <button
                    type="button"
                    disabled={locked}
                    aria-expanded={comparison === pid}
                    onClick={() => setComparison(comparison === pid ? undefined : pid)}
                  >
                    {comparison === pid ? 'Скрыть сравнение' : 'Сравнить на трёх примерах из разных моментов'}
                  </button>
                  {comparison === pid && (
                    <>
                      <p className="small">
                        Дополнительные кадры для проверки. Чтобы заменить пример для расчёта, выберите трек в списке
                        ниже.
                      </p>
                      <div className="hybrid-examples">
                        {alternative.map((id) => (
                          <div key={id}>
                            {img(id)}
                            <small>Трек {id}</small>
                          </div>
                        ))}
                      </div>
                    </>
                  )}
                </>
              )}
              <div className="hybrid-examples">
                {ids.map((id, k) => (
                  <div key={id}>
                    {img(id)}
                    <select
                      value={id}
                      disabled={locked}
                      aria-label={`${label(p)}, пример ${k + 1}`}
                      onChange={(e) => {
                        const value = Number(e.target.value);
                        setSelection({
                          ...plan.examples,
                          [pid]: ids.map((v, j) => (j === k ? value : v)),
                        });
                        onNote('');
                      }}
                    >
                      {available
                        .filter((t) => t === id || !ids.includes(t))
                        .map((v) => (
                          <option key={v} value={v}>
                            Трек {v}
                          </option>
                        ))}
                    </select>
                  </div>
                ))}
              </div>
            </article>
          );
        })}
      </div>
      <h4>Новые назначения · {pending}</h4>
      {plan.accepted.some((a) => a.evidence?.length) && (
        <p className="hybrid-note">
          Подсказки по одновременным рамкам требуют отдельной отметки. После распределения неотмеченные треки останутся
          на ручной проверке.
        </p>
      )}
      {plan.accepted.length === 0 && <p className="muted">Среди свободных треков пока нет уверенных совпадений.</p>}
      {plan.accepted.length > 0 && (
        <div className="hybrid-list">
          {plan.accepted.map(({ track_id: id, player_id: pid, score, evidence }) => (
            <div key={id} className="hybrid-item">
              {img(id)}
              <div>
                <strong>{byId.get(pid)}</strong>
                <p className="small">
                  Трек {id} · Оценка {score.toFixed(2).replace('.', ',')}
                </p>
                {!!evidence?.length && (
                  <div className="small">
                    Другие кандидаты уже видны в отдельных рамках. Сравнить с ручными треками{' '}
                    {evidence.map((t) => (
                      <button type="button" key={t} disabled={locked} onClick={() => onFrames(t)}>
                        {t}
                      </button>
                    ))}
                  </div>
                )}
                <label>
                  <input
                    type="checkbox"
                    checked={!deferred.includes(id)}
                    disabled={locked}
                    onChange={(e) =>
                      setDeferred(e.target.checked ? deferred.filter((v) => v !== id) : [...deferred, id])
                    }
                  />{' '}
                  Назначить
                </label>
              </div>
            </div>
          ))}
        </div>
      )}
      <p className="muted small">
        Сравниваем трек с тремя примерами и учитываем сходство с другими треками команды. Для назначения нужны
        совпадения минимум с двумя примерами от 0,45 и общая оценка от 0,68. Если сходство с лучшим примером достигает
        0,85, нужен отрыв от второго игрока хотя бы на 0,18. В остальных случаях нужен отрыв от 0,50. Пересечения дольше
        0,3 с останутся на проверке. Все ручные назначения и исключения сохранятся.
      </p>
      <div className="row wrap">
        <button
          className="primary"
          type="button"
          disabled={
            locked ||
            !!error ||
            count < 2 ||
            (!pending && saved === count && JSON.stringify(plan.saved) === JSON.stringify(plan.examples))
          }
          onClick={() => void commit(false)}
        >
          {pending ? `Подтвердить примеры и распределить · ${pending}` : 'Подтвердить примеры'}
        </button>
        {plan.automatic.length > 0 && (
          <button
            type="button"
            disabled={locked || !!error}
            onClick={() => {
              if (
                window.confirm(
                  `Снять автоматические назначения команды «${sideName(run, team)}» (${plan.automatic.length})? Ручные решения останутся.`,
                )
              )
                void commit(true);
            }}
          >
            Отменить автораспределение команды
          </button>
        )}
      </div>
      <h4>На проверку · {remaining}</h4>
      <div className="hybrid-list">
        {[...deferred.map((track_id) => ({ track_id, reason: 'deferred' as const })), ...plan.review]
          .slice(page * 12, page * 12 + 12)
          .map(({ track_id: id, reason }) => (
            <div key={id} className="hybrid-item">
              {img(id)}
              <div>
                <strong>Трек {id}</strong>
                <p className="small">{reason === 'deferred' ? 'Оставлен вручную' : reasons[reason]}</p>
                <div className="row wrap">
                  <button type="button" disabled={locked} onClick={() => onView(id)}>
                    Разобрать
                  </button>
                  {editing === id ? (
                    <select
                      className="hybrid-assign"
                      aria-label={`Назначить игрока треку ${id}`}
                      disabled={locked}
                      value=""
                      onChange={(e) => {
                        if (e.target.value) {
                          onManual(id, e.target.value);
                          setEditing(undefined);
                          onNote('');
                        }
                      }}
                    >
                      <option value="">Выберите игрока</option>
                      {players.map((p) => (
                        <option key={p.player_id} value={p.player_id}>
                          {label(p)}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <button type="button" disabled={locked} onClick={() => setEditing(id)}>
                      Назначить вручную
                    </button>
                  )}
                </div>
              </div>
            </div>
          ))}
      </div>
      {remaining > 12 && (
        <div className="row wrap">
          <button type="button" disabled={!page} onClick={() => setPage(page - 1)}>
            Назад
          </button>
          <span>
            {page + 1} из {Math.ceil(remaining / 12)}
          </span>
          <button type="button" disabled={(page + 1) * 12 >= remaining} onClick={() => setPage(page + 1)}>
            Дальше
          </button>
        </div>
      )}
    </>
  );
}
