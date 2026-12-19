import { useState } from 'react';
import { api } from '../../api/client';
import { Loading, useLoad } from '../../components/ui';
import { RoleRadar } from '../match-report/PlayerVisuals';
import { type Fact, metrics, num, pct, type RatingMatch, reason, roles } from './types';

type Moment = {
  canonical_action_id: string;
  text: string;
  start_ms?: number | null;
  clock_basis?: string;
  evidence?: { run_id: string; evidence_id: string }[];
};
type Explanation = {
  text?: string;
  source_note?: string | null;
  positive?: Moment[];
  errors?: Moment[];
  selection_note?: string;
};
export function MatchRating({
  value,
  publicView = false,
}: {
  value: Partial<RatingMatch> & {
    score: number | null;
    display_rating: number | null;
    components: Record<string, number | null>;
    reasons: string[];
  };
  publicView?: boolean;
}) {
  const [evidence, setEvidence] = useState<string | null>(null);
  const explain = value.explanation as Explanation | undefined;
  return (
    <article className="rating-card">
      <div className="panel-head">
        <div>
          <h3>{value.display_name ?? 'Оценка игрока'}</h3>
          <p className="muted">
            {value.role === 'overall'
              ? 'Итог за матч'
              : (roles[value.role as keyof typeof roles] ?? 'Роль не установлена')}{' '}
            · {num(value.eligible_play_minutes)} мин · покрытие {pct(value.coverage)}
          </p>
        </div>
        <strong className="rating-number">
          {value.display_rating == null ? 'Нет оценки' : value.display_rating.toFixed(1)}
        </strong>
      </div>
      <p className="muted">Пилотная методика · {value.model_version ?? 'role-profile-v1'}</p>
      {value.reasons.map((r, i) => (
        <p className="warning" key={i}>
          {reason(r)}
        </p>
      ))}
      {explain?.text && <p>{explain.text}</p>}
      {explain?.source_note && <p className="auto-note">{explain.source_note}</p>}
      {publicView && value.components && <RoleRadar values={value.components} />}
      <details>
        <summary>Компоненты и исходные показатели</summary>
        <div className="rating-components">
          {Object.entries(value.components).map(([key, n]) => (
            <div key={key}>
              <span>{key}</span>
              <b>{num(n)} / 100</b>
              {n != null && <meter min={0} max={100} value={n} />}
              <small>Вклад в итог: {num(value.contributions?.[key])}</small>
            </div>
          ))}
        </div>
        <MetricTable facts={value.facts ?? {}} />
      </details>
      {explain && (
        <div className="form-grid">
          {(['positive', 'errors'] as const).map((group) => (
            <div key={group}>
              <h4>{group === 'positive' ? 'Полезные действия' : 'Ошибки и нарушения'}</h4>
              {explain[group]?.length ? (
                explain[group]!.map((m) => (
                  <div className="rating-moment" key={m.canonical_action_id}>
                    <a href={`#rating-action-${m.canonical_action_id}`}>
                      {m.text}
                      {m.start_ms != null
                        ? ` · ${(m.start_ms / 1000).toFixed(1)} с (${m.clock_basis === 'video' ? 'запись' : 'игровая шкала'})`
                        : ' · ручной журнал'}
                    </a>
                    {!publicView &&
                      value.match_id &&
                      m.evidence?.map((e) => (
                        <button
                          key={e.evidence_id}
                          onClick={() =>
                            setEvidence(
                              `/api/v1/matches/${value.match_id}/analysis/runs/${encodeURIComponent(e.run_id)}/understanding/evidence/${encodeURIComponent(e.evidence_id)}`,
                            )
                          }
                        >
                          Проверенный кадр
                        </button>
                      ))}
                  </div>
                ))
              ) : (
                <p className="muted">Примеры не выбраны.</p>
              )}
            </div>
          ))}
        </div>
      )}
      {explain && <p className="muted">{explain.selection_note ?? 'Пустая выборка не означает отсутствия ошибок.'}</p>}
      {evidence && !publicView && (
        <figure>
          <img className="rating-evidence" src={evidence} alt="Проверенный кадр действия" />
          <figcaption>Кадр из закрытого отчёта. Оригинальный видеоплеер не подключён.</figcaption>
        </figure>
      )}
      {value.moments && value.moments.length > 0 && (
        <details>
          <summary>Подтверждённый журнал игрока</summary>
          {value.moments.map((m) => (
            <p id={`rating-action-${String(m.id)}`} key={String(m.id)}>
              {String(m.kind)} · {m.start_ms == null ? 'время неизвестно' : `${Number(m.start_ms) / 1000} с`} ·{' '}
              {String(m.clock_basis === 'video' ? 'запись' : 'игровая шкала')}
            </p>
          ))}
        </details>
      )}
      {value.physical && Object.keys(value.physical).length > 0 && (
        <details>
          <summary>Физическая работа · вес в оценке 0</summary>
          <p className="muted">Наблюдаемый фрагмент матча; показатели не распределяются по ролям.</p>
          {Object.entries(value.physical)
            .filter(([, v]) => typeof v === 'number')
            .map(([k, v]) => (
              <p key={k}>
                {k}: {num(v as number)}
              </p>
            ))}
        </details>
      )}
    </article>
  );
}
export function MetricTable({ facts }: { facts: Record<string, Fact> }) {
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Показатель</th>
            <th>Значение</th>
            <th>Полнота / возможности</th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(facts)
            .filter(([k]) => metrics[k] || k.endsWith('_known_count') || k.endsWith('_unresolved_count'))
            .map(([key, f]) => (
              <tr key={key}>
                <td>
                  {metrics[key] ??
                    (key.endsWith('_unresolved_count')
                      ? `Неопределённые исходы: ${metrics[key.replace('_unresolved_count', '_pct')] ?? (key.startsWith('save') ? 'Отражение ударов' : key)}`
                      : key)}
                </td>
                <td>{num(f.value)}</td>
                <td>{f.reason ? reason(f.reason) : `${num(f.numerator)} / ${num(f.denominator)} · ${f.unit}`}</td>
              </tr>
            ))}
        </tbody>
      </table>
    </div>
  );
}
export function MatchRatings({
  matchId,
  publicView = false,
  refresh = 0,
}: {
  matchId: string;
  publicView?: boolean;
  refresh?: number;
}) {
  const state = useLoad(
    () =>
      api<{ snapshot_id: string | null; items: RatingMatch[]; overall?: RatingMatch[] }>(
        `${publicView ? '/public' : ''}/matches/${matchId}/ratings`,
      ),
    `${matchId}:${publicView}:${refresh}`,
  );
  if (!state.data) return <Loading error={state.error} retry={state.reload} />;
  return (
    <section className="surface">
      <h2>Оценки за матч</h2>
      {state.data.snapshot_id ? (
        <>
          <div className="rating-cards">
            {(state.data.overall ?? state.data.items).map((r) => (
              <MatchRating key={`${r.player_id}:${r.role}`} value={r} publicView={publicView} />
            ))}
          </div>
          <details>
            <summary>Оценки по ролям и подтверждённые действия</summary>
            <div className="rating-cards">
              {state.data.items.map((r) => (
                <MatchRating key={`${r.player_id}:${r.role}`} value={r} publicView={publicView} />
              ))}
            </div>
          </details>
        </>
      ) : (
        <p className="muted">
          {publicView
            ? 'Рейтинги ещё не опубликованы.'
            : 'Рассчитайте срез на странице турнира после проверки участия и действий.'}
        </p>
      )}
    </section>
  );
}
