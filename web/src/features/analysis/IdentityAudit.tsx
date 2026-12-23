import { useEffect, useState } from 'react';
import { api } from '../../api/client';
import type { AnalysisRun } from '../../api/domain';
import type { components } from '../../api/types';
import { ErrorBox } from '../../components/ui';
import { cutTime } from './TrackFramePicker';
import './identity-audit.css';

type Report = components['schemas']['IdentityAuditView'];
type Issue = components['schemas']['IdentityIssue'];
type Frame = components['schemas']['ReviewFrame'];
type Team = Issue['team'];
type Filter = Issue['kind'] | 'all';
type Overlap = components['schemas']['OverlappingBoxes'];
type Profile = components['schemas']['SimilarProfiles'];
type Suggestion = components['schemas']['GeometrySuggestion'];
type EvidenceTarget =
  | Issue
  | (Suggestion & { kind: 'suggestion'; track_ids: number[] })
  | (Overlap & { kind: 'overlap' })
  | (Profile & { kind: 'similar'; track_ids: number[] });
const reasons = {
  all: 'Все',
  pair: 'Две рамки одновременно',
  mixed: 'Смена игрока',
  profile: 'Расхождение с примерами',
};
const hints = {
  pair: 'На общих кадрах разметка относит две раздельные рамки к одному игроку. Сравните оба трека.',
  mixed: 'Внешний вид резко меняется. Проверьте, осталась ли рамка на том же игроке.',
  profile: 'Трек похож на примеры другого игрока. Проверьте и назначение, и сами примеры.',
};
function base(run: AnalysisRun) {
  return `/matches/${run.match_id}/analysis/runs/${run.id}`;
}
function label(run: AnalysisRun, id: string) {
  const p = run.context.rosters.find((p) => p.player_id === id);
  return p ? [p.shirt_number && `№${p.shirt_number}`, p.display_name].filter(Boolean).join(' · ') : 'Игрок вне списка';
}

export function IdentityAudit({
  run,
  initialOpen = false,
  dirty = false,
}: {
  run: AnalysisRun;
  initialOpen?: boolean;
  dirty?: boolean;
}) {
  const [report, setReport] = useState<Report>();
  const [error, setError] = useState<unknown>();
  const [retry, setRetry] = useState(0);
  const [open, setOpen] = useState(initialOpen);
  const [team, setTeam] = useState<Team>(run.side_map.A === 'home' ? 'A' : 'B');
  const url = `${base(run)}/identity-audit?revision=${run.revision}`;
  const revision = run.revision;
  useEffect(() => {
    const controller = new AbortController();
    setError(undefined);
    setReport(undefined);
    // Coalesce rapid saves. Do not fetch any video while the panel is closed.
    const timer = setTimeout(
      () => {
        api<Report>(url, { signal: controller.signal }).then(
          (result) => {
            if (controller.signal.aborted) return;
            if (result?.revision === revision) setReport(result);
            else setError(new Error('Версия разметки изменилась. Обновите страницу.'));
          },
          (e) => {
            if (!controller.signal.aborted) setError(e);
          },
        );
      },
      retry ? 0 : 350,
    );
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [url, retry, revision]);
  const current = report?.revision === revision ? report : undefined;
  return (
    <section className="surface identity-audit" aria-label="Проверка разметки">
      <button type="button" className="audit-heading" aria-expanded={open} onClick={() => setOpen(!open)}>
        <strong>Проверка разметки</strong>
        <span>
          {error
            ? 'Не удалось проверить'
            : current
              ? `На проверку · ${current.issues.length} · Дополнительно ${(current.profiles?.length ?? 0) + (current.overlaps?.length ?? 0) + (current.suggestions?.length ?? 0)}`
              : 'Проверяем…'}{' '}
          {open ? '▴' : '▾'}
        </span>
      </button>
      {open && (
        <div className="audit-body">
          <small>Проверка сохранённых назначений · Версия {revision}. Исправления вносятся вручную.</small>
          {dirty && <p role="status">Изменения в редакторе появятся здесь после сохранения.</p>}
          {!!error && (
            <>
              <ErrorBox error={error} />
              <button type="button" onClick={() => setRetry(retry + 1)}>
                Повторить проверку
              </button>
            </>
          )}
          {current && (
            <>
              <fieldset className="segmented" aria-label="Команда для проверки">
                {(['A', 'B'] as const).map((t) => (
                  <button
                    type="button"
                    key={t}
                    className={team === t ? 'active' : ''}
                    aria-pressed={team === t}
                    onClick={() => setTeam(t)}
                  >
                    {run.context.teams[run.side_map[t]].name} ·{' '}
                    {
                      [
                        ...current.issues,
                        ...(current.profiles ?? []),
                        ...(current.overlaps ?? []),
                        ...(current.suggestions ?? []),
                      ].filter((a) => a.team === t).length
                    }
                  </button>
                ))}
              </fieldset>
              <TeamIssues key={team + revision} team={team} report={current} run={run} />
            </>
          )}
        </div>
      )}
    </section>
  );
}

function TeamIssues({ team, report, run }: { team: Team; report: Report; run: AnalysisRun }) {
  const { assigned, comparable, references } = report.teams[team];
  const players = Object.keys(references).length;
  const issues = report.issues.filter((a) => a.team === team);
  const [kind, setKind] = useState<Filter>('all');
  const [index, setIndex] = useState(0);
  const filtered = issues.filter((a) => kind === 'all' || a.kind === kind);
  const item = filtered[index];
  const profiles = report.profiles?.filter((a) => a.team === team) ?? [];
  const suggestions = report.suggestions?.filter((a) => a.team === team) ?? [];
  const boxes = report.overlaps?.filter((a) => a.team === team) ?? [];
  if (!assigned && !boxes.length) return <p>Нет назначенных треков. Проверять пока нечего.</p>;
  return (
    <>
      <p>
        Назначено треков · {assigned}. С признаками внешности · {comparable}. Игроков с тремя примерами · {players}.
      </p>
      {profiles.map((p) => (
        <Comparison
          key={p.player_id + p.candidate_id}
          run={run}
          item={{ ...p, kind: 'similar', track_ids: [...references[p.player_id], ...references[p.candidate_id]] }}
          references={references}
        />
      ))}
      {!!boxes.length && (
        <details>
          <summary>Возможные двойные рамки · {boxes.length}</summary>
          <p>
            Проверьте, относятся ли две рамки к одному человеку. При плотной борьбе в кадре могут быть разные игроки.
            Треки не объединяются.
          </p>
          {boxes.map((b) => (
            <Comparison
              key={b.track_ids.join('-')}
              item={{ ...b, kind: 'overlap' }}
              run={run}
              references={references}
            />
          ))}
        </details>
      )}
      {!!suggestions.length && (
        <details className="geometry-suggestions">
          <summary>Подсказки по свободным трекам · {suggestions.length}</summary>
          <p>
            Другие кандидаты уже видны в отдельных рамках в тот же момент. Сравните с примерами и проверьте весь трек.
            Эта проверка ничего не назначает.
          </p>
          {suggestions.map((a) => (
            <Comparison
              key={a.track_id}
              item={{ ...a, kind: 'suggestion', track_ids: [a.track_id, ...references[a.player_id], ...a.evidence] }}
              run={run}
              references={references}
            />
          ))}
        </details>
      )}
      {!report.coordinates && <small>Нет координат для проверки одновременных рамок.</small>}
      {!report.similarity ? (
        <small>Сходство треков для этой версии не рассчитано.</small>
      ) : (
        <>
          {!report.screening && <small>Проверка смены игрока для этой версии недоступна.</small>}
          {players < 2 && (
            <small>Для сравнения игроков нужны три подходящих примера у каждого хотя бы из двух игроков.</small>
          )}
        </>
      )}
      {assigned < 2 && <small>Одного назначения недостаточно для проверки пересечений.</small>}
      {!issues.length ? (
        profiles.length || boxes.length ? (
          <p>Других предупреждений по назначениям нет.</p>
        ) : (
          <p>По доступным проверкам предупреждений нет.</p>
        )
      ) : (
        <>
          <div className="row wrap">
            <select
              aria-label="Вид противоречия"
              value={kind}
              onChange={(e) => {
                setKind(e.target.value as Filter);
                setIndex(0);
              }}
            >
              {(Object.keys(reasons) as Filter[]).map((k) => {
                const count = issues.filter((a) => k === 'all' || a.kind === k).length;
                return (
                  <option key={k} value={k} disabled={!count}>
                    {reasons[k]} · {count}
                  </option>
                );
              })}
            </select>
            <button type="button" onClick={() => setIndex(index - 1)} disabled={index === 0}>
              Назад
            </button>
            <span aria-live="polite">
              {index + 1} из {filtered.length}
            </span>
            <button type="button" onClick={() => setIndex(index + 1)} disabled={index + 1 >= filtered.length}>
              Далее
            </button>
          </div>
          {item && <Evidence key={kind + index} run={run} item={item} references={references} />}
        </>
      )}
    </>
  );
}

function Evidence({ run, item, references }: { run: AnalysisRun; item: Issue; references: Record<string, number[]> }) {
  const [show, setShow] = useState(false);
  const { kind, start, end, track_ids, player_id, candidate_id } = item;
  return (
    <div className="audit-item">
      <strong>
        {reasons[kind]} · {label(run, player_id)}
      </strong>
      <div>
        {track_ids.length === 1 ? 'Трек' : 'Треки'} {track_ids.join(' и ')} · {cutTime(start)}–{cutTime(end)}{' '}
        {item.frames ? `· Общих кадров ${item.frames}` : ''}
      </div>
      <p>{hints[kind]}</p>
      {candidate_id && <p>Для сравнения · {label(run, candidate_id)}</p>}
      <button type="button" aria-expanded={show} onClick={() => setShow(!show)}>
        {show ? 'Скрыть кадры' : 'Показать кадры'}
      </button>
      {show && <Frames run={run} item={item} references={references} />}
    </div>
  );
}

function Comparison({
  run,
  item,
  references,
}: {
  run: AnalysisRun;
  item: Exclude<EvidenceTarget, Issue>;
  references: Record<string, number[]>;
}) {
  const [show, setShow] = useState(false);
  return (
    <div className="audit-comparison">
      {item.kind === 'similar' ? (
        <>
          <strong>Возможно, один игрок в двух профилях</strong>
          <p>
            {label(run, item.player_id)} и {label(run, item.candidate_id)} · Сходство примеров{' '}
            {Math.round(item.similarity * 100)} из 100
          </p>
          <p>
            Не нашли устойчивых раздельных рамок в одно время. Сравните по три примера и проверьте остальные треки обоих
            профилей перед исправлением.
          </p>
        </>
      ) : item.kind === 'suggestion' ? (
        <>
          <strong>
            Трек {item.track_id} · {label(run, item.player_id)}
          </strong>
          <p>Для сравнения взяты ручные треки {item.evidence.join(', ')}.</p>
        </>
      ) : (
        <>
          <strong>Треки {item.track_ids.join(' и ')}</strong>
          <p>
            {cutTime(item.start)}–{cutTime(item.end)} · Общих кадров {item.frames} · Перекрытие{' '}
            {Math.round(item.iou * 100)}%
          </p>
        </>
      )}
      <button type="button" aria-expanded={show} onClick={() => setShow(!show)}>
        {show ? 'Закрыть сравнение' : 'Сравнить кадры'}
      </button>
      {show && <Frames run={run} item={item} references={references} />}
    </div>
  );
}

function Frames({
  run,
  item,
  references,
}: {
  run: AnalysisRun;
  item: EvidenceTarget;
  references: Record<string, number[]>;
}) {
  const [rows, setRows] = useState<{ title: string; frames: Frame[] }[]>();
  const prefix = base(run);
  useEffect(() => {
    const controller = new AbortController();
    const { track_ids, kind } = item;
    const start = 'start' in item ? item.start : 0,
      end = 'end' in item ? item.end : 0;
    const targets = track_ids.map((id, index) => ({
      title:
        kind === 'similar'
          ? `${label(run, index < 3 ? item.player_id : item.candidate_id)} · Пример ${id}`
          : kind === 'suggestion'
            ? `${index === 0 ? 'Свободный трек' : index < 4 ? 'Пример' : 'Другой игрок'} ${id}`
            : `Трек ${id}`,
      path:
        kind === 'pair' || kind === 'overlap'
          ? `track-frames/${id}?dense=true&near_s=${start}`
          : kind === 'mixed'
            ? `track-paint-frames/${id}?limit=24`
            : `track-glimpse/${id}`,
    }));
    if (kind === 'profile')
      for (const pid of [item.player_id, item.candidate_id]) {
        const id = pid && references[pid]?.[0];
        if (pid && id != null)
          targets.push({ title: `${label(run, pid)} · Пример ${id}`, path: `track-glimpse/${id}` });
      }
    void Promise.all(
      targets.map(async ({ title, path }) => {
        const data = await api<{ frames: Frame[] } | null>(`${prefix}/${path}`, { signal: controller.signal }).catch(
          () => null,
        );
        return { title, frames: data?.frames ?? [] };
      }),
    ).then((result) => {
      if (controller.signal.aborted) return;
      if (kind === 'pair' || kind === 'overlap') {
        const shared = result[0].frames.filter(
          (f) => f.at_s >= start && f.at_s <= end && result[1].frames.some((g) => g.at_s === f.at_s),
        );
        const keep = new Set([shared[0], shared[Math.floor(shared.length / 2)], shared.at(-1)].map((f) => f?.at_s));
        for (const row of result) row.frames = row.frames.filter((f) => keep.has(f.at_s));
      }
      setRows(result);
    });
    return () => controller.abort();
  }, [prefix, item, references, run]);
  if (!rows) return <p role="status">Загружаем кадры…</p>;
  return (
    <div className="audit-frames">
      {rows.map((row) => (
        <div key={row.title}>
          <small>{row.title}</small>
          <div className="audit-strip">
            {!row.frames.length
              ? 'Кадры недоступны'
              : row.frames.map((f) => (
                  <figure key={f.at_s}>
                    <img src={f.image} alt={`${row.title} · ${cutTime(f.at_s)}`} />
                    <figcaption>{cutTime(f.at_s)}</figcaption>
                  </figure>
                ))}
          </div>
        </div>
      ))}
    </div>
  );
}
