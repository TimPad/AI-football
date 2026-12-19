import { useRef, useState } from 'react';
import { Link, useParams, useSearchParams } from 'react-router-dom';
import { api } from '../../api/client';
import type { components } from '../../api/types';
import { downloadJson, Empty, ErrorBox, Field, Loading, useLoad } from '../../components/ui';
import { useDocumentTitle } from '../../components/useDocumentTitle';
import { teamTaskStatuses } from '../analysis/TeamReviewPanel';
import { useDraft } from '../protocol/drafts';
import { CommandStatus, useRatingCommand } from '../ratings/commands';
import { useCaptainAuth } from './CaptainAuth';

type Task = components['schemas']['TeamTaskView'];
type Decision = components['schemas']['TeamDecision'];
const stamp = (v: number) => `${Math.floor(v / 60)}:${String(Math.floor(v % 60)).padStart(2, '0')}`;

export function CaptainIdentityTasks() {
  useDocumentTitle('Проверка игроков');
  const [offset, setOffset] = useState(0);
  const state = useLoad(
    () => api<components['schemas']['TeamTaskList']>(`/captain/identity-tasks?offset=${offset}&limit=20`),
    String(offset),
  );
  return (
    <>
      <h1>Проверка игроков</h1>
      <p className="muted">Укажите игроков своей команды. Организатор проверит и опубликует аналитику отдельно.</p>
      {!state.data ? (
        <Loading error={state.error} retry={state.reload} />
      ) : (
        <>
          {!state.data.items.length ? (
            <section className="surface">
              <Empty>Заданий пока нет. Они появятся после обработки матча и проверки команд на видео.</Empty>
            </section>
          ) : (
            <div className="captain-team-cards">
              {state.data.items.map((t) => (
                <Link className="surface" key={t.id} to={`/captain/identity-tasks/${t.id}`}>
                  <span className="chip">{teamTaskStatuses[t.status]}</span>
                  <h2>
                    {t.team_name} — {t.opponent_name}
                  </h2>
                  <p>{new Date(t.scheduled_at).toLocaleString('ru-RU')}</p>
                  <b>Открыть проверку →</b>
                </Link>
              ))}
            </div>
          )}
          {(state.data.total > 20 || offset > 0) && (
            <div className="pager">
              <button type="button" disabled={!offset} onClick={() => setOffset((v) => Math.max(0, v - 20))}>
                Предыдущие задания
              </button>
              <span>{state.data.total} заданий</span>
              <button type="button" disabled={offset + 20 >= state.data.total} onClick={() => setOffset((v) => v + 20)}>
                Следующие задания
              </button>
            </div>
          )}
        </>
      )}
    </>
  );
}

export function CaptainIdentityReview() {
  const { taskId = '' } = useParams();
  const state = useLoad(() => api<Task>(`/captain/identity-tasks/${taskId}`), taskId);
  useDocumentTitle(
    state.data ? `Проверка · ${state.data.team_name} — ${state.data.opponent_name}` : 'Проверка игроков',
  );
  return state.data ? (
    <IdentityEditor
      key={`${taskId}:${state.data.revision}`}
      task={state.data}
      onSaved={state.setData}
      onRefresh={state.reload}
    />
  ) : (
    <Loading error={state.error} retry={state.reload} />
  );
}
function valid(value: unknown): value is Decision[] {
  return (
    Array.isArray(value) &&
    value.every(
      (v) =>
        !!v &&
        typeof v.group_id === 'string' &&
        ['player', 'unknown', 'material_issue'].includes(v.kind) &&
        (v.player_id == null || typeof v.player_id === 'string') &&
        typeof v.reason === 'string',
    )
  );
}
function IdentityEditor({
  task: t,
  onSaved,
  onRefresh,
}: {
  task: Task;
  onSaved: (t: Task) => void;
  onRefresh: () => void;
}) {
  const { session } = useCaptainAuth();
  const [params, setParams] = useSearchParams();
  const initial = t.draft ?? [];
  const draft = useDraft<Decision[]>(`aifootball:captain-identity:${session!.id}:${t.id}`, initial, valid);
  const dirty = JSON.stringify(draft.value) !== JSON.stringify(initial);
  const command = useRatingCommand<Task>(`aifootball:captain-identity-command:${session!.id}:${t.id}`, (value) => {
    draft.clear();
    onSaved(value);
  });
  const editable = ['open', 'needs_material_fix'].includes(t.status);
  const locked = command.locked || draft.corrupt || !editable;
  const decisions = new Map(draft.value.map((d) => [d.group_id, d]));
  const players = new Map(t.players.map((p) => [p.player_id, p.display_name]));
  const known = t.groups.filter((g) => decisions.get(g.id)?.kind === 'player').length;
  const unknown = t.groups.filter((g) => decisions.get(g.id)?.kind === 'unknown').length;
  const issues = t.groups.filter((g) => decisions.get(g.id)?.kind === 'material_issue').length;
  const missingReason = draft.value.some((d) => d.kind !== 'player' && !d.reason?.trim());
  const pending = new Set(
    t.groups
      .filter((g) => {
        const d = decisions.get(g.id);
        return d?.kind === 'player' ? !d.player_id || !players.has(d.player_id) : !d?.reason?.trim();
      })
      .map((g) => g.id),
  );
  const ready = t.groups.length > 0 && !pending.size && !issues;
  // Пояснение вводят после выбора. Группа не должна исчезнуть из фильтра при первом символе.
  const [editingReason, setEditingReason] = useState<string>();
  const groupTitle = useRef<HTMLHeadingElement>(null);
  const numbers = new Map(t.groups.map((g, index) => [g.id, index + 1]));
  const filtered = t.groups.filter((g) =>
    params.get('filter') === 'unresolved'
      ? pending.has(g.id) || editingReason === g.id
      : params.get('filter') === 'issues'
        ? decisions.get(g.id)?.kind === 'material_issue' || editingReason === g.id
        : true,
  );
  const group = filtered.find((g) => g.id === params.get('candidate')) ?? filtered[0];
  const selected = group ? decisions.get(group.id) : undefined;
  const index = filtered.indexOf(group);
  const next =
    filtered.find((g, i) => pending.has(g.id) && i > index) ?? filtered.find((g) => pending.has(g.id) && g !== group);
  function openGroup(id: string) {
    if (group?.id === id) return;
    setEditingReason(undefined);
    const p = new URLSearchParams(params);
    p.set('candidate', id);
    setParams(p);
  }
  function change(d: Decision) {
    draft.change(
      [...draft.value.filter((v) => v.group_id !== d.group_id), d].sort((a, b) => a.group_id.localeCompare(b.group_id)),
    );
  }
  function choose(value: string) {
    if (!group) return;
    setEditingReason(value === 'unknown' || value === 'material_issue' ? group.id : undefined);
    if (!value) {
      draft.change(draft.value.filter((d) => d.group_id !== group.id));
      return;
    }
    change({
      group_id: group.id,
      kind: value === 'unknown' ? 'unknown' : value === 'material_issue' ? 'material_issue' : 'player',
      player_id: ['unknown', 'material_issue'].includes(value) ? null : value,
      reason: '',
    });
  }
  const base = `/captain/identity-tasks/${t.id}`;
  return (
    <>
      <div className="page-head">
        <div>
          <h1>
            {t.team_name} — {t.opponent_name}
          </h1>
          <p className="muted">
            Ваша команда: {t.team_name} · {new Date(t.scheduled_at).toLocaleString('ru-RU')}
          </p>
        </div>
        <span className="chip">{teamTaskStatuses[t.status]}</span>
      </div>
      {t.status === 'team_confirmed' && (
        <section className="surface">
          <h2>Команда подтверждена самостоятельно</h2>
          <p>
            Версия №{t.confirmation_version ?? 1} сохранена. Админ+ выполнит техническую проверку и отдельно опубликует
            аналитику.
          </p>
          <button
            disabled={command.locked || !t.can_correct}
            onClick={() => void command.execute(`${base}/corrections`, { expected_revision: t.revision })}
          >
            Открыть исправление игроков
          </button>
          {!t.can_correct && (
            <p className="muted">Для дальнейших исправлений организатор должен выдать новую проверку.</p>
          )}
        </section>
      )}
      {['obsolete', 'revoked'].includes(t.status) && (
        <p className="warning">
          {t.status === 'obsolete'
            ? 'Материал или назначения изменились. Организатор должен выдать новое задание.'
            : 'Организатор отозвал задание.'}{' '}
          Сохранённые решения остаются в истории.
        </p>
      )}
      {t.reason && <p className="warning">{t.reason}</p>}
      <section className="surface captain-identity-progress">
        <b>
          Определено {known} из {t.groups.length}
        </b>
        <span>Фрагментов: {t.groups.reduce((n, g) => n + g.tracks.length, 0)}</span>
        {!!unknown && <span>Не определено явно: {unknown}</span>}
        {!!issues && <span className="chip warn">Ошибки материала: {issues}</span>}
        <span>Без решения: {pending.size}</span>
        <progress aria-label="Проверено групп" value={t.groups.length - pending.size} max={t.groups.length || 1} />
      </section>
      <div className="captain-identity-layout">
        <nav className="surface" aria-label="Группы игроков">
          <Field label="Показать группы">
            <select
              value={params.get('filter') ?? 'all'}
              onChange={(e) => {
                setEditingReason(undefined);
                const p = new URLSearchParams(params);
                p.set('filter', e.target.value);
                p.delete('candidate');
                setParams(p);
              }}
            >
              <option value="all">Все группы</option>
              <option value="unresolved">Без решения</option>
              <option value="issues">Ошибки материала</option>
            </select>
          </Field>
          <div className="captain-candidates">
            {filtered.map((g) => (
              <button
                className="captain-candidate"
                aria-current={group?.id === g.id ? 'true' : undefined}
                key={g.id}
                type="button"
                onClick={() => openGroup(g.id)}
              >
                <b>Группа {numbers.get(g.id)}</b>
                <span>
                  {decisions.get(g.id)?.kind === 'player'
                    ? (players.get(decisions.get(g.id)?.player_id ?? '') ?? 'Выберите игрока')
                    : decisions.get(g.id)?.kind === 'unknown'
                      ? 'Не определён'
                      : decisions.get(g.id)?.kind === 'material_issue'
                        ? 'Нужны исправления'
                        : 'Без решения'}
                </span>
              </button>
            ))}
          </div>
        </nav>
        <section className="surface captain-identity-material">
          {group ? (
            <>
              <h2 tabIndex={-1} ref={groupTitle}>
                Группа {numbers.get(group.id)}
              </h2>
              {group.tracks.length > 1 && (
                <p className="muted">
                  Решение относится ко всем фрагментам. Если на них разные игроки, выберите «Ошибка материала».
                </p>
              )}
              <div className="captain-thumbnails">
                {group.tracks.map((track) => (
                  <figure key={track.track_id}>
                    {track.has_thumbnail && !['obsolete', 'revoked'].includes(t.status) ? (
                      <img
                        loading="lazy"
                        src={`/api/v1${base}/tracks/${track.track_id}/thumbnail`}
                        alt={`Кадр фрагмента ${track.track_id}`}
                      />
                    ) : (
                      <div className="thumb-missing">Кадр отсутствует</div>
                    )}
                    <figcaption>
                      Фрагмент {track.track_id} ·{' '}
                      {track.intervals.map(([a, b]) => `${stamp(a)}–${stamp(b)}`).join(', ')} исходника
                    </figcaption>
                  </figure>
                ))}
              </div>
              <label className="field" htmlFor="group-player">
                <span>Игрок группы</span>
                <select
                  id="group-player"
                  aria-label={`Игрок группы ${group.id}`}
                  disabled={locked}
                  value={selected?.kind === 'player' ? (selected.player_id ?? '') : (selected?.kind ?? '')}
                  onChange={(e) => choose(e.target.value)}
                >
                  <option value="">Выберите решение</option>
                  {t.players.map((p) => (
                    <option key={p.player_id} value={p.player_id}>
                      {p.shirt_number ?? '—'} · {p.display_name}
                    </option>
                  ))}
                  <option value="unknown">Не определён</option>
                  <option value="material_issue">Ошибка материала</option>
                </select>
              </label>
              {selected?.kind === 'material_issue' && (
                <div className="row wrap">
                  {['Разные люди в группе', 'Это другая команда', 'Нужны другие кадры'].map((reason) => (
                    <button
                      type="button"
                      key={reason}
                      disabled={locked}
                      onClick={() => change({ ...selected, reason })}
                    >
                      {reason}
                    </button>
                  ))}
                </div>
              )}
              {selected && selected.kind !== 'player' && (
                <label className="field" htmlFor="group-reason">
                  <span>Причина решения группы</span>
                  <textarea
                    id="group-reason"
                    aria-label={`Причина решения группы ${group.id}`}
                    required
                    disabled={locked}
                    maxLength={500}
                    value={selected.reason ?? ''}
                    onChange={(e) => change({ ...selected, reason: e.target.value })}
                  />
                </label>
              )}
              {next && (
                <button
                  type="button"
                  onClick={() => {
                    openGroup(next.id);
                    groupTitle.current?.focus();
                  }}
                >
                  Следующая без решения →
                </button>
              )}
            </>
          ) : (
            <Empty>Групп с таким условием нет.</Empty>
          )}
        </section>
        <section className="surface captain-review-actions">
          {editable && (
            <>
              <p className="muted">
                {missingReason
                  ? 'Укажите причину для каждой неопределённой группы или ошибки материала.'
                  : dirty
                    ? 'Есть несохранённые изменения. Сначала сохраните решения.'
                    : issues
                      ? 'Сообщение об ошибке сохранится для организатора. Подтверждение возможно после исправления материала.'
                      : ready
                        ? 'Подтвердите решения по своей команде. Неопределённые фрагменты останутся без игрока.'
                        : 'Для каждой группы выберите игрока или укажите причину.'}
              </p>
              <div className="row wrap">
                <button
                  type="button"
                  className={dirty ? 'primary' : undefined}
                  disabled={locked || missingReason || !dirty}
                  onClick={() =>
                    void command.execute(
                      `${base}/draft`,
                      { expected_revision: t.revision, decisions: draft.value },
                      'PUT',
                    )
                  }
                >
                  Сохранить решения
                </button>
                <button
                  type="button"
                  className={ready && !dirty ? 'primary' : undefined}
                  disabled={locked || dirty || !ready}
                  onClick={() => void command.execute(`${base}/confirm`, { expected_revision: t.revision })}
                >
                  Подтвердить игроков своей команды
                </button>
              </div>
            </>
          )}
          <CommandStatus command={command} />
          <ErrorBox error={draft.error ? Error(draft.error) : undefined} />
          {Boolean(command.error) && (
            <>
              <p className="warning">Ввод сохранён на этом устройстве. Обновите данные и сравните их перед повтором.</p>
              <button onClick={onRefresh}>Сверить сохранённые решения</button>
              <details>
                <summary>Последние решения сервера</summary>
                <pre>{JSON.stringify(t.draft, null, 2)}</pre>
              </details>
            </>
          )}
          {draft.corrupt && (
            <button
              onClick={() => {
                downloadJson(draft.raw ?? draft.value, 'черновик-игроков.json');
                draft.clear();
              }}
            >
              Скачать повреждённый черновик
            </button>
          )}
        </section>
      </div>
    </>
  );
}
