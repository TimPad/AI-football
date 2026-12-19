import { useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { all, api } from '../../api/client';
import type { components } from '../../api/types';
import { ListSearch, matchesSearch } from '../../components/ListSearch';
import { Check, Empty, Field, Loading, useLoad } from '../../components/ui';
import { useDocumentTitle } from '../../components/useDocumentTitle';
import { useDraft } from '../protocol/drafts';
import { CommandStatus, useRatingCommand } from '../ratings/commands';
import { useCaptainAuth } from './CaptainAuth';
export type Application = components['schemas']['ApplicationView'];
type Team = components['schemas']['CaptainTeamView'];
type Option = components['schemas']['CaptainTournamentOption'];
export const applicationStatuses: Record<string, string> = {
  draft: 'На подготовке',
  submitted: 'Отправлена',
  changes_requested: 'Требуются изменения',
  accepted: 'Принята',
};
const deadline = (t: Option) =>
  t.deadline
    ? `${new Date(t.deadline).toLocaleString('ru-RU', { timeZone: t.timezone ?? 'Europe/Moscow' })} · ${t.timezone}`
    : 'Без срока';
const closed = (t: Option) => !t.applications_open || (!!t.deadline && Date.parse(t.deadline) <= Date.now());

export function CaptainApplications() {
  const { id = '' } = useParams();
  return <TeamApplications key={id} id={id} />;
}

function TeamApplications({ id }: { id: string }) {
  const { session } = useCaptainAuth();
  const [query, setQuery] = useState('');
  const navigate = useNavigate();
  const state = useLoad(async () => {
    const [team, applications, options] = await Promise.all([
      api<Team>(`/captain/teams/${id}`),
      all<Application>(`/captain/teams/${id}/applications`),
      all<Option>(`/captain/teams/${id}/tournament-options`),
    ]);
    return { team, applications, options };
  }, id);
  const command = useRatingCommand<Application>(`aifootball:application-create:${session!.id}:${id}`, (a) =>
    navigate(`/captain/applications/${a.id}`),
  );
  useDocumentTitle(state.data ? `Турниры и заявки · ${state.data.team.name}` : 'Турниры и заявки');
  if (!state.data) return <Loading error={state.error} retry={state.reload} />;
  const d = state.data;
  const applied = new Set(d.applications.map((a) => a.tournament_id));
  const applications = d.applications
    .filter((a) => matchesSearch(a.tournament, query))
    .sort((a, b) => Number(b.status === 'changes_requested') - Number(a.status === 'changes_requested'));
  const options = d.options
    .filter((t) => !applied.has(t.id) && matchesSearch(t, query))
    .sort((a, b) => Number(!!b.invitation_id) - Number(!!a.invitation_id));
  const open = options.filter((t) => !closed(t));
  const ended = options.filter(closed);
  return (
    <>
      <div className="page-head">
        <div>
          <h1>{d.team.name}</h1>
          <p className="muted">{d.team.archived ? 'Команда в архиве' : 'Заявки рассматривает организатор турнира.'}</p>
        </div>
        <ListSearch label="Найти турнир" value={query} onChange={setQuery} />
      </div>
      <CommandStatus command={command} />
      {!!applications.length && (
        <section className="surface captain-team-list">
          <h2>Мои заявки</h2>
          {applications.map((a) => (
            <article key={a.id} className="captain-list-row">
              <div>
                <h3 id={`tournament-${a.tournament_id}`}>{a.tournament.name}</h3>
                <p className="muted">
                  {a.tournament.season} · {a.submitted_version ? `Версия №${a.submitted_version.number}` : 'Черновик'}
                  {a.status === 'changes_requested' && a.reason && ` · ${a.reason}`}
                </p>
              </div>
              <span
                className={`chip${a.status === 'changes_requested' ? ' warn' : a.status === 'accepted' ? ' ok' : ''}`}
              >
                {applicationStatuses[a.status]}
              </span>
              <Link
                className="button"
                aria-describedby={`tournament-${a.tournament_id}`}
                to={`/captain/applications/${a.id}`}
              >
                Открыть заявку
              </Link>
            </article>
          ))}
        </section>
      )}
      {!!open.length && (
        <section className="surface captain-team-list">
          <h2>Доступные турниры</h2>
          {open.map((t) => (
            <article key={t.id} className="captain-list-row">
              <div>
                <h3 id={`tournament-${t.id}`}>{t.name}</h3>
                <p className="muted">
                  {t.season} · {t.deadline ? `Подать до ${deadline(t)}` : 'Без срока'}
                </p>
              </div>
              {t.invitation_id && <span className="chip ok">Приглашение</span>}
              <button
                type="button"
                aria-describedby={`tournament-${t.id}`}
                disabled={d.team.archived || command.locked}
                onClick={() =>
                  void command.execute(`/captain/tournaments/${t.id}/applications`, {
                    team_id: id,
                    ...(t.invitation_id ? { invitation_id: t.invitation_id } : {}),
                  })
                }
              >
                Подготовить заявку
              </button>
            </article>
          ))}
        </section>
      )}
      {ended.length > 0 && (
        <details className="surface captain-team-list">
          <summary>Подача закрыта · {ended.length}</summary>
          {ended.map((t) => (
            <p key={t.id}>
              {t.name} · {t.season}
              {t.invitation_id && ' · Приглашение'}
            </p>
          ))}
        </details>
      )}
      {!applications.length && !options.length && (
        <Empty>{query.trim() ? 'Совпадений нет' : 'Пока нет заявок и доступных турниров.'}</Empty>
      )}
    </>
  );
}

export function CaptainEntryPage() {
  const { id = '' } = useParams();
  const state = useLoad(async () => {
    const application = await api<Application>(`/captain/applications/${id}`);
    const team = await api<Team>(`/captain/teams/${application.team_id}`);
    return { application, team };
  }, id);
  useDocumentTitle(state.data ? `Заявка · ${state.data.application.tournament.name}` : 'Заявка');
  return state.data ? (
    <EntryEditor
      key={`${id}:${state.data.application.revision}`}
      {...state.data}
      onSaved={(a) => state.setData({ ...state.data!, application: a })}
      onRefresh={state.reload}
    />
  ) : (
    <Loading error={state.error} retry={state.reload} />
  );
}
type Draft = { sourceRosterRevision: number; players: Record<string, string> };
function EntryEditor({
  application: a,
  team,
  onSaved,
  onRefresh,
}: {
  application: Application;
  team: Team;
  onSaved: (a: Application) => void;
  onRefresh: () => void;
}) {
  const { session } = useCaptainAuth();
  const initial: Draft = {
    sourceRosterRevision: a.draft.source_roster_revision,
    players: Object.fromEntries(a.draft.players.map((p) => [p.player_id, p.shirt_number ?? ''])),
  };
  const draft = useDraft(
    `aifootball:application-draft:${session!.id}:${a.id}`,
    initial,
    (v: unknown): v is Draft =>
      !!v &&
      typeof v === 'object' &&
      'sourceRosterRevision' in v &&
      'players' in v &&
      !!v.players &&
      typeof v.players === 'object',
  );
  const d = draft.value;
  const dirty = JSON.stringify(d) !== JSON.stringify(initial);
  const command = useRatingCommand<Application>(`aifootball:application-command:${session!.id}:${a.id}`, (value) => {
    draft.clear();
    onSaved(value);
  });
  const locked = command.locked || draft.corrupt || team.archived || a.tournament.archived;
  const outdated = d.sourceRosterRevision !== team.revision;
  const names = new Map([
    ...a.draft.players.map((p) => [p.player_id, p.display_name] as const),
    ...team.players.map((m) => [m.player_id, m.player.name] as const),
  ]);
  const ids = [
    ...new Set([...Object.keys(d.players), ...team.players.filter((p) => !p.player.archived).map((p) => p.player_id)]),
  ];
  function check(id: string, yes: boolean) {
    const players = { ...d.players };
    if (yes) players[id] = team.players.find((p) => p.player_id === id)?.shirt_number ?? '';
    else delete players[id];
    draft.change({ ...d, players });
  }
  return (
    <>
      <Link className="breadcrumb" to={`/captain/teams/${a.team_id}/applications`}>
        ← Турниры команды
      </Link>
      <div className="page-head">
        <div>
          <h1>{a.tournament.name}</h1>
          <p className="muted">
            {a.team_name} · {applicationStatuses[a.status]}
          </p>
        </div>
        <span className="chip">{deadline(a.tournament)}</span>
      </div>
      {a.reason && <div className={a.status === 'changes_requested' ? 'warning' : 'draft-banner'}>{a.reason}</div>}
      {closed(a.tournament) && <p className="warning">Подача заявок закрыта. Сохранённая версия остаётся доступной.</p>}
      <div className={a.submitted_version ? 'captain-application-columns' : undefined}>
        <section className="surface">
          <h2>Черновик заявки</h2>
          <p className="muted">Номера относятся к этому турниру. Отправленная версия сохранится в истории.</p>
          {outdated && (
            <p className="warning">Постоянный состав изменился. Сравните его с черновиком перед отправкой.</p>
          )}
          <button
            disabled={locked}
            onClick={() =>
              draft.change({
                sourceRosterRevision: team.revision ?? 0,
                players: Object.fromEntries(
                  team.players.filter((m) => !m.player.archived).map((m) => [m.player_id, m.shirt_number ?? '']),
                ),
              })
            }
          >
            Взять текущий состав
          </button>
          <fieldset className="team-fieldset" disabled={locked}>
            {ids.map((id) => (
              <div className="roster-row" key={id}>
                <Check
                  label={names.get(id) ?? 'Игрок из прежней заявки'}
                  checked={id in d.players}
                  onChange={(yes) => check(id, yes)}
                />
                {id in d.players && (
                  <Field label={`Номер ${names.get(id) ?? 'игрока'}`}>
                    <input
                      maxLength={10}
                      value={d.players[id]}
                      onChange={(e) => draft.change({ ...d, players: { ...d.players, [id]: e.target.value } })}
                    />
                  </Field>
                )}
              </div>
            ))}
          </fieldset>
          <p className="muted small">
            {dirty ? 'Сначала сохраните изменения черновика' : `Игроков: ${Object.keys(d.players).length}`}
          </p>
          <div className="row wrap">
            <button
              disabled={locked}
              onClick={() =>
                void command.execute(
                  `/captain/applications/${a.id}/draft`,
                  {
                    expected_revision: a.revision,
                    source_roster_revision: d.sourceRosterRevision,
                    players: Object.entries(d.players).map(([player_id, shirt_number]) => ({
                      player_id,
                      shirt_number: shirt_number || null,
                    })),
                  },
                  'PUT',
                )
              }
            >
              {a.status === 'accepted' ? 'Сохранить новый черновик' : 'Сохранить черновик заявки'}
            </button>
            <button
              className="primary"
              disabled={
                locked ||
                dirty ||
                outdated ||
                closed(a.tournament) ||
                a.status === 'submitted' ||
                a.status === 'accepted' ||
                !Object.keys(d.players).length
              }
              onClick={() =>
                void command.execute(`/captain/applications/${a.id}/submit`, { expected_revision: a.revision })
              }
            >
              Отправить заявку
            </button>
          </div>
          <CommandStatus command={command} />
          {Boolean(command.error) && <button onClick={onRefresh}>Сверить свежую версию, сохранив ввод</button>}
        </section>
        {a.submitted_version && (
          <section className="surface">
            <h2>Отправленная версия №{a.submitted_version.number}</h2>
            <p className="muted">
              {a.accepted_version_id === a.submitted_version.id
                ? 'Эта версия принята организатором'
                : 'Изменения черновика не меняют эту версию'}
            </p>
            <ul className="captain-frozen-roster">
              {a.submitted_version.payload.players.map((p) => (
                <li key={p.player_id}>
                  <span>{p.display_name}</span>
                  <b>№ {p.shirt_number ?? '—'}</b>
                </li>
              ))}
            </ul>

            {(a.versions?.length ?? 0) > 1 && (
              <details>
                <summary>История заявок</summary>
                {a.versions!.map((v) => (
                  <p key={v.id}>
                    Версия №{v.number} · Игроков: {v.payload.players.length}
                    {v.id === a.accepted_version_id ? ' · принята' : ''}
                  </p>
                ))}
              </details>
            )}
          </section>
        )}
      </div>
    </>
  );
}
