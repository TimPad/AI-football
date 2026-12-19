import { Plus, Trophy, Users } from 'lucide-react';
import { type FormEvent, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { api, post } from '../../api/client';
import type { components } from '../../api/types';
import { Field, Loading, useLoad } from '../../components/ui';
import { useDocumentTitle } from '../../components/useDocumentTitle';
import { TeamEditor } from '../catalog/TeamEditor';
import { CommandStatus, useRatingCommand } from '../ratings/commands';
import { RosterImportEditor, RosterImportLaunch } from '../roster-import/RosterImportPage';
import type { ImportView } from '../roster-import/types';
import { useCaptainAuth } from './CaptainAuth';

type CaptainTeam = components['schemas']['CaptainTeamView'];
export function CaptainHome() {
  useDocumentTitle('Мои команды');
  const teams = useLoad(() => api<{ items: CaptainTeam[] }>('/captain/teams'), 'captain-teams');
  return (
    <>
      <div className="page-head">
        <h1>Мои команды</h1>
        {teams.data?.items.length ? (
          <Link className="button primary" to="/captain/teams/new">
            <Plus aria-hidden="true" /> Создать команду
          </Link>
        ) : null}
      </div>
      {!teams.data ? (
        <Loading error={teams.error} retry={teams.reload} />
      ) : !teams.data.items.length ? (
        <section className="surface empty-action">
          <h2>Команд пока нет</h2>
          <p>
            Создайте команду и добавьте игроков — вручную или из Excel. Потом подайте заявку в турнир: организатор
            увидит её в своём кабинете.
          </p>
          <Link className="button primary" to="/captain/teams/new">
            <Plus aria-hidden="true" /> Создать команду
          </Link>
          <p className="small">
            Если организатор пригласил вас в уже созданную команду, она появится здесь после принятия приглашения.
          </p>
        </section>
      ) : (
        <section className="surface captain-team-list">
          {teams.data.items.map((t) => (
            <article key={t.id} className="captain-list-row">
              <div>
                <h2>{t.name}</h2>
                <p className="muted">
                  {t.archived ? 'В архиве · ' : ''}Игроков: {t.players.length}
                </p>
              </div>
              <div className="row wrap">
                <Link
                  className="button"
                  to={`/captain/teams/${t.id}`}
                  aria-label={`${t.players.length || t.archived ? 'Состав' : 'Добавить игроков'} · ${t.name}`}
                >
                  <Users aria-hidden="true" />
                  {t.players.length || t.archived ? 'Состав' : 'Добавить игроков'}
                </Link>
                <Link
                  className="button"
                  to={`/captain/teams/${t.id}/applications`}
                  aria-label={`Турниры и заявки · ${t.name}`}
                >
                  <Trophy aria-hidden="true" />
                  Турниры и заявки
                </Link>
              </div>
            </article>
          ))}
        </section>
      )}
    </>
  );
}
export function CaptainTeamPage() {
  const { id } = useParams();
  return <TeamContent key={id ?? 'new'} id={id} />;
}
function TeamContent({ id }: { id?: string }) {
  const { session } = useCaptainAuth();
  const navigate = useNavigate();
  const state = useLoad(() => (id ? api<CaptainTeam>(`/captain/teams/${id}`) : Promise.resolve(null)), id ?? 'new');
  useDocumentTitle(state.data?.name ? `Состав · ${state.data.name}` : id ? 'Состав команды' : 'Создать команду');
  if (state.data === undefined) return <Loading error={state.error} retry={state.reload} />;
  const team = state.data ?? undefined;
  return (
    <>
      {(team?.profile_proposals?.length ?? 0) > 0 && (
        <section className="surface">
          <h2>Предложения по игрокам</h2>
          <p className="muted">
            Отправлено организатору: {team!.profile_proposals!.filter((p) => p.status === 'pending').length}.
            Сохранённые карточки изменятся после рассмотрения.
          </p>
        </section>
      )}
      <TeamEditor
        key={`${id ?? 'new'}:${team?.revision ?? 0}`}
        embedded
        actorId={session!.id}
        draftScope={`captain:${id ?? 'new'}`}
        imagePrefix="/captain/images"
        hidePlayerPicker
        existing={team}
        importSlot={
          team ? (
            <RosterImportLaunch scope="team" targetId={team.id} audience="captain" disabled={team.archived} />
          ) : undefined
        }
        players={team?.players.map((m) => m.player) ?? []}
        onSubmit={async (body) => {
          const { expected_revision, ...create } = body;
          return id
            ? api<CaptainTeam>(`/captain/teams/${id}`, { method: 'PUT', body: JSON.stringify(body) })
            : post<CaptainTeam>('/captain/teams', create);
        }}
        onSaved={(saved) => {
          if (!id) navigate(`/captain/teams/${saved.id}`, { replace: true });
          else state.reload();
        }}
      />
      {team && !team.archived && <PlayerRequest teamId={team.id} onSaved={state.reload} />}
    </>
  );
}
export function CaptainRosterImportPage() {
  const { id = '' } = useParams();
  const { session } = useCaptainAuth();
  const state = useLoad(() => api<ImportView>(`/captain/roster-imports/${id}`), id);
  return state.data ? (
    <RosterImportEditor key={id} value={state.data} actorId={session!.id} onLoaded={state.setData} audience="captain" />
  ) : (
    <Loading error={state.error} retry={state.reload} />
  );
}
function PlayerRequest({ teamId, onSaved }: { teamId: string; onSaved: () => void }) {
  const { session } = useCaptainAuth();
  const [name, setName] = useState('');
  const [number, setNumber] = useState('');
  const command = useRatingCommand(`aifootball:captain-person-request:${session!.id}:${teamId}`, () => {
    setName('');
    setNumber('');
    onSaved();
  });
  async function submit(e: FormEvent) {
    e.preventDefault();
    await command.execute(`/captain/teams/${teamId}/profile-proposals`, {
      player_id: crypto.randomUUID(),
      revision: 0,
      name,
      shirt_number: number || null,
    });
  }
  return (
    <details className="surface">
      <summary>Запросить добавление игрока у организатора</summary>
      <p className="muted">
        Если игрок уже выступал за другую команду, организатор проверит его карточку. Изменения в общей карточке тоже
        подтверждает организатор.
      </p>
      <form onSubmit={submit}>
        <div className="form-grid">
          <Field label="ФИО для запроса">
            <input
              required
              maxLength={200}
              disabled={command.locked}
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </Field>
          <Field label="Командный номер для запроса">
            <input
              maxLength={10}
              disabled={command.locked}
              value={number}
              onChange={(e) => setNumber(e.target.value)}
            />
          </Field>
        </div>
        <button disabled={command.locked} type="submit">
          Отправить обращение
        </button>
      </form>
      <CommandStatus command={command} />
    </details>
  );
}
