import { useState } from 'react';
import { Link } from 'react-router-dom';
import { all } from '../../api/client';
import type { Team, Tournament } from '../../api/domain';
import type { components } from '../../api/types';
import { Check, Empty, Field, Loading, useLoad } from '../../components/ui';
import { useAuth } from '../auth/Auth';
import { localInput, zonedToUtc } from '../matches/timezone';
import { CommandStatus, useRatingCommand } from '../ratings/commands';
import { type Application, applicationStatuses } from './CaptainEntryPage';
export function ApplicationSettings({ tournament: t, onSaved }: { tournament: Tournament; onSaved: () => void }) {
  const { session } = useAuth();
  const [open, setOpen] = useState(t.applications_open ?? true);
  const [until, setUntil] = useState(t.applications_deadline ? localInput(t.applications_deadline, t.timezone) : '');
  const command = useRatingCommand(`aifootball:application-settings:${session!.id}:${t.id}`, onSaved);
  return (
    <section className="surface">
      <h2>Приём заявок капитанов</h2>
      <Check disabled={command.locked || t.archived} label="Открыт приём заявок" checked={open} onChange={setOpen} />
      <Field label={`Срок подачи · ${t.timezone}`}>
        <input
          type="datetime-local"
          disabled={command.locked || t.archived}
          value={until}
          onChange={(e) => setUntil(e.target.value)}
        />
      </Field>
      <button
        disabled={command.locked || t.archived}
        onClick={() =>
          void command.execute(
            `/tournaments/${t.id}/applications/settings`,
            {
              expected_revision: t.revision,
              applications_open: open,
              deadline: until ? zonedToUtc(until, t.timezone) : null,
            },
            'PUT',
          )
        }
      >
        Сохранить приём заявок
      </button>
      <CommandStatus command={command} />
    </section>
  );
}
export function TournamentApplications({
  tid,
  archived,
  onSaved,
}: {
  tid: string;
  archived: boolean;
  onSaved?: () => void;
}) {
  const { session } = useAuth();
  const [reasons, setReasons] = useState<Record<string, string>>({});
  const [selected, setSelected] = useState('');
  const state = useLoad(async () => {
    const [applications, invitations, teams] = await Promise.all([
      all<Application>(`/tournaments/${tid}/applications`),
      all<components['schemas']['EntryInvitationView']>(`/tournaments/${tid}/entry-invitations`),
      all<Team>('/teams'),
    ]);
    return { applications, invitations, teams };
  }, tid);
  const command = useRatingCommand(`aifootball:applications-admin:${session!.id}:${tid}`, () => {
    state.reload();
    onSaved?.();
  });
  if (!state.data) return <Loading error={state.error} retry={state.reload} />;
  const d = state.data;
  const locked = command.locked || archived;
  return (
    <section className="surface">
      <h2>Заявки капитанов</h2>
      {d.applications.length > 0 && (
        <p className="muted">Принимается отправленная версия. Составы уже созданных матчей не изменятся.</p>
      )}
      {!d.applications.length ? (
        <Empty>Отправленных заявок пока нет.</Empty>
      ) : (
        d.applications.map((a) => {
          const key = `${a.id}:${a.revision}`;
          const reason = reasons[key] ?? '';
          return (
            <details className="captain-incoming-application" key={a.id} open={a.status === 'submitted'}>
              <summary>
                {a.team_name} · {applicationStatuses[a.status]}
                {a.submitted_version ? ` · версия №${a.submitted_version.number}` : ''}
              </summary>
              {a.submitted_version && (
                <ul className="captain-frozen-roster">
                  {a.submitted_version.payload.players.map((p) => (
                    <li key={p.player_id}>
                      <span>{p.display_name}</span>
                      <b>№ {p.shirt_number ?? '—'}</b>
                    </li>
                  ))}
                </ul>
              )}
              {a.reason && <p className="muted">{a.reason}</p>}
              {a.status === 'submitted' && a.submitted_version && (
                <>
                  <Field label="Комментарий организатора к заявке">
                    <input
                      maxLength={1000}
                      value={reason}
                      disabled={locked}
                      onChange={(e) => setReasons({ ...reasons, [key]: e.target.value })}
                    />
                  </Field>
                  <div className="row wrap">
                    <button
                      className="primary"
                      disabled={locked || !reason.trim()}
                      onClick={() =>
                        void command.execute(`/tournaments/${tid}/applications/${a.id}/accept`, {
                          expected_revision: a.revision,
                          version_id: a.submitted_version!.id,
                          reason,
                        })
                      }
                    >
                      Принять заявку {a.team_name}
                    </button>
                    <button
                      disabled={locked || !reason.trim()}
                      onClick={() =>
                        void command.execute(`/tournaments/${tid}/applications/${a.id}/request-changes`, {
                          expected_revision: a.revision,
                          reason,
                        })
                      }
                    >
                      Вернуть на исправление {a.team_name}
                    </button>
                  </div>
                </>
              )}
            </details>
          );
        })
      )}
      <details>
        <summary>Пригласить команду в турнир</summary>
        <Field label="Команда для приглашения в турнир">
          <select value={selected} disabled={locked} onChange={(e) => setSelected(e.target.value)}>
            <option value="">Выберите команду</option>
            {d.teams
              .filter((t) => !t.archived)
              .map((t) => (
                <option key={t.id} value={t.id}>
                  {t.name}
                </option>
              ))}
          </select>
        </Field>
        <button
          disabled={locked || !selected}
          onClick={() => void command.execute(`/tournaments/${tid}/entry-invitations`, { team_id: selected })}
        >
          Пригласить команду
        </button>
        <p className="muted small">
          Капитан должен согласиться и отправить состав. Управление капитаном доступно в{' '}
          <Link to={selected ? `/teams/${selected}` : '/teams'}>карточке команды</Link>.
        </p>
        {d.invitations
          .filter((i) => i.active)
          .map((i) => (
            <p key={i.id}>
              {i.team_name}{' '}
              <button
                className="quiet"
                disabled={locked}
                onClick={() =>
                  void command.execute(`/tournaments/${tid}/entry-invitations/${i.id}/revoke`, { expected_revision: 0 })
                }
              >
                Отозвать приглашение в турнир
              </button>
            </p>
          ))}
      </details>
      <CommandStatus command={command} />
    </section>
  );
}
