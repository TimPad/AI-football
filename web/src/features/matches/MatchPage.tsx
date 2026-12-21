import { type FormEvent, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { api } from '../../api/client';
import type { DraftCommand, Match, Regulation, Roster, Tournament } from '../../api/domain';
import { statuses } from '../../api/domain';
import { Check, ErrorBox, Field, Loading, useLoad } from '../../components/ui';
import { HallSelection } from '../halls/HallSelection';
import { RegulationForm } from '../tournaments/RegulationForm';
import { BroadcastFields, readBroadcast } from './BroadcastFields';
import { dateTime, localInput, zonedToUtc } from './timezone';
export function Lineups({ match, dispatch }: { match: Match; dispatch: (d: DraftCommand) => Promise<unknown> }) {
  const state = useLoad(
    async () =>
      Promise.all([
        api<Roster>(`/entries/${match.home_entry_id}/players`),
        api<Roster>(`/entries/${match.away_entry_id}/players`),
      ]),
    match.id,
  );
  const [selection, setSelection] = useState<{ version: string; ids: string[] }>();
  const current = match.lineup.map((p) => p.entry_player_id);
  const version = JSON.stringify([match.id, [...current].sort()]);
  const chosen = selection?.version === version ? selection.ids : current;
  const limit = (match.regulation_override ?? match.regulation.rules).match_roster_limit;
  const rosters = state.data?.map((r) => ({ ...r, players: r.players.filter((p) => p.active && !p.player.archived) }));
  const count = (r: Roster) => r.players.filter((p) => chosen.includes(p.id)).length;
  const over = rosters?.some((r) => count(r) > limit);
  const missing = rosters ? chosen.filter((id) => !rosters.some((r) => r.players.some((p) => p.id === id))) : [];
  useEffect(() => {
    const reload = () => state.reload();
    window.addEventListener('focus', reload);
    return () => window.removeEventListener('focus', reload);
  }, [state.reload]);
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  async function save() {
    setBusy(true);
    setError(undefined);
    try {
      await dispatch({
        kind: 'set_lineup',
        payload: {
          players: rosters!.flatMap((r, i) =>
            r.players
              .filter((p) => chosen.includes(p.id))
              .map((p) => ({ entry_player_id: p.id, side: i ? ('away' as const) : ('home' as const) })),
          ),
        },
      });
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }
  return (
    <section className="surface">
      <div className="panel-head">
        <div>
          <h2>Составы на матч</h2>
          <p className="muted">
            В протоколе можно выбрать только игроков из состава на матч. Отметьте участников из заявки команды и
            сохраните составы.
          </p>
        </div>
        <button type="button" disabled={busy} onClick={state.reload}>
          Обновить заявки
        </button>
      </div>
      {rosters ? (
        <div className="form-grid">
          {rosters.map((r) => (
            <div key={r.id}>
              <h3>{r.team.name}</h3>
              <p className={count(r) > limit ? 'warning' : 'muted'}>
                В составе {count(r)} из {limit} · В заявке {r.players.length}
              </p>
              {count(r) > limit && <p role="alert">Уберите из состава лишних игроков ({count(r) - limit}).</p>}
              {r.players.map((p) => (
                <Check
                  key={p.id}
                  label={`${p.shirt_number ?? '—'} · ${p.player.name}`}
                  checked={chosen.includes(p.id)}
                  onChange={(v) =>
                    setSelection({ version, ids: v ? [...chosen, p.id] : chosen.filter((id) => id !== p.id) })
                  }
                />
              ))}
              {!r.players.length && (
                <p>
                  В заявке нет игроков.{' '}
                  <Link to={`/tournaments/${r.tournament_id}/teams/${r.id}`}>Заполнить заявку →</Link>
                </p>
              )}
            </div>
          ))}
        </div>
      ) : (
        <Loading error={state.error} />
      )}
      <ErrorBox error={error} />
      {rosters && <ErrorBox error={state.error} />}
      {missing.map((id) => (
        <div key={id} className="row">
          <span className="warning">
            {match.lineup.find((p) => p.entry_player_id === id)?.display_name ?? 'Выбранный игрок'} отсутствует в
            действующей заявке.
          </span>
          <button
            type="button"
            disabled={busy || !match.protocol.draft}
            onClick={() => setSelection({ version, ids: chosen.filter((i) => i !== id) })}
          >
            Убрать из состава
          </button>
        </div>
      ))}
      <button
        className="primary"
        disabled={busy || !match.protocol.draft || !rosters || over || missing.length > 0 || !!state.error}
        onClick={save}
      >
        Сохранить составы
      </button>
    </section>
  );
}
export function MatchInfo({ match, dispatch }: { match: Match; dispatch: (d: DraftCommand) => Promise<unknown> }) {
  const [hallId, setHallId] = useState(match.hall_id ?? '');
  const [cameraId, setCameraId] = useState(match.camera_profile_id ?? '');
  const state = useLoad(() => api<Tournament>(`/tournaments/${match.tournament_id}`), match.tournament_id);
  const [error, setError] = useState<unknown>();
  const [override, setOverride] = useState<Regulation | null>(match.regulation_override);
  const [editRules, setEditRules] = useState(false);
  const [busy, setBusy] = useState(false);
  const zone = state.data?.timezone;
  async function save(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setBusy(true);
    setError(undefined);
    const f = new FormData(e.currentTarget);
    try {
      await dispatch({
        kind: 'update_match',
        payload: {
          stage_label: String(f.get('stage_label') || '') || null,
          scheduled_at: zonedToUtc(String(f.get('date')), zone!),
          ...(hallId ? { hall_id: hallId, camera_profile_id: cameraId || null } : {}),
          ...readBroadcast(f),
          referees: String(f.get('referees'))
            .split(',')
            .map((s) => s.trim())
            .filter(Boolean),
          regulation_override: override,
          override_reason: override ? String(f.get('reason')) : null,
        },
      });
      if (f.get('status') !== match.status)
        await dispatch({ kind: 'set_status', payload: { status: String(f.get('status')) as Match['status'] } });
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }
  if (!zone) return <Loading error={state.error} />;
  return (
    <section className="surface">
      <h2>Информация о матче</h2>
      {match.camera_profile_id && (
        <p>
          <a className="button" href={`/api/v1/matches/${match.id}/cv-config`}>
            Скачать координаты для CV
          </a>
        </p>
      )}
      {!match.hall_id && (
        <p className="muted">Прежнее место проведения: {match.venue_label || 'не указано'}. Зал можно выбрать позже.</p>
      )}
      <p className="muted">
        {dateTime(match.scheduled_at, zone)} · {match.regulation.variant_name}, версия {match.regulation.version}
      </p>
      <form onSubmit={save}>
        <div className="form-grid">
          <Field label={`Дата и время · ${zone}`}>
            <input name="date" required type="datetime-local" defaultValue={localInput(match.scheduled_at, zone)} />
          </Field>
          <HallSelection
            hallId={hallId}
            cameraId={cameraId}
            snapshot={match.hall_snapshot}
            required={!!match.hall_id}
            onChange={(h, c) => {
              setHallId(h);
              setCameraId(c);
            }}
          />
          <Field label="Судьи, через запятую">
            <input name="referees" defaultValue={match.referees.join(', ')} />
          </Field>
          <Field label="Статус матча">
            <select name="status" defaultValue={match.status}>
              {Object.entries(statuses).map(([value, label]) => (
                <option key={value} value={value}>
                  {label}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Стадия матча">
            <input name="stage_label" maxLength={100} defaultValue={match.stage_label ?? ''} />
          </Field>
          <BroadcastFields url={match.broadcast_url} embed={match.broadcast_embed_url} />
        </div>
        <Check
          label="Особые правила для этого матча"
          checked={!!override}
          onChange={(v) => {
            setOverride(v ? structuredClone(match.regulation.rules) : null);
            setEditRules(v);
          }}
        />
        {override && (
          <>
            <Field label="Почему правила другие">
              <textarea name="reason" required maxLength={2000} defaultValue={match.override_reason ?? ''} />
            </Field>
            <button type="button" onClick={() => setEditRules(true)}>
              Изменить особые правила
            </button>
          </>
        )}
        <ErrorBox error={error} />
        <button disabled={busy || editRules || !match.protocol.draft} className="primary">
          Сохранить информацию
        </button>
      </form>
      {editRules && override && (
        <RegulationForm
          initial={override}
          submitLabel="Применить исключение к форме"
          onSave={async (r) => {
            setOverride(r);
            setEditRules(false);
          }}
        />
      )}
    </section>
  );
}
