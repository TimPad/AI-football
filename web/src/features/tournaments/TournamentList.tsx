import { Plus, Users } from 'lucide-react';
import { type FormEvent, useState } from 'react';
import { Link } from 'react-router-dom';
import { all, api, post } from '../../api/client';
import type { Tournament } from '../../api/domain';
import { GlassHighlight, GlassSwitch } from '../../components/GlassSwitch';
import { ListSearch, matchesSearch } from '../../components/ListSearch';
import { Empty, ErrorBox, Field, Loading, useLoad } from '../../components/ui';
import { useDocumentTitle } from '../../components/useDocumentTitle';
import { dateRange } from '../matches/timezone';
// Сезон считается из дат: «2026» или «2026/2027» — отдельное поле не нужно.
export const seasonOf = (starts: string, ends: string) => {
  const a = starts.slice(0, 4),
    b = ends.slice(0, 4);
  return !a ? '' : !b || a === b ? a : `${a}/${b}`;
};
export const TIMEZONES: [string, string][] = [
  ['Europe/Kaliningrad', 'Калининград (МСК−1)'],
  ['Europe/Moscow', 'Москва (МСК)'],
  ['Europe/Samara', 'Самара (МСК+1)'],
  ['Asia/Yekaterinburg', 'Екатеринбург (МСК+2)'],
  ['Asia/Omsk', 'Омск (МСК+3)'],
  ['Asia/Novosibirsk', 'Новосибирск (МСК+4)'],
  ['Asia/Krasnoyarsk', 'Красноярск (МСК+4)'],
  ['Asia/Irkutsk', 'Иркутск (МСК+5)'],
  ['Asia/Yakutsk', 'Якутск (МСК+6)'],
  ['Asia/Vladivostok', 'Владивосток (МСК+7)'],
  ['Asia/Magadan', 'Магадан (МСК+8)'],
  ['Asia/Kamchatka', 'Камчатка (МСК+9)'],
];
export const timezoneName = (tz: string) => TIMEZONES.find(([id]) => id === tz)?.[1] ?? tz;
export function TimezoneSelect({
  value,
  onChange,
  name,
}: {
  value?: string;
  onChange?: (v: string) => void;
  name?: string;
}) {
  const current = value ?? 'Europe/Moscow';
  const known = TIMEZONES.some(([id]) => id === current);
  return (
    <select
      name={name}
      required
      {...(onChange ? { value: current, onChange: (e) => onChange(e.target.value) } : { defaultValue: current })}
    >
      {!known && <option value={current}>{current}</option>}
      {TIMEZONES.map(([id, label]) => (
        <option key={id} value={id}>
          {label}
        </option>
      ))}
    </select>
  );
}
export function TournamentFields({ value }: { value?: Tournament }) {
  return (
    <div className="form-grid">
      <Field label="Название турнира">
        <input name="name" required maxLength={200} defaultValue={value?.name} />
      </Field>
      <Field label="Часовой пояс">
        <TimezoneSelect name="timezone" value={value?.timezone} />
      </Field>
      <Field label="Начало турнира">
        <input name="starts_on" type="date" required defaultValue={value?.starts_on} />
      </Field>
      <Field label="Окончание турнира">
        <input name="ends_on" type="date" required defaultValue={value?.ends_on} />
      </Field>
    </div>
  );
}
export function TournamentSettings({ value, onSaved }: { value?: Tournament; onSaved: (t: Tournament) => void }) {
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    const body = { ...Object.fromEntries(f), season: seasonOf(String(f.get('starts_on')), String(f.get('ends_on'))) };
    setBusy(true);
    setError(undefined);
    try {
      const t = value
        ? await api<Tournament>(`/tournaments/${value.id}`, {
            method: 'PATCH',
            body: JSON.stringify({ ...body, expected_revision: value.revision }),
          })
        : await post<Tournament>('/tournaments', body);
      onSaved(t);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }
  return (
    <form onSubmit={submit}>
      <fieldset className="team-fieldset" disabled={busy || value?.archived}>
        <TournamentFields value={value} />
        <ErrorBox error={error} />
        <button type="submit" className="primary" disabled={busy}>
          {value ? 'Сохранить настройки' : 'Создать турнир'}
        </button>
      </fieldset>
    </form>
  );
}
export function TournamentList() {
  useDocumentTitle('Турниры');
  const state = useLoad(() => all<Tournament>('/tournaments'), 'tournaments');
  const [archive, setArchive] = useState(false);
  const [search, setSearch] = useState('');
  const filtered = (state.data ?? []).filter((item) => item.archived === archive && matchesSearch(item, search));
  return (
    <>
      <div className="page-head">
        <h1>Турниры</h1>
        <Link className="button primary" to="/tournaments/new">
          <Plus aria-hidden="true" /> Создать турнир
        </Link>
      </div>
      <div className="list-tools">
        <fieldset className="tournament-filter" aria-label="Состояние турниров">
          <GlassSwitch value={archive ? 'archive' : 'current'} backdrop=".tournament-filter">
            <button type="button" aria-pressed={!archive} onClick={() => setArchive(false)}>
              {!archive && <GlassHighlight />}Действующие
            </button>
            <button type="button" aria-pressed={archive} onClick={() => setArchive(true)}>
              {archive && <GlassHighlight />}Архив
            </button>
          </GlassSwitch>
        </fieldset>
        <ListSearch label="Найти турнир" value={search} onChange={setSearch} />
      </div>
      <section className="surface tournaments-results">
        {!state.data ? (
          <Loading error={state.error} retry={state.reload} />
        ) : filtered.length === 0 ? (
          <Empty>
            {search.trim()
              ? 'Совпадений нет'
              : archive
                ? 'В архиве пока нет турниров'
                : 'Создайте первый турнир, затем настройте регламент и добавьте команды.'}
          </Empty>
        ) : (
          <div className="table-scroll">
            <table aria-label="Турниры организатора">
              <thead>
                <tr>
                  <th scope="col">Турнир</th>
                  <th scope="col">Сезон</th>
                  <th scope="col">Даты</th>
                  <th scope="col">Команды</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((t) => (
                  <tr key={t.id}>
                    <td>
                      <div className="tournament-name">
                        <Link className="strong" to={`/tournaments/${t.id}`}>
                          {t.name}
                        </Link>
                        {t.archived ? (
                          <span className="chip">В архиве</span>
                        ) : t.visibility === 'public' ? (
                          <span className="chip ok">На сайте</span>
                        ) : (
                          <span className="chip">Черновик</span>
                        )}
                      </div>
                    </td>
                    <td>{t.season}</td>
                    <td>{dateRange(t.starts_on, t.ends_on)}</td>
                    <td>
                      <Link
                        aria-label={`Команды и заявки турнира ${t.name}`}
                        title="Команды и заявки"
                        to={`/tournaments/${t.id}?tab=teams`}
                      >
                        <Users aria-hidden="true" />
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
