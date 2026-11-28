import { Plus, Trash2, Users } from 'lucide-react';
import type { ReactNode } from 'react';
import { type FormEvent, useState } from 'react';
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom';
import { ApiError, all, api, post } from '../../api/client';
import { type Player, type ProfilePlayer, positions, type TeamProfile } from '../../api/domain';
import { ErrorBox, Field, Loading, useLoad } from '../../components/ui';
import { useAuth } from '../auth/Auth';
import { CaptainAccessPanel } from '../captain/CaptainAccessPanel';
import { useDraft } from '../protocol/drafts';
import { RosterImportLaunch } from '../roster-import/RosterImportPage';
import { ProfileImage } from './ProfileImage';

export { positions };
export function age(birth: string | null) {
  if (!birth) return null;
  const now = new Date(),
    date = new Date(birth + 'T12:00:00');
  let value = now.getFullYear() - date.getFullYear();
  if (now.getMonth() < date.getMonth() || (now.getMonth() === date.getMonth() && now.getDate() < date.getDate()))
    value--;
  return value >= 0 ? value : null;
}
export type TeamSave = Omit<Draft, 'attempted'>;
type Draft = {
  request_id: string;
  expected_revision: number;
  name: string;
  description: string;
  logo_id: string | null;
  players: ProfilePlayer[];
  attempted: boolean;
};
function blankPlayer(): ProfilePlayer {
  return {
    player_id: crypto.randomUUID(),
    revision: 0,
    name: '',
    shirt_number: null,
    photo_id: null,
    birth_date: null,
    position: null,
    height_cm: null,
    weight_kg: null,
  };
}
function rowFromPlayer(p: Player, number: string | null = null): ProfilePlayer {
  return {
    player_id: p.id,
    revision: p.revision,
    name: p.name,
    shirt_number: number,
    photo_id: p.photo_id,
    birth_date: p.birth_date,
    position: p.position,
    height_cm: p.height_cm,
    weight_kg: p.weight_kg,
  };
}
function emptyRow(p: ProfilePlayer) {
  return (
    !p.name.trim() &&
    !p.shirt_number &&
    !p.photo_id &&
    !p.birth_date &&
    !p.position &&
    p.height_cm == null &&
    p.weight_kg == null
  );
}
function initialDraft(team?: TeamProfile): Draft {
  return {
    request_id: crypto.randomUUID(),
    expected_revision: team?.revision ?? 0,
    name: team?.name ?? '',
    description: team?.description ?? '',
    logo_id: team?.logo_id ?? null,
    players: team?.players.map((m) => rowFromPlayer(m.player, m.shirt_number)) ?? [blankPlayer()],
    attempted: false,
  };
}
function validDraft(v: unknown): v is Draft {
  if (!v || typeof v !== 'object') return false;
  const d = v as Draft;
  return (
    typeof d.request_id === 'string' &&
    typeof d.expected_revision === 'number' &&
    typeof d.attempted === 'boolean' &&
    typeof d.name === 'string' &&
    typeof d.description === 'string' &&
    Array.isArray(d.players) &&
    d.players.every(
      (p) => typeof p.player_id === 'string' && typeof p.name === 'string' && typeof p.revision === 'number',
    )
  );
}

export function TeamPage() {
  const { id } = useParams();
  return <TeamPageContent key={id ?? 'new'} id={id} />;
}
function TeamPageContent({ id }: { id?: string }) {
  const navigate = useNavigate();
  const location = useLocation();
  const [saved, setSaved] = useState(Boolean(location.state?.teamCreated));
  const state = useLoad(async () => {
    const [existing, players] = await Promise.all([
      id ? api<TeamProfile>(`/teams/${id}`) : Promise.resolve(undefined),
      all<Player>('/players'),
    ]);
    return { existing, players };
  }, id ?? 'new');
  if (!state.data) return <Loading error={state.error} retry={state.reload} />;
  return (
    <>
      <TeamEditor
        key={`${id ?? 'new'}:${state.data.existing?.revision ?? 0}`}
        {...state.data}
        savedInitially={saved}
        onSaved={(team) => {
          state.setData({ ...state.data!, existing: team });
          setSaved(true);
          if (!id) navigate(`/teams/${team.id}`, { replace: true, state: { teamCreated: true } });
        }}
      />
      {state.data.existing && <CaptainAccessPanel teamId={state.data.existing.id} players={state.data.players} />}
    </>
  );
}

export function TeamEditor({
  existing,
  players,
  onSaved,
  onSubmit,
  embedded = false,
  savedInitially = false,
  draftScope,
  actorId,
  imagePrefix = '/catalog/images',
  hidePlayerPicker = false,
  importSlot,
}: {
  existing?: TeamProfile;
  players: Player[];
  onSaved: (team: TeamProfile) => void;
  onSubmit?: (body: TeamSave) => Promise<TeamProfile>;
  embedded?: boolean;
  savedInitially?: boolean;
  draftScope?: string;
  actorId?: string;
  imagePrefix?: string;
  hidePlayerPicker?: boolean;
  importSlot?: ReactNode;
}) {
  // Импорт Excel — второй кнопкой рядом с «Добавить игрока»; до первого сохранения команды импортировать некуда.
  const auth = useAuth();
  const [initial] = useState(() => initialDraft(existing));
  const draft = useDraft(
    `aifootball:team:${actorId ?? auth?.session?.id}:${draftScope ?? existing?.id ?? 'new'}`,
    initial,
    validDraft,
  );
  const d = draft.value;
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const [uploads, setUploads] = useState(0);
  const [selected, setSelected] = useState('');
  const [restored] = useState(draft.dirty);
  const [saved, setSaved] = useState(savedInitially);
  const locked = busy || d.attempted || draft.corrupt || !!existing?.archived;
  function change(next: Draft) {
    setSaved(false);
    draft.change({ ...next, request_id: crypto.randomUUID() });
  }
  function updateRow(id: string, patch: Partial<ProfilePlayer>) {
    change({ ...d, players: d.players.map((p) => (p.player_id === id ? { ...p, ...patch } : p)) });
  }
  function uploading(value: boolean) {
    setUploads((n) => n + (value ? 1 : -1));
  }
  async function save(e: FormEvent) {
    e.preventDefault();
    if (uploads) return;
    setBusy(true);
    setError(undefined);
    const submitted = { ...d, attempted: true };
    draft.change(submitted);
    const { attempted, ...fields } = submitted;
    const body = { ...fields, players: fields.players.filter((p) => !emptyRow(p)) };
    void attempted;
    try {
      const result = onSubmit
        ? await onSubmit(body)
        : existing
          ? await api<TeamProfile>(`/teams/${existing.id}/profile`, { method: 'PUT', body: JSON.stringify(body) })
          : await post<TeamProfile>(
              '/teams',
              Object.fromEntries(Object.entries(body).filter(([key]) => key !== 'expected_revision')),
            );
      draft.clear();
      setSaved(true);
      onSaved(result);
    } catch (e) {
      setError(e);
      if (!(e instanceof ApiError) || (e.code !== 'network' && e.status < 500))
        draft.change({ ...submitted, attempted: false, request_id: crypto.randomUUID() });
    } finally {
      setBusy(false);
    }
  }
  const available = players.filter((p) => !p.archived && !d.players.some((row) => row.player_id === p.id));
  return (
    <>
      {!embedded && (
        <Link className="breadcrumb" to="/teams">
          Команды / {existing ? 'Карточка команды' : 'Новая команда'}
        </Link>
      )}
      <div className="page-head">
        <div>
          <h1>{existing ? existing.name : 'Создать команду'}</h1>
          <p className="muted">Карточка команды и постоянный состав</p>
        </div>
        <span className="team-player-count">
          <Users />
          Игроков: {d.players.filter((p) => p.name.trim()).length}
        </span>
      </div>
      {restored && draft.dirty && (
        <div className="draft-banner">
          Черновик восстановлен{' '}
          <button type="button" disabled={d.attempted || busy} onClick={draft.clear}>
            Отбросить черновик
          </button>
        </div>
      )}
      {draft.error && <div className="error">{draft.error}</div>}
      {d.attempted && !busy && (
        <div className="warning team-warning">
          Ответ на сохранение не получен. Повторите отправку: команда и игроки не будут созданы повторно.
        </div>
      )}
      {existing?.archived && (
        <div className="warning team-warning">
          Команда в архиве. Восстановите её в списке команд для редактирования.
        </div>
      )}
      <form onSubmit={save}>
        <fieldset disabled={locked} className="team-fieldset">
          <section className="surface team-details">
            <div>
              <ProfileImage
                prefix={imagePrefix}
                onBusyChange={uploading}
                label="Логотип команды"
                value={d.logo_id}
                onChange={(logo_id) => change({ ...d, logo_id })}
                disabled={locked}
              />
              <p className="muted image-hint">PNG, JPEG, WebP · до 5 МБ</p>
            </div>
            <div>
              <Field label="Название команды">
                <input
                  required
                  maxLength={200}
                  value={d.name}
                  onChange={(e) => change({ ...d, name: e.target.value })}
                />
              </Field>
              <Field label="Описание команды">
                <textarea
                  maxLength={4000}
                  rows={3}
                  value={d.description}
                  onChange={(e) => change({ ...d, description: e.target.value })}
                  placeholder="Город, история команды, достижения"
                />
              </Field>
            </div>
          </section>
          <section className="surface team-roster">
            <div className="panel-head">
              <div>
                <h2>Игроки команды</h2>
                <p className="muted">ФИО обязательно. Остальные данные можно заполнить позже.</p>
              </div>
              <div className="roster-actions">
                <button type="button" onClick={() => change({ ...d, players: [...d.players, blankPlayer()] })}>
                  <Plus />
                  Добавить игрока
                </button>
                {importSlot ??
                  (existing ? (
                    <RosterImportLaunch scope="team" targetId={existing.id} disabled={draft.dirty || locked} />
                  ) : (
                    <span className="muted small">Импорт из Excel — после первого сохранения команды</span>
                  ))}
              </div>
            </div>
            {!hidePlayerPicker && (
              <div className="existing-player-picker">
                <Field label="Игрок из справочника">
                  <select value={selected} onChange={(e) => setSelected(e.target.value)}>
                    <option value="">Выберите существующего игрока</option>
                    {available.map((p) => (
                      <option value={p.id} key={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </Field>
                <button
                  type="button"
                  disabled={!selected}
                  onClick={() => {
                    const p = available.find((p) => p.id === selected);
                    if (p) change({ ...d, players: [...d.players.filter((row) => !emptyRow(row)), rowFromPlayer(p)] });
                    setSelected('');
                  }}
                >
                  Добавить в команду
                </button>
              </div>
            )}
            {d.players.length ? (
              <div className="team-table-scroll" tabIndex={0} aria-label="Таблица игроков">
                <table className="team-player-table">
                  <thead>
                    <tr>
                      <th>Фото</th>
                      <th>ФИО</th>
                      <th>№</th>
                      <th>Амплуа</th>
                      <th>Дата рождения</th>
                      <th>Рост, см</th>
                      <th>Вес, кг</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {d.players.map((p, i) => (
                      <tr key={p.player_id} aria-label={`Игрок ${i + 1}`}>
                        <td>
                          <ProfileImage
                            prefix={imagePrefix}
                            onBusyChange={uploading}
                            label={`Фото игрока ${i + 1}`}
                            value={p.photo_id ?? null}
                            disabled={locked}
                            onChange={(photo_id) => updateRow(p.player_id, { photo_id })}
                          />
                        </td>
                        <td>
                          <input
                            aria-label={`ФИО игрока ${i + 1}`}
                            required={!emptyRow(p)}
                            maxLength={200}
                            value={p.name}
                            onChange={(e) => updateRow(p.player_id, { name: e.target.value })}
                          />
                        </td>
                        <td>
                          <input
                            aria-label={`Номер игрока ${i + 1}`}
                            maxLength={10}
                            value={p.shirt_number ?? ''}
                            onChange={(e) => updateRow(p.player_id, { shirt_number: e.target.value || null })}
                          />
                        </td>
                        <td>
                          <select
                            aria-label={`Амплуа игрока ${i + 1}`}
                            value={p.position ?? ''}
                            onChange={(e) =>
                              updateRow(p.player_id, {
                                position: (e.target.value as ProfilePlayer['position']) || null,
                              })
                            }
                          >
                            <option value="">Не указано</option>
                            {Object.entries(positions).map(([value, label]) => (
                              <option key={value} value={value}>
                                {label}
                              </option>
                            ))}
                          </select>
                        </td>
                        <td>
                          <input
                            aria-label={`Дата рождения игрока ${i + 1}`}
                            type="date"
                            value={p.birth_date ?? ''}
                            onChange={(e) => updateRow(p.player_id, { birth_date: e.target.value || null })}
                          />
                          {age(p.birth_date ?? null) !== null && <small>Возраст: {age(p.birth_date ?? null)}</small>}
                        </td>
                        <td>
                          <input
                            aria-label={`Рост игрока ${i + 1}`}
                            type="number"
                            min={50}
                            max={250}
                            step={1}
                            value={p.height_cm ?? ''}
                            onChange={(e) =>
                              updateRow(p.player_id, { height_cm: e.target.value ? Number(e.target.value) : null })
                            }
                          />
                        </td>
                        <td>
                          <input
                            aria-label={`Вес игрока ${i + 1}`}
                            type="number"
                            min={1}
                            max={300}
                            step="any"
                            value={p.weight_kg ?? ''}
                            onChange={(e) =>
                              updateRow(p.player_id, { weight_kg: e.target.value ? Number(e.target.value) : null })
                            }
                          />
                        </td>
                        <td>
                          <button
                            type="button"
                            className="quiet"
                            aria-label={`Убрать игрока ${i + 1} из команды`}
                            onClick={() =>
                              change({ ...d, players: d.players.filter((row) => row.player_id !== p.player_id) })
                            }
                          >
                            <Trash2 />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="empty">Добавьте игроков строками или выберите их из справочника.</div>
            )}
            <p className="team-table-hint">Прокрутите таблицу вправо, чтобы заполнить остальные поля.</p>
            <p className="muted roster-note">
              Фото, номер и амплуа помогут сопоставить игрока с видеозаписью. Заявки турниров и составы матчей
              используют эту же карточку игрока.
            </p>
          </section>
        </fieldset>
        <ErrorBox error={error} />
        {error instanceof ApiError && error.status === 409 && (
          <button
            type="button"
            onClick={() => {
              draft.clear();
              window.location.reload();
            }}
          >
            Отбросить ввод и обновить с сервера
          </button>
        )}
        <div className="team-save-bar">
          <button
            className="primary"
            disabled={busy || uploads > 0 || draft.corrupt || !!existing?.archived}
            type="submit"
          >
            {busy ? 'Сохраняем…' : d.attempted ? 'Повторить сохранение' : 'Сохранить'}
          </button>
          <span className="muted" role="status">
            {draft.dirty ? 'Изменения в черновике' : saved ? 'Команда сохранена' : null}
          </span>
        </div>
      </form>
    </>
  );
}
