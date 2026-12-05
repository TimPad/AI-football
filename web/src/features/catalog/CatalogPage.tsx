import { Archive, Pencil, Plus, RotateCcw } from 'lucide-react';
import { type FormEvent, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { all, api, post } from '../../api/client';
import type { Named, Player, Team } from '../../api/domain';
import { ListSearch, matchesSearch } from '../../components/ListSearch';
import { Empty, ErrorBox, Field, Loading, Modal, useLoad } from '../../components/ui';
import { useDocumentTitle } from '../../components/useDocumentTitle';
import { imageUrl } from './ProfileImage';
import { age, positions } from './TeamEditor';
export function CatalogPage({ kind }: { kind: 'teams' | 'players' }) {
  useDocumentTitle(kind === 'teams' ? 'Команды' : 'Игроки');
  const navigate = useNavigate();
  const state = useLoad(() => all<Team | Player>(`/${kind}`), kind);
  const [editing, setEditing] = useState<Named | null | undefined>();
  const [archive, setArchive] = useState(false);
  const [search, setSearch] = useState('');
  const filtered = (state.data ?? []).filter((item) => item.archived === archive && matchesSearch(item, search));
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  async function save(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setBusy(true);
    setError(undefined);
    try {
      const name = new FormData(e.currentTarget).get('name');
      if (editing) await api(`/${kind}/${editing.id}`, { method: 'PATCH', body: JSON.stringify({ name }) });
      else await post(`/${kind}`, { name });
      setEditing(undefined);
      state.reload();
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }
  async function toggle(row: Named) {
    setError(undefined);
    try {
      await api(`/${kind}/${row.id}`, { method: 'PATCH', body: JSON.stringify({ archived: !row.archived }) });
      state.reload();
    } catch (e) {
      setError(e);
    }
  }
  return (
    <>
      <div className="page-head">
        <div>
          <h1>{kind === 'teams' ? 'Команды' : 'Игроки'}</h1>
          <p className="muted">Общий справочник для всех турниров</p>
        </div>
        <button
          type="button"
          className="primary"
          onClick={() => {
            setError(undefined);
            if (kind === 'teams') navigate('/teams/new');
            else setEditing(null);
          }}
        >
          <Plus />
          {kind === 'teams' ? 'Создать команду' : 'Добавить игрока'}
        </button>
      </div>
      <div className="list-tools">
        <div className="tabs">
          <button
            type="button"
            aria-pressed={!archive}
            className={!archive ? 'active' : ''}
            onClick={() => setArchive(false)}
          >
            Действующие
          </button>
          <button
            type="button"
            aria-pressed={archive}
            className={archive ? 'active' : ''}
            onClick={() => setArchive(true)}
          >
            Архив
          </button>
        </div>
        <ListSearch label={kind === 'teams' ? 'Найти команду' : 'Найти игрока'} value={search} onChange={setSearch} />
      </div>
      <ErrorBox error={error} />
      <section className="surface catalog-results">
        {!state.data ? (
          <Loading error={state.error} retry={state.reload} />
        ) : !filtered.length ? (
          <Empty>{search.trim() ? 'Совпадений нет' : 'Записей пока нет.'}</Empty>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Имя / название</th>
                <th>Действия</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((r) => (
                <tr key={r.id}>
                  <td className="strong">
                    {kind === 'teams' ? (
                      <Link className="catalog-person" to={`/teams/${r.id}`}>
                        {'logo_id' in r && r.logo_id && <img src={imageUrl(r.logo_id)} alt="" />}
                        <span>
                          {r.name}
                          {'description' in r && r.description && <small>{r.description}</small>}
                        </span>
                      </Link>
                    ) : (
                      <span className="catalog-person">
                        {'photo_id' in r && r.photo_id && <img src={imageUrl(r.photo_id)} alt="" />}
                        <span>
                          <Link title="История матчей и оценки по турнирам" to={`/players/${r.id}/analysis`}>
                            {r.name}
                          </Link>
                          {'position' in r && (
                            <small>
                              {r.position ? positions[r.position] : ''}
                              {r.birth_date ? ` · Возраст: ${age(r.birth_date)}` : ''}
                            </small>
                          )}
                        </span>
                      </span>
                    )}
                  </td>
                  <td>
                    <div className="row actions">
                      <button
                        aria-label={`Редактировать ${r.name}`}
                        onClick={() => {
                          setError(undefined);
                          if (kind === 'teams') navigate(`/teams/${r.id}`);
                          else setEditing(r);
                        }}
                      >
                        <Pencil />
                      </button>
                      <button
                        aria-label={`${r.archived ? 'Восстановить' : 'Архивировать'} ${r.name}`}
                        onClick={() => toggle(r)}
                      >
                        {r.archived ? <RotateCcw /> : <Archive />}
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
      {editing !== undefined && (
        <Modal title={editing ? 'Редактировать запись' : 'Новая запись'} onClose={() => setEditing(undefined)}>
          <form onSubmit={save}>
            <Field label={kind === 'teams' ? 'Название команды' : 'Имя игрока'}>
              <input name="name" required autoFocus defaultValue={editing?.name} maxLength={200} />
            </Field>
            <ErrorBox error={error} />
            <button disabled={busy} className="primary">
              Сохранить
            </button>
          </form>
        </Modal>
      )}
    </>
  );
}
