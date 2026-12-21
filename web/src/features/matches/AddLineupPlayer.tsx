import { useState } from 'react';
import './lineup-add.css';
import { api } from '../../api/client';
import type { DraftCommand, Match, Roster } from '../../api/domain';
import { ErrorBox, Loading } from '../../components/ui';

type Side = 'home' | 'away';
type Props = { match: Match; side: Side; dispatch: (command: DraftCommand) => Promise<unknown>; disabled?: boolean };

export function AddLineupPlayer({ match, side, dispatch, disabled }: Props) {
  const [roster, setRoster] = useState<Roster>();
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const entry = side === 'home' ? match.home_entry_id : match.away_entry_id;
  const limit = (match.regulation_override ?? match.regulation.rules).match_roster_limit;
  const full = match.lineup.filter((p) => p.side === side).length >= limit;
  const existing = new Set(match.lineup.map((p) => p.player_id));
  const available =
    roster?.id === entry
      ? roster.players.filter((p) => p.active && !p.player.archived && !existing.has(p.player_id))
      : undefined;
  async function load() {
    setError(undefined);
    setBusy(true);
    try {
      setRoster(await api<Roster>(`/entries/${entry}/players`));
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }
  async function include(id: string) {
    setError(undefined);
    setBusy(true);
    try {
      const players = match.lineup.map(({ entry_player_id, side }) => ({ entry_player_id, side }));
      await dispatch({ kind: 'set_lineup', payload: { players: [...players, { entry_player_id: id, side }] } });
      setRoster(undefined);
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }
  if (!match.protocol.draft) return null;
  return (
    <div className="lineup-add">
      {full ? (
        <small>В составе уже {limit} игроков. Чтобы заменить игрока, откройте «Состав».</small>
      ) : (
        <>
          <div className="row">
            <button type="button" disabled={busy || disabled} onClick={load}>
              {available ? 'Обновить заявку' : 'Добавить игрока из заявки'}
            </button>
            {available && (
              <button type="button" disabled={busy} onClick={() => setRoster(undefined)}>
                Свернуть
              </button>
            )}
          </div>
          {busy && !available && <Loading error={undefined} />}
          {available?.length === 0 && <small>Все доступные игроки команды уже в составе.</small>}
          {!!available?.length && (
            <>
              <small className="muted">
                Добавление сразу меняет состав матча. Если видео уже обработано, для подтверждения аналитики с новым
                составом потребуется новое задание.
              </small>
              <div className="lineup-add-options">
                {available.map((p) => (
                  <button type="button" key={p.id} disabled={disabled || busy} onClick={() => include(p.id)}>
                    Добавить №{p.shirt_number ?? '—'} · {p.player.name}
                  </button>
                ))}
              </div>
            </>
          )}
        </>
      )}
      <ErrorBox error={error} />
    </div>
  );
}
