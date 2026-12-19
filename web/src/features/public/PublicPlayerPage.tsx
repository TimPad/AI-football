import { useState } from 'react';
import { Link, useLocation, useParams } from 'react-router-dom';
import { ApiError, api } from '../../api/client';
import type { components } from '../../api/types';
import { Empty, Loading, useLoad } from '../../components/ui';
import { useDocumentTitle } from '../../components/useDocumentTitle';
import { publicBack } from '../navigation/publicContext';
import { isUuid } from '../navigation/query';
import { useQueryPatch } from '../navigation/useQueryPatch';
import { PlayerRatingHistory } from '../ratings/PlayerRatingHistory';
import { PlayerAppearance } from './PlayerAppearance';
import './profiles.css';

type Profile = components['schemas']['PublicPlayerProfile'];
type Appearance = Profile['appearances']['items'][number];
const plural = (n: number, forms: [string, string, string]) =>
  forms[n % 10 === 1 && n % 100 !== 11 ? 0 : n % 10 >= 2 && n % 10 <= 4 && (n % 100 < 10 || n % 100 >= 20) ? 1 : 2];
// Строка матча игрока как у FotMob: дата, соперник, счёт с исходом и вклад игрока; имя не повторяется.
function AppearanceRow({ a, href, state }: { a: Appearance; href: string; state: unknown }) {
  const known = a.goals_for != null && a.goals_against != null;
  const result = !known
    ? ''
    : a.goals_for! > a.goals_against!
      ? 'win'
      : a.goals_for! < a.goals_against!
        ? 'loss'
        : 'draw';
  const date = new Intl.DateTimeFormat('ru-RU', {
    timeZone: a.timezone,
    day: 'numeric',
    month: 'short',
    year: 'numeric',
  }).format(new Date(a.scheduled_at));
  const own = [
    a.goals ? `${a.goals} ${plural(a.goals, ['гол', 'гола', 'голов'])}` : null,
    a.assists ? `${a.assists} ${plural(a.assists, ['передача', 'передачи', 'передач'])}` : null,
  ]
    .filter(Boolean)
    .join(' · ');
  return (
    <li>
      <Link
        className="player-match"
        to={href}
        state={state}
        aria-label={`Открыть матч против ${a.opponent_name}, ${date}`}
      >
        <span className="player-match-date">{date}</span>
        <span className="player-match-opponent">
          <b>
            {a.side === 'home' ? 'против' : 'в гостях у'} {a.opponent_name}
          </b>
          <small>
            {a.tournament_name}
            {a.shirt_number ? ` · № ${a.shirt_number}` : ''}
          </small>
        </span>
        <span
          className={`player-match-score ${result}`}
          aria-label={known ? `Счёт ${a.goals_for} : ${a.goals_against}` : 'Счёт не опубликован'}
        >
          {known ? `${a.goals_for} : ${a.goals_against}` : '— : —'}
        </span>
        {own && <span className="player-match-own">{own}</span>}
      </Link>
    </li>
  );
}
export function PublicPlayerPage() {
  const { id = '' } = useParams();
  if (!isUuid(id))
    return (
      <p className="block-error" role="alert">
        Неверная ссылка на игрока.
      </p>
    );
  return <PlayerContent key={id} id={id} />;
}
function PlayerContent({ id }: { id: string }) {
  const location = useLocation();
  const [params, update] = useQueryPatch();
  const [ratingName, setRatingName] = useState<string | null>(null);
  const tid = isUuid(params.get('tournament_id')) ? params.get('tournament_id')! : '';
  const snapshot = isUuid(params.get('snapshot_id')) ? params.get('snapshot_id')! : '';
  const offset = Math.max(0, Math.floor(Number(params.get('appearances_offset')) || 0));
  const teamsOffset = Math.max(0, Math.floor(Number(params.get('teams_offset')) || 0));
  const state = useLoad(
    () =>
      api<Profile>(
        `/public/players/${id}?limit=50&offset=${offset}&teams_offset=${teamsOffset}${tid ? `&tournament_id=${tid}` : ''}`,
      ),
    `${id}:${tid}:${offset}:${teamsOffset}`,
  );
  const back = publicBack(
    location.state,
    location.pathname + location.search,
    ['match', 'team', 'tournament', 'calendar'],
    { href: tid ? `/watch/tournaments/${tid}` : '/watch/tournaments', label: '← К турнирам' },
  );
  useDocumentTitle(state.data?.display_name ?? ratingName);
  return (
    <div className="player-history-page">
      <Link className="breadcrumb" to={back.href} state={back.state}>
        {back.label}
      </Link>
      <header className="public-player-header">
        {state.data?.shirt_number && (
          <span aria-hidden="true" className="profile-number">
            {state.data.shirt_number}
          </span>
        )}
        <div>
          <h1>{state.data?.display_name ?? ratingName ?? 'Игрок'}</h1>
          {state.data && (state.data.shirt_number || state.data.team_name) && (
            <p className="muted player-subtitle">
              {[state.data.shirt_number ? `№ ${state.data.shirt_number}` : null, state.data.team_name]
                .filter(Boolean)
                .join(' · ')}
            </p>
          )}
        </div>
        {state.data && (
          <div className="profile-appearances-count">
            <b>{state.data.appearances.total}</b> {plural(state.data.appearances.total, ['матч', 'матча', 'матчей'])} в
            составе
          </div>
        )}
      </header>
      {!state.data ? (
        state.error instanceof ApiError && state.error.status === 404 ? (
          <section className="surface">
            <Empty>В этом контексте нет опубликованного состава. Доступные издания оценок можно посмотреть ниже.</Empty>
          </section>
        ) : (
          <Loading error={state.error} retry={state.reload} />
        )
      ) : (
        <>
          <PlayerAppearance
            playerId={id}
            matches={state.data.appearances.items}
            selectedId={params.get('match_id')}
            selectedPeriod={/^[1-9][0-9]?$/.test(params.get('period') ?? '') ? params.get('period')! : 'all'}
            reviewed={params.get('source') === 'reviewed'}
            onPatch={(patch) => update(patch, { replace: true })}
          />
          <div className="player-profile-details">
            <section className="surface">
              <h2>Матчи</h2>
              <ul className="public-profile-appearances">
                {state.data.appearances.items.map((a) => (
                  <AppearanceRow
                    key={a.match_id}
                    a={a}
                    state={back.state}
                    href={`/watch/matches/${a.match_id}?tab=players&player_id=${id}&origin=protocol`}
                  />
                ))}
              </ul>
              {state.data.appearances.total > 50 && (
                <div className="pager">
                  <button
                    disabled={!offset}
                    onClick={() => update({ appearances_offset: offset > 50 ? String(offset - 50) : null })}
                  >
                    Предыдущие матчи
                  </button>
                  <span>
                    {offset + 1}–{Math.min(offset + 50, state.data.appearances.total)} из {state.data.appearances.total}
                  </span>
                  <button
                    disabled={offset + 50 >= state.data.appearances.total}
                    onClick={() => update({ appearances_offset: String(offset + 50) })}
                  >
                    Следующие матчи
                  </button>
                </div>
              )}
            </section>
            <section className="surface">
              <h2>Команды и турниры</h2>
              <ul className="public-profile-roster">
                {state.data.teams.items.map((t) => (
                  <li key={`${t.tournament_id}:${t.team_id}`}>
                    <Link state={back.state} to={`/watch/tournaments/${t.tournament_id}/teams/${t.team_id}`}>
                      {t.team_name}
                    </Link>
                    <Link className="muted" state={back.state} to={`/watch/tournaments/${t.tournament_id}`}>
                      {t.tournament_name}
                    </Link>
                  </li>
                ))}
              </ul>
              {state.data.teams.total > 100 && (
                <div className="pager">
                  <button
                    disabled={!teamsOffset}
                    onClick={() => update({ teams_offset: teamsOffset > 100 ? String(teamsOffset - 100) : null })}
                  >
                    Предыдущие команды
                  </button>
                  <button
                    disabled={teamsOffset + 100 >= state.data.teams.total}
                    onClick={() => update({ teams_offset: String(teamsOffset + 100) })}
                  >
                    Следующие команды
                  </button>
                </div>
              )}
            </section>
          </div>
        </>
      )}
      <PlayerRatingHistory
        key={`${id}:${tid}:${snapshot}`}
        playerId={id}
        publicView
        tournamentIds={state.data?.teams.items.map((t) => t.tournament_id)}
        initialTournament={tid}
        initialSnapshot={snapshot}
        onName={setRatingName}
        onContext={(t, s) => {
          if (t !== tid || s !== snapshot)
            update(
              {
                tournament_id: t || null,
                snapshot_id: s || null,
                ...(t !== tid
                  ? { appearances_offset: null, teams_offset: null, ...(tid ? { match_id: null, period: null } : {}) }
                  : {}),
              },
              { replace: true },
            );
        }}
      />
    </div>
  );
}
