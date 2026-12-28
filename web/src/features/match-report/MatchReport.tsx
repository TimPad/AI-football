import { CircleDot, Star } from 'lucide-react';
import { Fragment, type ReactNode, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import type { MatchRatingsView, PublicMatch, PublicProtocol } from '../../api/domain';
import { sections } from '../../api/domain';
import { PlayerInspector } from '../../components/match/PlayerInspector';
import { SourceStatus } from '../../components/match/SourceStatus';
import { ShotMap } from '../../components/pitch/ShotMap';
import { publicForward } from '../navigation/publicContext';
import { num, reason, roles } from '../ratings/types';
import { canAttachCurrentCv, mergeRoster, type RosterRow } from './adapters';
import { boardGoals } from './board';
import { formatFact, type StatGroup } from './facts';
import { matchFlow } from './flow';
import { MatchFlow } from './MatchFlow';
import { MatchStats, PeriodChips, periodOptions, playerName, topLines } from './MatchStats';
import { MatchTimeline } from './MatchTimeline';
import { breakdown, decimal, method, missingNotes, pointsIndex, ratingReadiness } from './matchPoints';
import type { PlayerSelection, ReportModel, Resource } from './model';
import { PlayerPasses } from './PassStats';
import { PlayerPortrait } from './PlayerPortrait';
import { PlayerTable } from './PlayerTable';
import { ActivityRadar, PlayerMap, PlayerProgression, RoleRadar } from './PlayerVisuals';
import { playerShots, videoTiles } from './playerCard';
import { ID_MOVEMENT_NOTE, isPreliminary, isVideoPreview, labels, matchPlayers, type PlayerStats } from './playerStats';
import { StatRow } from './StatBlocks';
import type { StatLine } from './stats';
import './report.css';

type RatingRow = MatchRatingsView['items'][number];
type Props = {
  match: PublicMatch;
  renderReplay?: (id: string) => ReactNode;
  model: ReportModel;
  section: string;
  group: StatGroup | null;
  selection: PlayerSelection | null;
  onSelect: (s: PlayerSelection) => void;
  onClose: () => void;
  onPeriod: (key: string) => void;
  onGroup: (g: StatGroup) => void;
  onRetry: () => void;
  onCurrentEdition: () => void;
  historyHref: (playerId: string) => string;
  video?: ReactNode;
  audience?: 'public' | 'cabinet';
  aside?: ReactNode;
  showAll?: boolean;
};

const ready = <T,>(r: Resource<T>) => (r.status === 'ready' ? r.value : null);
const SOURCE_LABEL = { protocol: 'Протокол', cv: 'Видео', rating: 'Оценка' } as const;

// Состояние блока: ошибка и отсутствие источника не скрывают остальные блоки.
function Block<T>({
  resource,
  absent,
  onRetry,
  children,
}: {
  resource: Resource<T>;
  absent: string;
  onRetry: () => void;
  children: (v: T) => ReactNode;
}) {
  if (resource.status === 'loading')
    return (
      <p className="muted" role="status">
        Загружаем…
      </p>
    );
  if (resource.status === 'absent') return <p className="muted">{absent}</p>;
  if (resource.status === 'error')
    return (
      <div className="block-error" role="alert">
        <span>{resource.message}</span>
        <button onClick={onRetry}>Повторить</button>
      </div>
    );
  return <>{children(resource.value)}</>;
}

function Readiness({ model }: { model: ReportModel }) {
  const p = model.protocol,
    c = model.cv,
    r = model.ratings;
  const text = (res: Resource<unknown>, ok: string, none: string) =>
    res.status === 'ready'
      ? ok
      : res.status === 'absent'
        ? none
        : res.status === 'error'
          ? 'Ошибка загрузки'
          : 'Загружаем…';
  return (
    <div className="readiness">
      <SourceStatus
        label="Протокол"
        detail={text(p, p.status === 'ready' ? `версия ${p.value.number}` : '', ' ещё не опубликован')}
      />
      <SourceStatus
        label="Видеоанализ"
        detail={text(
          c,
          c.status === 'ready'
            ? `${c.value.partial ? 'обработанный фрагмент' : 'весь матч'} · ${num(c.value.processed_s, 0)} с`
            : '',
          'ещё не опубликован',
        )}
      />
      <SourceStatus
        label="Оценки"
        detail={text(
          r,
          r.status === 'ready'
            ? `издание ${r.value.snapshot_id?.slice(0, 8)}${model.context.historicalRating ? ' · закреплено ссылкой' : ''}`
            : '',
          'ещё не опубликованы',
        )}
      />
    </div>
  );
}

// Для временного ID нет страницы истории. Все наблюдаемые действия доступны прямо в панели матча.
function VideoActions({ player }: { player: PlayerStats }) {
  const values = player.values;
  const keys = [
    'goals',
    'assists',
    'shots',
    'target',
    'passes',
    'accurate',
    'carries',
    'recoveries',
    'interceptions',
    'tackles',
    'pickups',
    'blocks',
    'losses',
    'saves',
  ] as const;
  const data = keys.filter((k) => values[k] != null);
  if (!data.length) return <p className="muted small">За этот период действий с таким ID не найдено.</p>;
  return (
    <section aria-label="Действия по видео">
      <h3>Действия по видео</h3>
      <div className="card-tiles">
        {data.map((k) => (
          <div className="card-tile" key={k}>
            <span className="muted small">{k === 'accurate' ? 'Точные пасы' : labels[k]}</span>
            <b className="num">{values[k]}</b>
          </div>
        ))}
      </div>
    </section>
  );
}

function Inspector({
  players,
  progressionFirst,
  onPeriod,
  row,
  origin,
  model,
  match,
  onSelect,
  onClose,
  onCurrentEdition,
  historyHref,
  audience,
}: {
  players: PlayerStats[];
  progressionFirst: boolean;
  onPeriod: (period: string) => void;
  row: RosterRow | null;
  origin: PlayerSelection['origin'];
  model: ReportModel;
  match: PublicMatch;
  onSelect: (s: PlayerSelection) => void;
  onClose: () => void;
  onCurrentEdition: () => void;
  historyHref: (id: string) => string;
  audience: 'public' | 'cabinet';
}) {
  const location = useLocation();
  if (!row)
    return (
      <PlayerInspector title="Игрок" onClose={onClose}>
        <p className="muted">Этого игрока нет в опубликованных данных матча.</p>
      </PlayerInspector>
    );
  const cv = ready(model.cv);
  const period = model.context.periodKey;
  const player = players.find((p) => p.row.playerId === row.playerId)!;
  const ratings = period === 'all' ? ready(model.ratings) : null;
  const points = period === 'all' && model.points ? ready(model.points) : null;
  const matchRating = points?.items.find((item) => item.player_id === row.playerId);
  const ratingStatus = points ? ratingReadiness(points) : null;
  const actions = ready(model.actions)?.period === period ? ready(model.actions) : null;
  const rows = ratings?.items.filter((r) => r.player_id === row.playerId) ?? [];
  const overall: RatingRow | undefined =
    ratings?.overall?.find((r) => r.player_id === row.playerId) ?? (rows.length === 1 ? rows[0] : undefined);
  const side = row.side === 'home' ? match.home_name : row.side === 'away' ? match.away_name : 'Команда не установлена';
  const hasMovement = !!(row.cv || row.videoAlias?.metrics || row.videoAlias?.period_metrics);
  const showMap = canAttachCurrentCv({ ...model.context, cvRunId: cv?.run_id ?? null }, origin) && hasMovement;

  const share = overall ? formatFact('pass_completion_pct', overall.facts) : null;
  const tiles = videoTiles(origin !== 'rating' ? player.metrics : null, !!row.videoAlias);
  const marks = player.marks;
  const { goals, assists, shots: shotTotal, target } = player.values;
  const shotData = shotTotal != null;
  const marked = goals != null || assists != null;
  const shots = playerShots(actions ?? null, row.playerId, row.name);
  return (
    <PlayerInspector title={row.name} onClose={onClose}>
      <p className="inspector-meta num">
        {audience === 'public' && model.portraitSrc && (
          <PlayerPortrait key={`${row.playerId}:${model.portraitSrc}`} src={model.portraitSrc} name={row.name} />
        )}
        <span>
          {row.shirtNumber ? `№ ${row.shirtNumber} · ` : ''}
          {side}
        </span>
        {row.videoAlias ? (
          <span className="small">Временный ID этого матча · имя не подтверждено</span>
        ) : (
          <Link
            className="history-link"
            to={historyHref(row.playerId)}
            state={
              audience === 'public'
                ? publicForward(location.state, 'match', location.pathname + location.search)
                : undefined
            }
          >
            {audience === 'public' ? 'Карточка игрока и история →' : 'История турнира →'}
          </Link>
        )}
      </p>
      {origin !== 'rating' && (
        <PeriodChips options={periodOptions(model)} value={period} onChange={onPeriod} label="Период игрока" />
      )}
      {rows.some((r) => r.role !== 'unknown') && (
        <p>Роль в матче: {rows.map((r) => roles[r.role as keyof typeof roles] ?? r.role).join(', ')}</p>
      )}
      {matchRating && (
        <section className="inspector-rating" aria-label="Рейтинг матча по действиям">
          <h3>
            {isPreliminary(points) ? 'Предварительный рейтинг матча' : 'Рейтинг матча'}
            {isVideoPreview(points) && ' по видео'}
          </h3>
          <div>
            <b className="rating-value num">{decimal(matchRating.rating)}</b>
          </div>
          {matchRating.parts.length > 0 && (
            <details>
              <summary>За что начислены баллы</summary>
              <ul className="reasons">
                {breakdown(matchRating).map((part) => (
                  <li key={part}>{part}</li>
                ))}
              </ul>
            </details>
          )}
        </section>
      )}
      {ratingStatus && <p className="muted">{ratingStatus}</p>}
      {progressionFirst && <PlayerProgression player={player} />}
      {row.videoAlias && model.actions.status === 'ready' && <VideoActions player={player} />}
      {overall && (origin === 'rating' || overall.display_rating != null) ? (
        <section className="inspector-rating">
          <div>
            <b className="rating-value num">
              {overall.display_rating == null ? 'Нет оценки' : overall.display_rating.toFixed(1)}
            </b>
            <span className="muted small">
              По амплуа{audience === 'cabinet' ? ` · издание ${ratings?.snapshot_id?.slice(0, 8)}` : ''}
            </span>
          </div>
          {model.context.historicalRating && (
            <p className="small">
              <span className="chip">Прежняя версия рейтинга</span>{' '}
              <button className="btn-link" onClick={onCurrentEdition}>
                Открыть текущее
              </button>
            </p>
          )}
          {share && overall.facts.pass_completion_pct?.value != null && (
            <p>
              <span className="muted">Точность передач</span>
              <br />
              <b className="num">{share.text}</b>
              {share.note && <span className="muted small"> · {share.note}</span>}
            </p>
          )}
          {overall.reasons.length > 0 && (
            <ul className="reasons">
              {overall.reasons.map((r, i) => (
                <li key={i}>{reason(r)}</li>
              ))}
            </ul>
          )}
          {typeof (overall.explanation as { text?: string } | undefined)?.text === 'string' && (
            <p>{(overall.explanation as { text: string }).text}</p>
          )}
        </section>
      ) : origin === 'rating' && ratings && !matchRating && !ratingStatus ? (
        <p className="muted">Оценки этого игрока нет.</p>
      ) : null}
      {origin === 'rating' ? (
        <div className="map-absent">
          <p>Для этой оценки карты нет</p>
          {hasMovement && (
            <button
              type="button"
              className="btn-link"
              onClick={() => onSelect({ playerId: row.playerId, origin: 'cv' })}
            >
              Открыть карту по видео
            </button>
          )}
        </div>
      ) : (
        <>
          {(showMap || player.position) && <PlayerMap key={row.playerId} player={player} cv={cv} actions={actions} />}
          {period !== 'all' && !player.metrics && hasMovement && !player.position && (
            <p className="muted small">Нет наблюдений игрока за этот тайм.</p>
          )}
          <ActivityRadar player={player} peers={players} />
        </>
      )}
      {overall?.components && <RoleRadar values={overall.components} />}
      {tiles && (
        <section aria-label="Физика по видео">
          <h3>Физика · видео</h3>
          {row.videoAlias && <p className="small muted">{ID_MOVEMENT_NOTE}</p>}
          <div className="card-tiles">
            {tiles.map((t) => (
              <div key={t.label} className="card-tile" title={t.hint}>
                <span className="muted small">{t.label}</span>
                <b className="num">{t.value}</b>
              </div>
            ))}
          </div>
        </section>
      )}
      {!row.videoAlias && (marked || marks || shotData) && (
        <div className="card-tiles" aria-label="Голы и удары">
          {marked && (
            <div className="card-tile">
              <span className="muted small">Голы · ассисты</span>
              <b className="num">
                {goals ?? '—'} · {assists ?? '—'}
              </b>
              {(player.fromVideo.goals || player.fromVideo.assists) && (
                <span className="muted small">
                  {goals != null && !player.fromVideo.goals
                    ? 'Ассисты по видео'
                    : assists != null && !player.fromVideo.assists
                      ? 'Голы по видео'
                      : 'По видео'}
                </span>
              )}
            </div>
          )}
          {marks && marks.yellow + marks.red > 0 && (
            <div className="card-tile">
              <span className="muted small">Карточки</span>
              <b className="num">
                {marks.yellow ? `жёлтых ${marks.yellow}` : ''}
                {marks.yellow && marks.red ? ' · ' : ''}
                {marks.red ? `удалений ${marks.red}` : ''}
              </b>
            </div>
          )}
          {shotData && (
            <div className="card-tile">
              <span className="muted small">Удары · в створ</span>
              <b className="num">
                {shotTotal} · {target ?? '—'}
              </b>
            </div>
          )}
        </div>
      )}
      {!progressionFirst && <PlayerProgression player={player} />}
      {actions && (
        <PlayerPasses
          stats={actions}
          playerId={row.playerId}
          homeName={match.home_name}
          awayName={match.away_name}
          name={playerName(model)}
        />
      )}
      {shots.length > 0 && actions?.pitch && (
        <section>
          <h3>Удары</h3>
          <ShotMap
            videoTime={actions.rows.some((r) => r.category === 'shots' && r.source === 'cv_auto')}
            shots={shots}
            lengthM={actions.pitch.length_m}
            widthM={actions.pitch.width_m}
            homeName={match.home_name}
            awayName={match.away_name}
          />
        </section>
      )}
    </PlayerInspector>
  );
}

// В обзоре — только строки, где что-то произошло: пара нулей или прочерков ничего не говорит.
const meaningful = (l: StatLine) => [l.home.value, l.away.value].some((v) => v != null && v !== 0);

// Рейтинг по шкале в стиле FotMob: ≥7 зелёный, ≥6 нейтральный, ниже — оранжевый.
export const ratingTone = (v: number | null | undefined) =>
  v == null ? 'none' : v >= 7 ? 'high' : v >= 6 ? 'mid' : 'low';

function Marks({ player }: { player: PlayerStats }) {
  const {
    marks,
    values: { goals, assists },
    fromVideo,
  } = player;
  if (!goals && !assists && !marks?.yellow && !marks?.red) return null;
  return (
    <span className="marks">
      {goals != null && goals > 0 && (
        <span className="mark goal" title={`Голы${fromVideo.goals ? ' по видео' : ''}: ${goals}`}>
          <CircleDot aria-hidden="true" />
          {goals > 1 && goals}
        </span>
      )}
      {assists != null && assists > 0 && (
        <span className="mark" title={`Голевые передачи${fromVideo.assists ? ' по видео' : ''}: ${assists}`}>
          А{assists > 1 && assists}
        </span>
      )}
      {marks?.yellow > 0 && <i className="ev-card yellow" title="Жёлтая карточка" />}
      {marks?.red > 0 && <i className="ev-card red" title="Удаление" />}
    </span>
  );
}

export function MatchReport({
  match,
  renderReplay,
  model,
  section,
  group: requestedGroup,
  selection,
  onSelect,
  onClose,
  onPeriod,
  onGroup,
  onRetry,
  onCurrentEdition,
  historyHref,
  video,
  audience = 'public',
  aside,
  showAll = false,
}: Props) {
  const points = model.points ? ready(model.points) : null;
  const roster = mergeRoster({
    points,
    protocol: ready(model.protocol),
    cv: ready(model.cv),
    ratings: ready(model.ratings),
    teams: { home: match.home_team_id, away: match.away_team_id },
  });
  const teamName = (r: { team_id?: string; side?: string | null }) =>
    r.team_id === match.home_team_id || r.side === 'home'
      ? match.home_name
      : r.team_id === match.away_team_id || r.side === 'away'
        ? match.away_name
        : '—';
  const selectedRow = selection ? (roster.find((r) => r.playerId === selection.playerId) ?? null) : null;
  const period = model.context.periodKey || 'all';
  const protocol = ready(model.protocol);
  // Рейтинг матча по действиям: значок у игрока, расшифровка — по нажатию.
  const pointsOf = pointsIndex(points);
  const [openPoints, setOpenPoints] = useState<string | null>(null);
  const ratings = ready(model.ratings);
  const actions = ready(model.actions);
  const players = matchPlayers(roster, period, protocol, actions, points);
  const leaders = (
    points?.items.length && !model.context.historicalRating
      ? points.items.flatMap((item) => {
          const row = roster.find((r) => r.playerId === item.player_id);
          return row
            ? [
                {
                  player_id: item.player_id,
                  display_name: row.name,
                  side: row.side,
                  display_rating: item.rating,
                  origin: row.sources[0],
                },
              ]
            : [];
        })
      : (ratings?.overall ?? ratings?.items ?? []).flatMap((r) =>
          r.display_rating == null ? [] : [{ ...r, display_rating: r.display_rating, origin: 'rating' as const }],
        )
  )
    .sort((a, b) => b.display_rating - a.display_rating)
    .filter((r, i, rows) => rows.findIndex((other) => other.player_id === r.player_id) === i)
    .slice(0, 3);
  const topPlayers = leaders.length > 0 && (
    <section className="report-block match-leaders">
      <h2>Лучшие игроки</h2>
      {points?.items.length && isPreliminary(points) && !model.context.historicalRating ? (
        <p className="muted small">Предварительные оценки матча{isVideoPreview(points) && ' по видео'}</p>
      ) : null}
      <ol className="leaders">
        {leaders.map((r) => (
          <li key={r.player_id}>
            <button className="link-button" onClick={() => onSelect({ playerId: r.player_id, origin: r.origin })}>
              {r.display_name}
            </button>
            <span className="muted">{teamName(r)}</span>
            <b className={`rating-chip num tone-${ratingTone(r.display_rating)}`}>{r.display_rating!.toFixed(1)}</b>
          </li>
        ))}
      </ol>
    </section>
  );
  const playersTable = (
    <section className="report-block player-statistics">
      <div className="block-head">
        <h2>{showAll ? 'Перемещения игроков' : 'Статистика игроков'}</h2>
        <span className="muted small">{period === 'all' ? 'Весь матч' : period + '-й тайм'}</span>
      </div>
      {[model.cv, model.ratings].map((r, i) =>
        r.status === 'error' ? (
          <div className="block-error" role="alert" key={i}>
            {r.message}
            <button type="button" onClick={onRetry}>
              Повторить
            </button>
          </div>
        ) : null,
      )}
      {model.cv.status === 'loading' ? (
        <p className="muted">Загружаем…</p>
      ) : (
        <PlayerTable
          players={players}
          requested={requestedGroup}
          ratings={ratings}
          actions={actions}
          teamName={teamName}
          selectedId={selection?.playerId ?? null}
          onSelect={onSelect}
          onGroup={onGroup}
          period={period}
          showAll={showAll}
          preliminary={isPreliminary(points)}
          pinned={model.context.historicalRating}
        />
      )}
    </section>
  );
  let body: ReactNode;
  if (section === 'events')
    body = (
      <section className="report-block">
        <h2>События</h2>
        <Block resource={model.protocol} absent="Протокол ещё не опубликован." onRetry={onRetry}>
          {(p) => (
            <>
              <MatchTimeline value={p} renderReplay={renderReplay} board={boardGoals(ready(model.cv), p)} />
              {p.protocol.public_notes && <p className="public-note">{p.protocol.public_notes}</p>}
              <p className="muted small">
                Подтверждённый протокол · версия {p.number}.
                {p.projection.incomplete_sections.length > 0 &&
                  ` Заполнено не полностью: ${p.projection.incomplete_sections
                    .map((s) => sections[s as keyof typeof sections] ?? s)
                    .join(', ')
                    .toLowerCase()}.`}
                {match.public_protocol_id && (
                  <>
                    {' '}
                    <Link to={`/protocols/${match.public_protocol_id}`}>Полный протокол →</Link>
                  </>
                )}
              </p>
            </>
          )}
        </Block>
      </section>
    );
  else if (section === 'players')
    body = (
      <section className="report-block">
        <div className="block-head">
          <h2>Составы</h2>
          <PeriodChips options={periodOptions(model)} value={period} onChange={onPeriod} />
        </div>
        {model.protocol.status !== 'ready' && (
          <p className="muted">Официальный состав ещё не опубликован — показаны игроки из видеоанализа и оценок.</p>
        )}
        {roster.length ? (
          <div className="roster-columns">
            {(['home', 'away'] as const).map((side) => (
              <div key={side}>
                <h3 className="team-title">
                  <span className={`side-dot ${side}`} />
                  {side === 'home' ? match.home_name : match.away_name}
                </h3>
                <ul className="roster-list">
                  {players
                    .filter((player) => player.row.side === side)
                    .map((player) => {
                      const r = player.row;
                      const item =
                        period !== 'all' ||
                        (r.rating?.display_rating != null && points?.model_version !== 'match-points-v2')
                          ? undefined
                          : pointsOf[r.playerId];
                      const best = !!item && points?.best_player_id === r.playerId;
                      return (
                        <Fragment key={r.playerId}>
                          <li aria-selected={selection?.playerId === r.playerId}>
                            <span className="num shirt">{r.shirtNumber ?? '—'}</span>
                            <button
                              className="link-button"
                              onClick={() => onSelect({ playerId: r.playerId, origin: r.sources[0] })}
                            >
                              {r.name}
                            </button>
                            <Marks player={player} />
                            {audience === 'cabinet' && (
                              <span className="sources">
                                {r.sources.map((s) => (
                                  <span key={s} className="chip">
                                    {SOURCE_LABEL[s]}
                                  </span>
                                ))}
                              </span>
                            )}
                            {period === 'all' && r.rating?.display_rating != null && !item && (
                              <button
                                className={`rating-chip num tone-${ratingTone(r.rating.display_rating)}`}
                                onClick={() => onSelect({ playerId: r.playerId, origin: 'rating' })}
                                aria-label={`Оценка ${r.name}`}
                              >
                                {r.rating.display_rating?.toFixed(1) ?? '—'}
                              </button>
                            )}
                            {item && (
                              <button
                                type="button"
                                className={`rating-chip num tone-${ratingTone(item.rating)}${best ? ' best' : ''}`}
                                aria-expanded={openPoints === r.playerId}
                                aria-label={`Рейтинг матча ${r.name}: ${decimal(item.rating)}${best ? ', лучший игрок матча' : ''}`}
                                onClick={() => setOpenPoints((v) => (v === r.playerId ? null : r.playerId))}
                              >
                                {best && <Star aria-hidden="true" />}
                                {decimal(item.rating)}
                              </button>
                            )}
                          </li>
                          {item && openPoints === r.playerId && (
                            <li className="points-breakdown">
                              {[`База ${decimal(points!.policy.base)}`, ...breakdown(item)].join(' · ')} →{' '}
                              {decimal(item.rating)}
                              {item.goalkeeper ? ' · вратарь' : ''}
                            </li>
                          )}
                        </Fragment>
                      );
                    })}
                </ul>
              </div>
            ))}
          </div>
        ) : (
          <p className="muted">Опубликованных данных об игроках пока нет.</p>
        )}
        {period === 'all' && points && (
          <div className="points-note">
            <p className="muted small">
              <strong>{isVideoPreview(points) ? 'Предварительный рейтинг матча по видео' : 'Рейтинг матча'}</strong> —{' '}
              {method(points)}
            </p>
            {missingNotes(points, (s) => (s === 'home' ? match.home_name : match.away_name)).map((note) => (
              <p key={note} className="muted small">
                {note}
              </p>
            ))}
          </div>
        )}
      </section>
    );
  else if (section === 'stats')
    body = (
      <MatchStats
        match={match}
        model={model}
        period={period}
        onPeriod={onPeriod}
        players={playersTable}
        showAll={showAll}
        onOpenPlayer={(playerId) => onSelect({ playerId, origin: 'cv' })}
      />
    );
  else if (section === 'video') body = video;
  else
    body = (
      <>
        {audience === 'cabinet' && (
          <section className="report-block">
            <h2>Готовность данных</h2>
            <Readiness model={model} />
          </section>
        )}
        {topPlayers}
        {model.protocol.status !== 'absent' && (
          <section className="report-block">
            <h2>Ключевые события</h2>
            <Block resource={model.protocol} absent="" onRetry={onRetry}>
              {(p) => (
                <MatchTimeline value={p} keyOnly renderReplay={renderReplay} board={boardGoals(ready(model.cv), p)} />
              )}
            </Block>
          </section>
        )}
        {(() => {
          const minutes = matchFlow(ready(model.cv), ready(model.actions), protocol);
          return (
            minutes.length > 0 && (
              <section className="report-block">
                <h2>Ход матча</h2>
                <MatchFlow
                  minutes={minutes}
                  homeName={match.home_name}
                  awayName={match.away_name}
                  goalsFrom={boardGoals(ready(model.cv), protocol) ? 'board' : 'protocol'}
                />
              </section>
            )
          );
        })()}
        {(() => {
          const top = topLines(protocol, ready(model.actions), ready(model.cv), 'all').filter(meaningful);
          return (
            top.length > 0 && (
              <section className="report-block">
                <div className="block-head">
                  <h2>Главное</h2>
                  {ready(model.cv)?.partial && (
                    <span className="muted small">видеоанализ — по обработанному фрагменту</span>
                  )}
                </div>
                <div className="stat-list">
                  {top.map((l) => (
                    <StatRow key={l.key} line={l} />
                  ))}
                </div>
              </section>
            )
          );
        })()}
        {model.cv.status === 'error' && (
          <section className="report-block">
            <Block resource={model.cv} absent="" onRetry={onRetry}>
              {() => null}
            </Block>
          </section>
        )}
        {(match.broadcast_url || match.broadcast_embed_url) && video}
      </>
    );
  const inspector = selection && (
    <Inspector
      players={players}
      progressionFirst={section === 'stats' && requestedGroup === 'progression'}
      onPeriod={onPeriod}
      row={selectedRow}
      origin={selection.origin}
      model={model}
      match={match}
      onSelect={onSelect}
      onClose={onClose}
      onCurrentEdition={onCurrentEdition}
      historyHref={historyHref}
      audience={audience}
    />
  );
  return (
    <div className={`match-report${selection || aside ? ' with-aside' : ''}`}>
      <div className="report-main">{body}</div>
      {(inspector || aside) && (
        <aside className="report-aside">
          {inspector || (
            <>
              {section === 'stats' && period === 'all' && topPlayers}
              {aside}
            </>
          )}
        </aside>
      )}
    </div>
  );
}
