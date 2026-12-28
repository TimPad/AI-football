import { useEffect, useRef, useState } from 'react';
import { useLocation, useParams } from 'react-router-dom';
import { api } from '../../api/client';
import type { PublicMatch } from '../../api/domain';
import { STATIC_SITE, snapshotInfo } from '../../api/static';
import { MatchHeader } from '../../components/match/MatchHeader';
import { SectionNavigation } from '../../components/match/SectionNavigation';
import { Loading } from '../../components/ui';
import { useDocumentTitle } from '../../components/useDocumentTitle';
import { useGlass } from '../../components/useGlass';
import { videoAliases, videoPortrait } from '../match-report/adapters';
import { BOARD_NOTE, boardGoals, boardScorers } from '../match-report/board';
import { STAT_GROUPS, type StatGroup } from '../match-report/facts';
import { MatchReport } from '../match-report/MatchReport';
import { goalScorers } from '../match-report/MatchTimeline';
import type { PlayerOrigin, ReportModel } from '../match-report/model';
import { publicBack } from '../navigation/publicContext';
import { isUuid, patchQuery, readMatchTab } from '../navigation/query';
import { useQueryPatch } from '../navigation/useQueryPatch';
import { resultNote } from '../protocol/PublicProtocolContent';
import { Broadcast } from './Broadcast';
import { MatchAside } from './MatchAside';
import { loadPublicSection, SECTION_SOURCES } from './matchLoader';
import { eventReplay, PublicReplays } from './PublicReplays';
import { VideoSummary } from './VideoSummary';

const SECTIONS = [
  { id: 'overview', label: 'Обзор' },
  { id: 'events', label: 'События' },
  { id: 'players', label: 'Составы' },
  { id: 'stats', label: 'Статистика' },
  { id: 'video', label: 'Видео' },
];
// Вкладка без содержимого не показывается: события — из опубликованного протокола, видео — из ссылки на трансляцию.
const hasSection = (match: PublicMatch, id: string) =>
  id === 'events'
    ? !!match.public_protocol_id
    : id === 'video'
      ? !!(match.broadcast_url || match.broadcast_embed_url)
      : true;
const ORIGINS: PlayerOrigin[] = ['protocol', 'cv', 'rating'];
type Sources = Pick<ReportModel, 'protocol' | 'cv' | 'ratings' | 'actions'> & {
  points: NonNullable<ReportModel['points']>;
  // Проверяем источник и ответа, и экрана при переключении между версиями.
  video?: boolean;
};
const EMPTY: Sources = {
  protocol: { status: 'loading' },
  cv: { status: 'loading' },
  ratings: { status: 'loading' },
  actions: { status: 'loading' },
  points: { status: 'loading' },
};

export function PublicMatchPage() {
  const { id = '' } = useParams();
  if (!isUuid(id))
    return (
      <div className="block-error" role="alert">
        Неверная ссылка на матч.
      </div>
    );
  return <MatchContent key={id} id={id} />;
}

function MatchContent({ id }: { id: string }) {
  const location = useLocation();
  const glass = useGlass();
  const href = location.pathname + location.search;
  const back = publicBack(location.state, href, ['team', 'tournament', 'calendar'], {
    href: '/',
    label: '← К календарю матчей',
  });
  const [params, update] = useQueryPatch();
  const [videoRoot, setVideoRoot] = useState<string>();
  const hasVideoStats = !!videoRoot;
  const video = hasVideoStats && params.get('source') !== 'reviewed';
  const [match, setMatch] = useState<PublicMatch>();
  const [error, setError] = useState<unknown>();
  const [tick, setTick] = useState(0);
  const requested = readMatchTab(params, 'public');
  const snapshotParam = isUuid(params.get('snapshot_id')) ? params.get('snapshot_id') : null;
  const playerId = isUuid(params.get('player_id')) ? params.get('player_id') : null;
  const origin = (ORIGINS as string[]).includes(params.get('origin') ?? '')
    ? (params.get('origin') as PlayerOrigin)
    : 'protocol';
  // Без выбора в URL группа определяется доступными источниками внутри отчёта.
  const group = (STAT_GROUPS.find((g) => g.id === params.get('group'))?.id ?? null) as StatGroup | null;
  const period = /^(all|[1-9][0-9]?)$/.test(params.get('period') ?? '') ? params.get('period')! : 'all';
  const tab = match && !hasSection(match, requested) ? 'overview' : requested;
  useDocumentTitle(match ? `${match.home_name} — ${match.away_name}` : null);
  // Командная сводка действий зависит от периода во вкладках статистики и составов; обзор — всегда весь матч.
  const actionsPeriod = tab === 'stats' || tab === 'players' ? period : 'all';
  const [sources, setSources] = useState<Sources>(EMPTY);
  const loadedKey = useRef('');
  const settled = useRef('');

  useEffect(() => {
    const controller = new AbortController();
    setError(undefined);
    if (STATIC_SITE) {
      snapshotInfo()
        .then((info) => {
          if (!controller.signal.aborted) setVideoRoot(info.video_matches?.includes(id) ? info.root : undefined);
        })
        .catch(() => {});
    }
    api<PublicMatch>(`/public/matches/${id}`, { signal: controller.signal })
      .then(setMatch)
      .catch((e) => {
        if (!controller.signal.aborted) setError(e);
      });
    return () => controller.abort();
  }, [id, tick]);

  // Ответ прежнего раздела/издания не подставляется: отмена + сверка ключа контекста.
  useEffect(() => {
    if (!match) return;
    const key = `${match.id}|${snapshotParam ?? ''}|${tick}|${video}`;
    if (loadedKey.current !== key) {
      loadedKey.current = key;
      setSources(EMPTY);
      settled.current = '';
    }
    const needed = SECTION_SOURCES[tab] ?? [];
    if (!needed.length) return;
    const controller = new AbortController();
    const requestedTab = settled.current === tab && needed.includes('actions') ? 'period' : tab;
    loadPublicSection(match, requestedTab, snapshotParam, controller.signal, actionsPeriod, video)
      .then((value) => {
        if (controller.signal.aborted || loadedKey.current !== key) return;
        settled.current = tab;
        setSources((current) => ({ ...current, ...value, video }));
      })
      .catch(() => {});
    return () => controller.abort();
  }, [match, tab, snapshotParam, tick, actionsPeriod, video]);

  const navigate = (patch: Record<string, string | null>, replace = false) => update(patch, { replace });
  if (!match) return <Loading error={error} retry={() => setTick((v) => v + 1)} />;
  const ratingsSnapshot = sources.ratings.status === 'ready' ? sources.ratings.value.snapshot_id : null;
  const model: ReportModel = {
    ...sources,
    portraitSrc:
      video && sources.video && playerId && sources.points.status === 'ready'
        ? videoPortrait(videoRoot, sources.points.value, playerId)
        : undefined,
    actions:
      sources.actions.status === 'ready' && sources.actions.value.period !== actionsPeriod
        ? { status: 'loading' }
        : sources.actions,
    context: {
      matchId: match.id,
      protocolPublicId: match.public_protocol_id,
      cvRunId: sources.cv.status === 'ready' ? sources.cv.value.run_id : null,
      ratingSnapshotId: snapshotParam ?? ratingsSnapshot,
      historicalRating: snapshotParam !== null,
      periodKey: actionsPeriod,
    },
  };
  const protocol = sources.protocol.status === 'ready' ? sources.protocol.value : null;
  const aliases = video && sources.points.status === 'ready' ? videoAliases(sources.points.value) : [];
  const note = protocol ? resultNote(protocol) : null;
  // Без голов в протоколе — минуты голов с табло трансляции, если итог табло совпал со счётом.
  const board = boardGoals(sources.cv.status === 'ready' ? sources.cv.value : null, protocol);
  return (
    <>
      <MatchHeader
        match={match}
        compact={tab === 'stats' || tab === 'players'}
        back={back}
        resultNote={note}
        scorers={protocol ? (board ? boardScorers(protocol, board) : goalScorers(protocol)) : null}
        scorersNote={board ? `Минуты голов — ${BOARD_NOTE}` : null}
      >
        <PublicReplays match={match} glass={glass} />
        <SectionNavigation
          label="Разделы матча"
          matchHeader
          items={SECTIONS.filter((s) => hasSection(match, s.id))}
          selected={tab}
          onSelect={(value) => navigate({ tab: value })}
          href={(value) => `?${patchQuery(params, { tab: value })}`}
        />
      </MatchHeader>
      {hasVideoStats && ['stats', 'players', 'overview'].includes(tab) && (
        <VideoSummary
          video={video}
          hasAliases={aliases.length > 0}
          onChange={(useVideo) =>
            navigate({
              source: useVideo ? null : 'reviewed',
              ...(!useVideo && aliases.some((a) => a.player_id === playerId) ? { player_id: null, origin: null } : {}),
            })
          }
        />
      )}
      <MatchReport
        match={match}
        renderReplay={(id) => eventReplay(match, id, (n) => navigate({ replay: String(n), eyes: null }, true))}
        model={model}
        section={tab}
        group={group}
        selection={playerId ? { playerId, origin } : null}
        onSelect={(s) =>
          navigate({
            player_id: s.playerId,
            origin: s.origin,
            snapshot_id: s.origin === 'rating' ? model.context.ratingSnapshotId : snapshotParam,
          })
        }
        onClose={() => navigate({ player_id: null, origin: null })}
        onPeriod={(key) => navigate({ period: key, ...(tab === 'stats' ? {} : { tab: 'players' }) }, true)}
        onGroup={(g) => navigate({ group: g }, true)}
        onRetry={() => setTick((v) => v + 1)}
        onCurrentEdition={() => navigate({ snapshot_id: null })}
        historyHref={(pid) =>
          `/watch/players/${pid}?${new URLSearchParams({
            tournament_id: match.tournament.id,
            match_id: match.id,
            ...(actionsPeriod !== 'all' ? { period: actionsPeriod } : {}),
            ...(hasVideoStats && !video ? { source: 'reviewed' } : {}),
            ...(model.context.ratingSnapshotId ? { snapshot_id: model.context.ratingSnapshotId } : {}),
          })}`
        }
        video={<Broadcast match={match} />}
        aside={<MatchAside match={match} />}
      />
    </>
  );
}
