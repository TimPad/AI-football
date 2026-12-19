import { ArrowLeft, ChevronDown, CircleAlert, History } from 'lucide-react';
import { type ReactNode, useEffect, useState } from 'react';
import { Link, useLocation, useParams } from 'react-router-dom';
import { api } from '../../api/client';
import type { AnalysisRun, Match, Tournament } from '../../api/domain';
import { statuses } from '../../api/domain';
import { SectionNavigation } from '../../components/match/SectionNavigation';
import { Loading, useLoad } from '../../components/ui';
import { useDocumentTitle } from '../../components/useDocumentTitle';
import { ReviewWorkspace } from '../analysis/ReviewWorkspace';
import { useAuth } from '../auth/Auth';
import { analysisQueueReturn, isUuid, readMatchTab, scheduleReturn } from '../navigation/query';
import { TournamentRail, useCabinetRail } from '../navigation/rail';
import { useQueryPatch } from '../navigation/useQueryPatch';
import { ProtocolEditor } from '../protocol/ProtocolEditor';
import { HistoryPanel } from '../protocol/ProtocolPanels';
import {
  ProtocolSession,
  SessionChrome,
  useOptionalProtocolSession,
  useProtocolSession,
  useSessionDispatch,
} from '../protocol/ProtocolSession';
import { MatchPublication } from '../publication/MatchPublication';
import { ActionReview } from '../ratings/ActionReview';
import { ParticipationEditor } from '../ratings/ParticipationEditor';
import { PassReview } from '../ratings/PassReview';
import { VideoTagging } from '../ratings/VideoTagging';
import { MatchOverview } from './MatchOverview';
import { Lineups, MatchInfo } from './MatchPage';
import { MatchReportTab } from './MatchReportTab';
import { dateTime } from './timezone';
import './workspace.css';

const TASKS = [
  { id: 'protocol', label: 'Протокол' },
  { id: 'review', label: 'Видео и статистика' },
];
const TOOLS = [
  { id: 'overview', label: 'Готовность матча' },
  { id: 'participation', label: 'Участие' },
  { id: 'actions', label: 'Действия' },
  { id: 'report', label: 'Предпросмотр' },
  { id: 'publication', label: 'Публикация и версии' },
];
const ANALYTICS_ONLY = new Set(['participation', 'actions']);
// Редактирующие задачи делят один экземпляр очереди протокола.
const EDITING = new Set(['protocol', 'lineup', 'info', 'history']);

export function MatchWorkspacePage() {
  const { id = '' } = useParams();
  if (!isUuid(id))
    return (
      <div className="block-error" role="alert">
        Неверная ссылка на матч.
      </div>
    );
  return <MatchWorkspace key={id} matchId={id} />;
}

export function MatchWorkspace({ matchId }: { matchId: string }) {
  const location = useLocation();
  const { session } = useAuth();
  const analytics = Boolean(session?.can_manage_analytics);
  const [params, update] = useQueryPatch();
  const requested = params.has('tab') ? readMatchTab(params, 'private') : 'protocol';
  const tab = ANALYTICS_ONLY.has(requested) && !analytics ? 'protocol' : requested;
  useEffect(() => {
    if (params.get('tab') && params.get('tab') !== tab && params.get('tab') !== 'overview')
      update({ tab }, { replace: true });
  }, [params.get('tab'), tab]);
  const [tick, setTick] = useState(0);
  const [openedFor, setOpenedFor] = useState<string>();
  const toolsOpen = openedFor === location.key;
  const runParam = params.get('run_id');
  const editRun = isUuid(runParam) ? (runParam ?? undefined) : undefined;
  // Шапка перечитывается при смене задачи: правки протокола видны без общей очереди.
  const match = useLoad(() => api<Match>(`/matches/${matchId}`), `${matchId}:${tab}:${tick}`);
  const tid = match.data?.tournament_id ?? '';
  const queueBack = analytics && tid ? analysisQueueReturn(location.state?.analysisReturn, tid) : null;
  const tournament = useLoad(async () => (tid ? api<Tournament>(`/tournaments/${tid}`) : undefined), tid);
  useCabinetRail(
    tournament.data ? (
      <TournamentRail
        id={tournament.data.id}
        name={tournament.data.name}
        active={queueBack ? 'analysis' : 'matches'}
        analytics={analytics}
      />
    ) : null,
    [tournament.data?.id, tournament.data?.name, analytics, queueBack],
  );
  const m = match.data;
  useDocumentTitle(m ? `${m.home.team.name} — ${m.away.team.name}` : null);
  if (!m) return <Loading error={match.error} retry={match.reload} />;
  const tz = tournament.data?.timezone ?? 'Europe/Moscow';
  const selectedTool = TOOLS.find(({ id }) => id === tab);
  const report = (run?: AnalysisRun) => (
    <MatchReportTab match={m} tournament={tournament.data ?? null} analytics={analytics} run={run} />
  );
  const page = (
    <div className="match-workspace">
      <header className="cabinet-match-head">
        <Link
          className="icon-button back"
          to={queueBack ?? scheduleReturn(location.state?.scheduleReturn, m.tournament_id)}
          aria-label={queueBack ? 'К очереди аналитики' : 'К матчам турнира'}
        >
          <ArrowLeft />
        </Link>
        <div className="title">
          <h1>
            {m.home.team.name} — {m.away.team.name} <HeaderStatus status={m.status} />
          </h1>
          <p className="muted num">
            {dateTime(m.scheduled_at, tz)} · {m.hall_snapshot?.name || m.venue_label || 'Место не указано'}
          </p>
        </div>
        <div className="cabinet-head-side">
          <HeaderScore score={m.projection.effective_score} />
          <a
            className="history-link"
            href="?tab=history"
            aria-current={tab === 'history' ? 'page' : undefined}
            onClick={(e) => {
              if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
              e.preventDefault();
              update({ tab: 'history' });
            }}
          >
            <History aria-hidden="true" />
            История изменений
          </a>
        </div>
      </header>
      <div className="match-switch">
        <SectionNavigation
          label="Задачи матча"
          items={TASKS}
          selected={tab}
          onSelect={(value) => update({ tab: value })}
        />
        <nav className="match-setup" aria-label="Подготовка матча">
          <Link
            state={location.state}
            to="?tab=lineup"
            title={!m.lineup.length ? 'Состав не заполнен' : undefined}
            aria-current={tab === 'lineup' ? 'page' : undefined}
          >
            Состав
            {!m.lineup.length && <CircleAlert className="lineup-missing" aria-hidden="true" size={16} />}
          </Link>
          <Link state={location.state} to="?tab=info" aria-current={tab === 'info' ? 'page' : undefined}>
            Сведения
          </Link>
        </nav>
        <button
          type="button"
          className="match-tools-toggle"
          aria-expanded={toolsOpen}
          aria-controls="match-tools"
          onClick={() => setOpenedFor(toolsOpen ? undefined : location.key)}
        >
          <span className="match-tools-caption">
            <span>Другие </span>настройки<span> матча</span>
          </span>
          {selectedTool && !toolsOpen && <strong>{selectedTool.label}</strong>}
          <ChevronDown size={16} aria-hidden="true" />
        </button>
        <nav className="match-tools" id="match-tools" aria-label="Другие настройки матча" hidden={!toolsOpen}>
          {TOOLS.filter(({ id }) => analytics || !ANALYTICS_ONLY.has(id)).map(({ id, label }) => (
            <Link key={id} state={location.state} to={`?tab=${id}`} aria-current={id === tab ? 'page' : undefined}>
              {label}
            </Link>
          ))}
        </nav>
      </div>
      <div className="match-task">
        {tab === 'overview' && <MatchOverview match={m} timezone={tz} analytics={analytics} />}
        {EDITING.has(tab) && <EditingTask tab={tab} />}
        {tab === 'review' && (
          <>
            {analytics &&
              (!m.camera_profile_id ||
                !m.lineup.some((p) => p.side === 'home') ||
                !m.lineup.some((p) => p.side === 'away')) && (
                <div className="surface row">
                  <span>Для новой обработки нужны камера и игроки обеих команд.</span>
                  {!m.camera_profile_id && (
                    <Link state={location.state} to="?tab=info">
                      Выбрать камеру
                    </Link>
                  )}
                  {(!m.lineup.some((p) => p.side === 'home') || !m.lineup.some((p) => p.side === 'away')) && (
                    <Link state={location.state} to="?tab=lineup">
                      Заполнить составы
                    </Link>
                  )}
                </div>
              )}
            <ReviewWorkspace matchId={matchId} actorId={session!.id} canManage={analytics} renderReport={report} />
          </>
        )}
        {tab === 'participation' && analytics && (
          <ParticipationEditor matchId={matchId} actorId={session!.id} onSaved={() => setTick((n) => n + 1)} />
        )}
        {tab === 'actions' && analytics && (
          <>
            {editRun && (
              <Link state={location.state} to={`?tab=review&run_id=${editRun}`}>
                ← К статистике
              </Link>
            )}
            <VideoTagging
              key={`tagging:${editRun}:${tick}`}
              selectedRunId={editRun}
              match={m}
              actorId={session!.id}
              onSaved={() => setTick((n) => n + 1)}
            />
            <PassReview
              key={`passes:${editRun}:${tick}`}
              selectedRunId={editRun}
              matchId={matchId}
              actorId={session!.id}
              teams={{ home: m.home.team.name, away: m.away.team.name }}
              onSaved={() => setTick((n) => n + 1)}
            />
            {!editRun && (
              <ActionReview
                key={`actions:${tick}`}
                matchId={matchId}
                actorId={session!.id}
                onSaved={() => setTick((n) => n + 1)}
              />
            )}
          </>
        )}
        {tab === 'report' && report()}
        {tab === 'publication' && (
          <MatchPublication
            matchId={matchId}
            tournamentId={m.tournament_id}
            actorId={session!.id}
            canManage={analytics}
          />
        )}
      </div>
    </div>
  );
  // На вкладках протокола сессия ввода охватывает и шапку: единственный счёт матча меняется вместе с вводом.
  return EDITING.has(tab) ? <ProtocolSession matchId={matchId}>{page}</ProtocolSession> : page;
}

// Счёт — один, в шапке; в редакторе он берётся из живой сессии протокола, иначе — из последнего чтения матча.
function HeaderStatus({ status }: { status: Match['status'] }) {
  const current = useOptionalProtocolSession()?.queue?.view.status ?? status;
  return <span className={`chip status-chip ${current}`}>{statuses[current]}</span>;
}

function HeaderScore({ score }: { score: Match['projection']['effective_score'] }) {
  const s = useOptionalProtocolSession()?.queue?.view.projection.effective_score ?? score;
  return (
    <div className="cabinet-score num" aria-label="Текущий счёт протокола в кабинете">
      {s.home ?? '—'} : {s.away ?? '—'}
    </div>
  );
}

function EditingTask({ tab }: { tab: string }) {
  const state = useProtocolSession();
  if (tab === 'protocol') return <ProtocolEditor />;
  return state.queue ? <SessionTask tab={tab} /> : <Loading error={state.error} />;
}
function SessionTask({ tab }: { tab: string }) {
  const { queue } = useProtocolSession();
  const { dispatch } = useSessionDispatch();
  const m = queue!.view;
  const content: Record<string, ReactNode> = {
    lineup: <Lineups match={m} dispatch={dispatch} />,
    info: <MatchInfo match={m} dispatch={dispatch} />,
    history: <HistoryPanel match={m} />,
  };
  return <SessionChrome>{() => content[tab]}</SessionChrome>;
}
