import { ChevronDown } from 'lucide-react';
import { useEffect, useId, useRef, useState } from 'react';
import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import { downloadJson, ErrorBox } from '../../components/ui';
import { useDraft } from '../protocol/drafts';
import { ConflictsPanel } from './ConflictsPanel';
import { clock, dropConflicts, identityConflicts, overlaps, rejectedAssignments } from './candidates';
import { hasClusters } from './clusters';
import { FocusedIdentityQueue } from './FocusedIdentityQueue';
import { HybridIdentity } from './HybridIdentity';
import { IdentityClusters } from './IdentityClusters';
import { IdentityGrid } from './IdentityGrid';
import { IdentityQueue } from './IdentityQueue';
import { identityFingerprint } from './identityBase';
import { PlayersPanel } from './PlayersPanel';
import type { PaintedTrack } from './paint';
import { filteredCount, TRACK_FILTERS, type TrackFilter, trackState, visibleTrackIds } from './reviewQueue';
import { SuspectsPanel } from './SuspectsPanel';
import { TrackPainter } from './TrackPainter';
import {
  type TrackInspection,
  type TrackJoin,
  type TrackSplit,
  TrackSplitEditor,
  type TrackTransfer,
} from './TrackSplitEditor';
import { hasThumb, TrackThumb } from './TrackThumb';
import type { IdentitySuggestion } from './understandingTypes';
import './review.css';

// Решение сохраняется само через 2 с после последнего изменения; null — без автосохранения.
const AUTOSAVE_MS = 2000;
// Причина исключения по умолчанию — как у кнопки X в очереди и сетке; пустую сервер не примет.
const EXCLUDE_REASON = 'Не игрок матча';
type Review = { side_map: AnalysisRun['side_map']; assignments: AnalysisAssignment[]; absent_players?: string[] };
function valid(v: unknown): v is Review {
  if (!v || typeof v !== 'object') return false;
  const r = v as Review;
  return (
    !!r.side_map &&
    ['home', 'away'].includes(r.side_map.A) &&
    ['home', 'away'].includes(r.side_map.B) &&
    Array.isArray(r.assignments) &&
    r.assignments.every(
      (a) =>
        Number.isInteger(a.track_id) &&
        (a.player_id == null || typeof a.player_id === 'string') &&
        (a.excluded_reason == null || typeof a.excluded_reason === 'string'),
    ) &&
    (r.absent_players === undefined ||
      (Array.isArray(r.absent_players) && r.absent_players.every((x) => typeof x === 'string')))
  );
}
type View = { filter?: TrackFilter; page: number; item: number | null };
type ReviewMode =
  | 'hybrid'
  | 'clusters'
  | 'focused'
  | 'queue'
  | 'grid'
  | 'players'
  | 'tracks'
  | 'conflicts'
  | 'suspects';
/** Раскраска кадров, открытая из сетки или «По фрагментам»: треки (цепочка склейки) и их команда. */
type Painting = { trackIds: number[]; team: 'A' | 'B' };
const PAGE = 20;
/** Новые части разрезанного трека по порядку времени (номера, которых не было до разреза). */
function splitParts(tracks: AnalysisRun['tracks'], before: Set<number>) {
  return tracks
    .filter((track) => !before.has(track.track_id) && track.intervals.length)
    .sort((a, b) => a.intervals[0][0] - b.intervals[0][0]);
}

function splitCount(split: TrackSplit) {
  return split.cuts?.length ?? 1;
}

export function IdentityReview({
  run,
  actorId,
  editable,
  onSave,
  onHybrid,
  startHybrid,
  onSplit,
  onPaint,
  onBreakGroup,
  onJoinGroup,
  onDirty,
  onInspecting,
  suggestions = [],
  onEvidence,
  view: external,
  onView,
  autosaveMs = AUTOSAVE_MS,
}: {
  run: AnalysisRun;
  actorId: string;
  editable: boolean;
  startHybrid?: boolean;
  onHybrid?: (values: Record<string, unknown>) => Promise<AnalysisRun>;
  onSave: (v: Review) => Promise<unknown>;
  onSplit?: (split: TrackSplit, v: Review) => Promise<AnalysisRun>;
  onPaint?: (tracks: PaintedTrack[], v: Review) => Promise<AnalysisRun>;
  onBreakGroup?: (ids: number[], v: Review) => Promise<AnalysisRun>;
  onJoinGroup?: (pair: TrackJoin, v: Review) => Promise<AnalysisRun>;
  onDirty?: (dirty: boolean) => void;
  onInspecting?: (inspecting: boolean) => void;
  suggestions?: IdentitySuggestion[];
  onEvidence?: (ids: string[]) => void;
  view?: View;
  onView?: (patch: Partial<View>) => void;
  autosaveMs?: number | null;
}) {
  const server = { side_map: run.side_map, assignments: run.assignments, absent_players: run.absent_players ?? [] };
  const splits = run.tracks.filter((t) => t.split_from != null).map((t) => [t.track_id, t.intervals]);
  const fingerprint = (review: Review) =>
    run.group_joins?.length
      ? JSON.stringify([identityFingerprint(review), splits, run.group_breaks ?? [], run.group_joins])
      : run.group_breaks?.length
        ? JSON.stringify([identityFingerprint(review), splits, run.group_breaks])
        : splits.length
          ? JSON.stringify([identityFingerprint(review), splits])
          : identityFingerprint(review);
  const serverBase = fingerprint(server);
  const draft = useDraft<Review>(`aifootball:identity:v1:${actorId}:${run.id}`, server, valid, serverBase);
  // Черновик начат с другой версии сервера и с нынешней не совпадает: страница показывает черновик, а его
  // сохранение заменит версию сервера целиком. Своё сохранение сюда не попадает — сервер уже равен черновику.
  const stale = draft.dirty && !draft.corrupt && draft.base !== serverBase && fingerprint(draft.value) !== serverBase;
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const [inspection, setInspection] = useState<TrackInspection>();
  const [separateNote, setSeparateNote] = useState('');
  const [sourceVideo, setSourceVideo] = useState<File>();
  const [splitResult, setSplitResult] = useState<number[]>();
  const pendingSplit = useRef<{ edit: TrackSplit; trackIds: Set<number> }>(undefined);
  const [groupSaved, setGroupSaved] = useState(false);
  const [painting, setPainting] = useState<Painting | null>(null);
  const [local, setLocal] = useState<View>({ page: 1, item: null });
  const view = external ?? local;
  const navigate = onView ?? ((patch: Partial<View>) => setLocal((v) => ({ ...v, ...patch })));
  const [queueOpen, setQueueOpen] = useState(false);
  const [openTeam, setOpenTeam] = useState<'A' | 'B'>();
  const advancedId = useId();
  const hasTrackLink = view.item != null || external?.filter !== undefined || view.page > 1;
  const gridKey = `aifootball:identity-grid:v1:${actorId}:${run.id}`;
  // По умолчанию — «Группы», если обработчик их собрал, иначе сетка (правка пользователя 1.12: ею и размечают);
  // ссылка на трек открывает «По фрагментам».
  const clustered = hasClusters(run);
  const [mode, setMode] = useState<ReviewMode>(() =>
    hasTrackLink ? 'tracks' : startHybrid && onHybrid ? 'hybrid' : clustered ? 'clusters' : 'grid',
  );
  const [advanced, setAdvanced] = useState(!run.side_map_verified);
  const linkedItem = external?.item;
  useEffect(() => {
    if (linkedItem == null) return;
    setMode('tracks');
  }, [linkedItem]);
  useEffect(() => {
    onDirty?.(draft.dirty);
  }, [draft.dirty, onDirty]);
  function openMode(next: ReviewMode, team?: 'A' | 'B') {
    setOpenTeam(team);
    setMode(next);
    setPainting(null);
    if (next !== 'tracks' && view.item != null) navigate({ item: null });
  }
  function change(next: Review) {
    draft.change(next);
    onDirty?.(true);
  }
  function assign(track_id: number, value: string) {
    if (filter.startsWith('split-') && view.item !== track_id) navigate({ item: track_id });
    const rest = draft.value.assignments.filter((a) => a.track_id !== track_id);
    const old = draft.value.assignments.find((a) => a.track_id === track_id);
    change({
      ...draft.value,
      assignments: value
        ? [
            ...rest,
            value === 'exclude'
              ? { track_id, excluded_reason: old?.excluded_reason ?? EXCLUDE_REASON }
              : { track_id, player_id: value },
          ]
        : rest,
    });
  }
  function reason(track_id: number, value: string) {
    change({
      ...draft.value,
      assignments: draft.value.assignments.map((a) => (a.track_id === track_id ? { ...a, excluded_reason: value } : a)),
    });
  }
  // Сохраняется весь черновик, включая строки вне текущего фильтра и страницы. Одна запись за раз: кнопка и
  // автосохранение не отправляют одну ревизию дважды.
  const saving = useRef(false);
  async function save() {
    if (saving.current) return;
    saving.current = true;
    setBusy(true);
    setError(undefined);
    try {
      await onSave(draft.value);
      draft.markSaved(draft.value);
      onDirty?.(false);
    } catch (e) {
      setError(e);
    } finally {
      saving.current = false;
      setBusy(false);
    }
  }
  const saveRef = useRef(save);
  saveRef.current = save;
  const blankReason = draft.value.assignments.some((a) => a.excluded_reason != null && !a.excluded_reason.trim());
  // Такие назначения сервер отклонит целиком: пока они есть, автосохранение ждёт, а баннер предлагает их снять.
  const rejected = rejectedAssignments(
    run,
    draft.value.side_map,
    draft.value.absent_players ?? [],
    draft.value.assignments,
  );
  const blocked = blankReason || rejected.length > 0;
  const splitting = !!inspection;
  useEffect(() => {
    if (!splitting) return;
    onInspecting?.(true);
    return () => onInspecting?.(false);
  }, [splitting, onInspecting]);
  const editedGroup = inspection?.group;
  useEffect(() => {
    if (!inspection && !draft.dirty) return;
    const trackIds = new Set(run.tracks.map((track) => track.track_id));
    const pending = pendingSplit.current;
    if (pending && !trackIds.has(pending.edit.track_id)) {
      const parts = splitParts(run.tracks, pending.trackIds);
      if (parts.length === splitCount(pending.edit) + 1) {
        const expected = draft.value.assignments.filter((a) => a.track_id !== pending.edit.track_id);
        parts.forEach((part, i) => {
          const player = pending.edit.part_player_ids?.[i];
          if (player) expected.push({ track_id: part.track_id, player_id: player });
        });
        if (identityFingerprint({ ...draft.value, assignments: expected }) === identityFingerprint(server)) {
          pendingSplit.current = undefined;
          draft.clear();
          onDirty?.(false);
          setSplitResult(parts.map((part) => part.track_id));
        }
      }
    }
    if (inspection && [...inspection.ids, ...(inspection.blockers ?? [])].some((id) => !trackIds.has(id))) {
      setInspection(undefined);
      setError(undefined);
    }
    if (
      editedGroup &&
      editedGroup.every((id) => trackIds.has(id)) &&
      !run.groups?.some((group) => group.join() === editedGroup.join())
    ) {
      setInspection(undefined);
      setError(undefined);
      setGroupSaved(true);
      if (identityFingerprint(draft.value) === identityFingerprint(server)) {
        draft.clear();
        onDirty?.(false);
      }
    }
    if (!draft.dirty || draft.corrupt) return;
    const remaining = draft.value.assignments.filter((item) => trackIds.has(item.track_id));
    // A completed split may arrive after retrying a lost response. Its server draft excludes the removed track.
    if (
      remaining.length !== draft.value.assignments.length &&
      identityFingerprint({ ...draft.value, assignments: remaining }) === identityFingerprint(server)
    ) {
      draft.clear();
      onDirty?.(false);
    }
  }, [run, inspection, editedGroup, draft, server, onDirty]);
  useEffect(() => {
    if (autosaveMs == null || !editable || !draft.dirty || draft.corrupt || stale || error || blocked || splitting)
      return;
    const timer = setTimeout(() => void saveRef.current(), autosaveMs);
    return () => clearTimeout(timer);
  }, [autosaveMs, editable, draft.dirty, draft.corrupt, draft.value, stale, error, blocked, splitting]);
  const sidesChanged = JSON.stringify(draft.value.side_map) !== JSON.stringify(run.side_map);
  const disabled = !editable || busy || draft.corrupt;
  const assignments = draft.value.assignments;
  const absent = draft.value.absent_players ?? [];
  const setAssignments = (next: AnalysisAssignment[]) => change({ ...draft.value, assignments: next });
  const clearRejected = () => setAssignments(assignments.filter((a) => !rejected.includes(a.track_id)));
  const filter: TrackFilter = view.filter ?? (filteredCount(run, 'unassigned', assignments) ? 'unassigned' : 'all');
  const total = filteredCount(run, filter, assignments);
  const pages = Math.max(1, Math.ceil(total / PAGE));
  const page = Math.min(view.page, pages);
  const visible = visibleTrackIds(run, filter, page, PAGE, assignments);
  const selectedId =
    view.item != null &&
    run.tracks.some(
      (t) =>
        t.track_id === view.item &&
        (!filter.startsWith('split-') ||
          (t.split_from != null && t.team && filter === `split-${run.side_map[t.team]}`)),
    )
      ? view.item
      : (visible[0] ?? (filter.startsWith('split-') ? null : (run.tracks[0]?.track_id ?? null)));
  const t = run.tracks.find((x) => x.track_id === selectedId) ?? null;
  const a = t ? assignments.find((x) => x.track_id === t.track_id) : undefined;
  const side = t?.team ? draft.value.side_map[t.team] : null;
  const hint = t ? suggestions.find((h) => h.track_id === t.track_id) : undefined;
  const decision = a?.player_id ? 'player' : a?.excluded_reason != null ? 'exclude' : 'unknown';
  const next = () => {
    if (!visible.length && filter.startsWith('split-')) {
      navigate({ item: null });
      return;
    }
    const order = visible.length ? visible : run.tracks.map((x) => x.track_id);
    const i = order.indexOf(selectedId ?? -1);
    const following = order.find((id, k) => k > i && id !== selectedId);
    navigate({ item: following ?? order[0] ?? null });
  };
  const dirtyCount = draft.dirty ? draft.value.assignments.length : 0;
  const conflicts = identityConflicts(run, assignments);
  const splitEnabled = !!onSplit && editable && !draft.corrupt;
  const inspect = (target: TrackInspection) => {
    setError(undefined);
    setSeparateNote('');
    setSplitResult(undefined);
    setGroupSaved(false);
    setInspection({ ...target, group: target.group ?? run.groups?.find((group) => group.includes(target.ids[0])) });
  };
  function choosePlayer(trackId: number, playerId: string) {
    const blockers = assignments
      .filter(
        (item) => item.track_id !== trackId && item.player_id === playerId && overlaps(run, [trackId], [item.track_id]),
      )
      .map((item) => item.track_id);
    if (splitEnabled && blockers.length) inspect({ ids: [trackId], blockers });
    else assign(trackId, playerId);
  }
  function transfer({ from, to, playerId }: TrackTransfer) {
    if (disabled || stale) return;
    if (!assignments.some((item) => item.track_id === from && item.player_id === playerId)) {
      setSeparateNote(`Игрок остаётся в треке ${to}.`);
      setInspection(undefined);
      return;
    }
    const next = assignments.filter(
      (item) => item.track_id !== from && (item.track_id !== to || item.player_id === playerId),
    );
    if (!next.some((item) => item.track_id === to)) next.push({ track_id: to, player_id: playerId });
    if (rejectedAssignments(run, draft.value.side_map, absent, next).includes(to)) {
      setError(Error(`Игрока нельзя назначить треку ${to}. Проверьте команду и состав.`));
      return;
    }
    const clash = identityConflicts(run, next).find((pair) => pair.keep === to || pair.drop === to);
    if (clash) {
      setError(Error(`У игрока ещё есть пересечение с треком ${clash.keep === to ? clash.drop : clash.keep}.`));
      return;
    }
    setAssignments(next);
    setSeparateNote(`Игрок перенесён на трек ${to}. Трек ${from} теперь без игрока.`);
    setInspection(undefined);
  }
  const viewTrack = (id: number) => {
    openMode('tracks');
    navigate({ item: id, filter: 'all', page: 1 });
  };
  async function editTracks(request: () => Promise<AnalysisRun>, after: (result: AnalysisRun) => void) {
    if (disabled || saving.current || stale || blocked) return;
    saving.current = true;
    setBusy(true);
    setError(undefined);
    try {
      const result = await request();
      draft.markSaved(draft.value);
      onDirty?.(false);
      setInspection(undefined);
      after(result);
    } catch (e) {
      setError(e);
    } finally {
      saving.current = false;
      setBusy(false);
    }
  }
  // Раскраска с разрезом, сменой команды или разрывом склейки — одна команда сервера. Ошибку показывает раскраска.
  async function paintCommand(tracks: PaintedTrack[]) {
    if (!onPaint) throw Error('Раскраска недоступна в этой версии.');
    if (stale) throw Error('Черновик устарел: выберите версию сервера или оставьте черновик.');
    if (blocked) throw Error('Сначала снимите недопустимые назначения или укажите причину исключения.');
    if (saving.current) throw Error('Идёт сохранение разметки. Повторите через секунду.');
    saving.current = true;
    setBusy(true);
    setError(undefined);
    try {
      await onPaint(tracks, draft.value);
      draft.markSaved(draft.value);
      onDirty?.(false);
    } finally {
      saving.current = false;
      setBusy(false);
    }
  }
  const paintEnabled = !!onPaint && editable && !draft.corrupt;
  const openPainting = (trackIds: number[], team: string | null | undefined) => {
    if (team === 'A' || team === 'B') setPainting({ trackIds, team });
  };
  function cut(split: TrackSplit) {
    if (!onSplit) return;
    void editTracks(
      () => {
        pendingSplit.current = { edit: split, trackIds: new Set(run.tracks.map((track) => track.track_id)) };
        return onSplit(split, draft.value);
      },
      (result) => {
        pendingSplit.current = undefined;
        const existing = new Set(run.tracks.map((track) => track.track_id));
        const parts = splitParts(result.tracks, existing);
        if (parts.length === splitCount(split) + 1) {
          setSplitResult(parts.map((part) => part.track_id));
          if (!split.part_player_ids && mode !== 'focused') viewTrack(parts[0].track_id);
        }
      },
    );
  }
  return (
    <section className="identity-review" aria-label="Сопоставление игроков">
      {stale && (
        <div className="warning stale-draft" role="alert" aria-label="Черновик устарел">
          <span>
            Сопоставление изменилось на сервере после того, как начат черновик этого браузера: на сервере решений по
            фрагментам: {run.assignments.length}, в черновике: {draft.value.assignments.length}. Ниже показан черновик;
            его сохранение заменит версию сервера целиком.
          </span>
          <span className="row">
            <button
              onClick={() => {
                draft.clear();
                onDirty?.(false);
              }}
            >
              Показать версию сервера
            </button>
            <button onClick={draft.rebase}>Оставить черновик</button>
          </span>
        </div>
      )}
      <div className="review-tools" hidden={splitting}>
        <div className="review-bar">
          <div className="segmented review-mode" role="group" aria-label="Сопоставлять">
            {clustered && (
              <button type="button" aria-pressed={mode === 'clusters'} onClick={() => openMode('clusters')}>
                Группы
              </button>
            )}
            {onHybrid && (
              <button type="button" aria-pressed={mode === 'hybrid'} onClick={() => openMode('hybrid')}>
                Автораспределение
              </button>
            )}
            <button type="button" aria-pressed={mode === 'focused'} onClick={() => openMode('focused')}>
              Выборочная проверка
            </button>
            <button type="button" aria-pressed={mode === 'queue'} onClick={() => openMode('queue')}>
              Очередь
            </button>
            <button type="button" aria-pressed={mode === 'grid'} onClick={() => openMode('grid')}>
              Сетка
            </button>
            <button type="button" aria-pressed={mode === 'players'} onClick={() => openMode('players')}>
              Игроки
            </button>
            <button type="button" aria-pressed={mode === 'tracks'} onClick={() => openMode('tracks')}>
              По фрагментам · {run.tracks.length}
            </button>
            {paintEnabled && (
              <button type="button" aria-pressed={mode === 'conflicts'} onClick={() => openMode('conflicts')}>
                Конфликты · {conflicts.length}
              </button>
            )}
            {paintEnabled && (
              <button type="button" aria-pressed={mode === 'suspects'} onClick={() => openMode('suspects')}>
                Подозрительные
              </button>
            )}
          </div>
          <button
            type="button"
            className="review-tools-toggle"
            aria-expanded={advanced}
            aria-controls={advancedId}
            onClick={() => setAdvanced(!advanced)}
          >
            Все инструменты разметки
            <ChevronDown size={16} aria-hidden="true" />
          </button>
          {mode === 'tracks' && (
            <>
              <label className="field">
                <span>Показать треки</span>
                <select
                  aria-label="Фильтр треков"
                  value={filter}
                  onChange={(e) => navigate({ filter: e.target.value as TrackFilter, page: 1, item: null })}
                >
                  {TRACK_FILTERS.map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.id === 'split-home' || f.id === 'split-away'
                        ? `После разделения · ${run.context.teams?.[f.id === 'split-home' ? 'home' : 'away']?.name ?? (f.id === 'split-home' ? 'хозяева' : 'гости')}`
                        : f.label}{' '}
                      · {filteredCount(run, f.id, assignments)}
                    </option>
                  ))}
                </select>
              </label>
              <button className="queue-toggle" aria-expanded={queueOpen} onClick={() => setQueueOpen(!queueOpen)}>
                Очередь · {total}
              </button>
            </>
          )}
        </div>
        <div id={advancedId} hidden={!advanced} className="review-bar review-settings">
          <div className="form-grid side-map">
            {(['A', 'B'] as const).map((s) => (
              <label className="field" key={s}>
                <span>Команда {s} на видео</span>
                <select
                  aria-label={`Команда ${s} на видео`}
                  value={draft.value.side_map[s]}
                  disabled={disabled}
                  onChange={(e) =>
                    change({
                      ...draft.value,
                      side_map: {
                        A: e.target.value as 'home' | 'away',
                        B: e.target.value === 'home' ? 'away' : 'home',
                        ...(s === 'B'
                          ? { B: e.target.value as 'home' | 'away', A: e.target.value === 'home' ? 'away' : 'home' }
                          : {}),
                      },
                    })
                  }
                >
                  <option value="home">{run.context.teams.home.name}</option>
                  <option value="away">{run.context.teams.away.name}</option>
                </select>
              </label>
            ))}
          </div>
          <button type="button" onClick={() => downloadJson(draft.raw ?? draft.value, 'сопоставление.json')}>
            Скачать черновик
          </button>
        </div>
      </div>
      <FocusedIdentityQueue
        key={run.id}
        run={run}
        assignments={assignments}
        sideMap={draft.value.side_map}
        absent={absent}
        conflicts={conflicts}
        suggestions={sidesChanged ? [] : suggestions}
        visible={mode === 'focused' && !inspection}
        disabled={disabled || stale}
        onInspect={splitEnabled ? inspect : undefined}
        onCheckLink={splitEnabled && onBreakGroup ? inspect : undefined}
        onAssign={assign}
      />
      {inspection && (
        <TrackSplitEditor
          key={[...inspection.ids, '|', ...(inspection.blockers ?? [])].join(',')}
          run={run}
          inspection={inspection}
          disabled={disabled || stale}
          busy={busy}
          assignments={assignments}
          playersFor={() => run.context.rosters.filter((person) => !absent.includes(person.player_id))}
          saveBlocked={blocked}
          validation={
            rejected.length > 0 ? (
              <div className="warning row wrap">
                <span>Нужно снять недопустимые назначения треков {rejected.join(', ')} перед сохранением.</span>
                <button type="button" disabled={disabled || stale} onClick={clearRejected}>
                  Снять недопустимые назначения ({rejected.length})
                </button>
              </div>
            ) : blankReason ? (
              <p className="warning">Перед сохранением укажите причину исключения в разметке.</p>
            ) : undefined
          }
          sourceVideo={sourceVideo}
          onChooseVideo={setSourceVideo}
          onSplit={cut}
          onExcludeDuplicate={
            editable
              ? (id) => {
                  setAssignments([
                    ...assignments.filter((item) => item.track_id !== id),
                    { track_id: id, excluded_reason: 'Дублирующая рамка' },
                  ]);
                  setInspection(undefined);
                }
              : undefined
          }
          onBreakGroup={
            onBreakGroup
              ? (ids) =>
                  void editTracks(
                    () => onBreakGroup(ids, draft.value),
                    () => setGroupSaved(true),
                  )
              : undefined
          }
          onJoin={
            onJoinGroup
              ? (pair) =>
                  void editTracks(
                    () => onJoinGroup(pair, draft.value),
                    () => setSeparateNote(`Сохранена склейка треков ${pair[0]} и ${pair[1]}.`),
                  )
              : undefined
          }
          onSeparate={() => {
            setSeparateNote('Треки оставлены раздельно.');
            setInspection(undefined);
          }}
          onTransfer={transfer}
          onClose={() => setInspection(undefined)}
        />
      )}
      {inspection && <ErrorBox error={error || draft.error} />}
      {painting && !inspection && (
        <TrackPainter
          key={painting.trackIds.join(',')}
          run={run}
          panes={[{ trackIds: painting.trackIds }]}
          assignments={assignments}
          sideMap={draft.value.side_map}
          absent={absent}
          team={painting.team}
          disabled={disabled || stale}
          busy={busy}
          heading={
            <b>
              {painting.trackIds.length > 1
                ? `Цепочка склейки · треки ${painting.trackIds.join(', ')}`
                : `Трек ${painting.trackIds[0]}`}
            </b>
          }
          saveLabel="Сохранить"
          onDraft={setAssignments}
          onCommand={paintCommand}
          onDone={() => setPainting(null)}
          onClose={() => setPainting(null)}
          onExactCut={
            splitEnabled
              ? (id) => {
                  setPainting(null);
                  inspect({ ids: [id], startMode: 'cut' });
                }
              : undefined
          }
        />
      )}
      {separateNote && !inspection && (
        <p className="muted small" role="status">
          {separateNote}
        </p>
      )}
      {groupSaved && (
        <p className="muted small" role="status">
          Склейка исправлена. Очередь обновлена.
        </p>
      )}
      {splitResult && (
        <div className="row wrap">
          <span role="status">{splitResult.length > 2 ? 'Разрезы' : 'Разрез'} и выбранные назначения сохранены.</span>
          {splitResult.length === 2 ? (
            <>
              <button type="button" onClick={() => viewTrack(splitResult[0])}>
                Трек до разреза · {splitResult[0]}
              </button>
              <button type="button" onClick={() => viewTrack(splitResult[1])}>
                Трек после разреза · {splitResult[1]}
              </button>
            </>
          ) : (
            splitResult.map((id, i) => (
              <button key={id} type="button" onClick={() => viewTrack(id)}>
                Часть {i + 1} · {id}
              </button>
            ))
          )}
        </div>
      )}
      <div hidden={splitting || mode === 'focused' || !!painting}>
        {mode === 'hybrid' && onHybrid ? (
          <HybridIdentity
            run={run}
            disabled={disabled || stale || blocked || splitting || draft.dirty}
            onApply={onHybrid}
            onManual={choosePlayer}
            onView={viewTrack}
            onFrames={(id) => inspect({ ids: [id] })}
          />
        ) : mode === 'focused' ? null : mode === 'queue' ? (
          <IdentityQueue
            run={run}
            assignments={assignments}
            sideMap={draft.value.side_map}
            absent={absent}
            disabled={disabled || splitting}
            inspecting={splitting}
            onInspect={splitEnabled ? inspect : undefined}
            onChange={setAssignments}
          />
        ) : mode === 'clusters' && clustered ? (
          <IdentityClusters
            run={run}
            onRemaining={(team) => openMode('grid', team)}
            assignments={assignments}
            sideMap={draft.value.side_map}
            absent={absent}
            disabled={disabled || splitting || !!painting}
            onInspect={splitEnabled ? inspect : undefined}
            onPaint={paintEnabled ? (c) => openPainting(c.trackIds, c.team) : undefined}
            onChange={setAssignments}
          />
        ) : mode === 'grid' ? (
          <IdentityGrid
            run={run}
            openTeam={openTeam}
            storageKey={gridKey}
            assignments={assignments}
            sideMap={draft.value.side_map}
            absent={absent}
            disabled={disabled || splitting || !!painting}
            onInspect={splitEnabled ? inspect : undefined}
            onCommand={paintEnabled ? paintCommand : undefined}
            onPaint={paintEnabled ? (c) => openPainting(c.trackIds, c.team) : undefined}
            onChange={setAssignments}
          />
        ) : mode === 'conflicts' ? (
          <ConflictsPanel
            run={run}
            assignments={assignments}
            sideMap={draft.value.side_map}
            absent={absent}
            disabled={disabled || stale || splitting}
            busy={busy}
            onDraft={setAssignments}
            onCommand={paintCommand}
          />
        ) : mode === 'suspects' ? (
          <SuspectsPanel
            run={run}
            actorId={actorId}
            assignments={assignments}
            sideMap={draft.value.side_map}
            absent={absent}
            disabled={disabled || stale || splitting}
            busy={busy}
            onDraft={setAssignments}
            onCommand={paintCommand}
          />
        ) : mode === 'players' ? (
          <PlayersPanel
            run={run}
            assignments={assignments}
            absent={absent}
            disabled={disabled || splitting}
            onChange={(next, nextAbsent) => change({ ...draft.value, assignments: next, absent_players: nextAbsent })}
          />
        ) : (
          <div className={`review-panes${queueOpen ? ' queue-open' : ''}`}>
            <nav className="surface review-queue" aria-label="Очередь треков">
              <div className="queue-head">
                <h3>Треки</h3>
                <span className="muted small num">
                  {total ? `${(page - 1) * PAGE + 1}–${(page - 1) * PAGE + visible.length} из ${total}` : '0'}
                </span>
              </div>
              {visible.length ? (
                <ul>
                  {visible.map((id) => {
                    const track = run.tracks.find((x) => x.track_id === id)!;
                    const st = trackState(assignments, id);
                    const saved = trackState(run.assignments, id);
                    return (
                      <li key={id}>
                        <button
                          aria-current={id === selectedId ? 'true' : undefined}
                          onClick={() => {
                            navigate({ item: id });
                            setQueueOpen(false);
                          }}
                        >
                          <TrackThumb run={run} track={track} className="small" />
                          <span>
                            <b>Трек {id}</b>
                            <small className="num">
                              {track.intervals[0]
                                ? `${track.intervals[0][0].toFixed(1)}–${track.intervals[track.intervals.length - 1][1].toFixed(1)} с`
                                : 'интервал неизвестен'}
                            </small>
                            <small className={st !== saved ? 'changed' : ''}>
                              {st === 'assigned' ? 'Назначен' : st === 'excluded' ? 'Исключён' : 'Не назначен'}
                              {st !== saved ? ' · не сохранено' : ''}
                            </small>
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              ) : (
                <p className="muted small">Треков с таким условием нет.</p>
              )}
              {pages > 1 && (
                <div className="pager">
                  <button
                    aria-label="Предыдущая страница"
                    disabled={page <= 1}
                    onClick={() => navigate({ page: page - 1, item: null })}
                  >
                    ‹
                  </button>
                  <span className="muted small num">
                    Страница {page} из {pages}
                  </span>
                  <button
                    aria-label="Следующая страница"
                    disabled={page >= pages}
                    onClick={() => navigate({ page: page + 1, item: null })}
                  >
                    ›
                  </button>
                </div>
              )}
            </nav>
            <article className="surface review-material" aria-label="Материал трека">
              {t ? (
                <>
                  <div className="material-head">
                    <h2>Трек {t.track_id}</h2>
                    <span className="muted small">
                      {t.team ? `Команда ${t.team} на видео` : 'Команда не определена'} · {t.role}
                    </span>
                  </div>
                  <TrackThumb run={run} track={t} className="large" />
                  {!hasThumb(t) && (
                    <p className="muted small">
                      Кадр не приложен к результату. Проверьте трек по интервалам записи и составу.
                    </p>
                  )}
                  <h3>Интервалы в записи</h3>
                  <p className="intervals num">
                    {t.intervals.map(([start, end], i) => (
                      <span key={i}>
                        {clock(start)}–{clock(end)}
                      </span>
                    ))}
                  </p>
                  {!t.has_metrics && (
                    <p className="muted small">
                      {t.split_from != null
                        ? `Часть трека ${t.split_from} · метрики движения требуют пересчёта`
                        : 'Короткий фрагмент · метрик нет'}
                    </p>
                  )}
                  {splitEnabled && ['player', 'goalkeeper'].includes(t.role) && (
                    <button
                      type="button"
                      disabled={disabled || splitting}
                      onClick={() => inspect({ ids: [t.track_id] })}
                    >
                      {onBreakGroup && run.groups?.some((group) => group.length > 1 && group.includes(t.track_id))
                        ? 'Проверить склейку'
                        : 'Разрезать трек'}
                    </button>
                  )}
                  {paintEnabled && ['player', 'goalkeeper'].includes(t.role) && (
                    <button
                      type="button"
                      disabled={disabled || splitting}
                      onClick={() => openPainting([t.track_id], t.team)}
                    >
                      Раскрасить по кадрам
                    </button>
                  )}
                  {hint && (
                    <div className="identity-hint">
                      {sidesChanged ? (
                        <small>Сохраните стороны для обновления подсказок.</small>
                      ) : (
                        <>
                          <b>
                            {hint.status === 'conflict' ? 'Конфликт номера' : 'Предположение'}: №{hint.number ?? '?'}
                            {hint.player_id
                              ? ` · ${run.context.rosters.find((p) => p.player_id === hint.player_id)?.display_name ?? 'Игрок состава'}`
                              : ''}
                          </b>
                          <small>Подсказка, требует проверки — игрок не назначается автоматически.</small>
                          {hint.reasons.map((r, i) => (
                            <small key={i}>{r}</small>
                          ))}
                        </>
                      )}
                      {hint.evidence_ids.length > 0 && onEvidence && (
                        <button onClick={() => onEvidence(hint.evidence_ids)}>Кадры номера #{t.track_id}</button>
                      )}
                    </div>
                  )}
                </>
              ) : (
                <p className="muted">
                  {filter.startsWith('split-')
                    ? 'Все разделённые фрагменты этой команды разобраны.'
                    : 'Треков в этой версии нет.'}
                </p>
              )}
            </article>
            <aside className="surface review-inspector" aria-label="Назначение трека">
              {t ? (
                <>
                  <h3>Назначение трека {t.track_id}</h3>
                  <div className="decision" role="radiogroup" aria-label="Решение по треку">
                    {(
                      [
                        ['player', 'Игрок из заявки', 'Назначить постоянную личность'],
                        ['unknown', 'Неизвестный участник', 'Личность не установлена'],
                        ['exclude', 'Исключить трек', 'Не игрок: судья, зритель, ошибка'],
                      ] as const
                    ).map(([key, label, hintText]) => (
                      <label key={key}>
                        <input
                          type="radio"
                          name={`decision-${t.track_id}`}
                          checked={decision === key}
                          disabled={disabled}
                          onChange={() =>
                            assign(
                              t.track_id,
                              key === 'player'
                                ? (a?.player_id ??
                                    run.context.rosters.find((p) => !side || p.side === side)?.player_id ??
                                    '')
                                : key === 'exclude'
                                  ? 'exclude'
                                  : '',
                            )
                          }
                        />
                        <span>
                          <b>{label}</b>
                          <small>{hintText}</small>
                        </span>
                      </label>
                    ))}
                  </div>
                  <label className="field">
                    <span>Игрок</span>
                    <select
                      aria-label={`Игрок фрагмента ${t.track_id}`}
                      value={a?.player_id ?? (a?.excluded_reason != null ? 'exclude' : '')}
                      disabled={disabled}
                      onChange={(e) => choosePlayer(t.track_id, e.target.value)}
                    >
                      <option value="">Не определён</option>
                      {run.context.rosters
                        .filter((p) => !side || p.side === side)
                        .map((p) => (
                          <option key={p.player_id} value={p.player_id}>
                            {p.shirt_number ?? '—'} · {p.display_name}
                          </option>
                        ))}
                      <option value="exclude">Исключить фрагмент</option>
                    </select>
                  </label>
                  {a?.excluded_reason != null && (
                    <label className="field">
                      <span>Причина исключения</span>
                      <input
                        aria-label={`Причина исключения ${t.track_id}`}
                        value={a.excluded_reason}
                        disabled={disabled || splitting}
                        maxLength={500}
                        placeholder="Причина исключения"
                        onChange={(e) => reason(t.track_id, e.target.value)}
                      />
                    </label>
                  )}
                  <details>
                    <summary>Источник</summary>
                    <dl className="small num">
                      <dt>Версия</dt>
                      <dd>
                        {String(run.id).slice(0, 8)} · ревизия {run.revision}
                      </dd>
                      <dt>Задание</dt>
                      <dd>{run.job_id ? String(run.job_id).slice(0, 8) : '—'}</dd>
                      <dt>UUID игрока</dt>
                      <dd>{a?.player_id ?? '—'}</dd>
                    </dl>
                  </details>
                  <button onClick={next}>Следующий трек</button>
                </>
              ) : null}
            </aside>
          </div>
        )}
      </div>
      {rejected.length > 0 && !inspection && (
        <div className="warning conflict-banner" role="alert" aria-label="Неверные назначения">
          <span>
            Назначения, которые сервер не примет: {rejected.length}. Проверьте состав и фрагменты в текущей версии.
          </span>
          <button disabled={disabled} onClick={clearRejected}>
            Снять их ({rejected.length})
          </button>
        </div>
      )}
      {mode !== 'focused' && mode !== 'conflicts' && conflicts.length > 0 && !inspection && !painting && (
        <div className="warning conflict-banner" role="alert">
          <span>
            У одного игрока фрагменты, видные одновременно: {conflicts.length} {conflicts.length === 1 ? 'пара' : 'пар'}
            . Пересечение длится больше 3 с. Сверьте фрагменты. Если это дубль, оставьте более полный трек.
          </span>
          {paintEnabled && (
            <button type="button" disabled={disabled || splitting} onClick={() => openMode('conflicts')}>
              Разобрать во вкладке «Конфликты»
            </button>
          )}
          {splitEnabled && (
            <div className="row wrap">
              {conflicts.map(({ keep, drop }) => (
                <button
                  key={`${keep}-${drop}`}
                  type="button"
                  disabled={disabled || splitting}
                  onClick={() => inspect({ ids: [keep], blockers: [drop] })}
                >
                  Сверить треки {keep} и {drop}
                </button>
              ))}
            </div>
          )}
          <button
            disabled={disabled || splitting}
            onClick={() => change({ ...draft.value, assignments: dropConflicts(run, draft.value.assignments) })}
          >
            Снять более короткие ({new Set(conflicts.map((c) => c.drop)).size})
          </button>
        </div>
      )}
      {draft.dirty && !splitting && (
        <p className="draft-banner">
          Черновик сопоставления сохранён в этом браузере{dirtyCount ? ` · назначений в черновике: ${dirtyCount}` : ''}.
          Подтверждение версии недоступно до сохранения.
        </p>
      )}
      {!inspection && <ErrorBox error={error || draft.error} />}
      {editable && !splitting && (
        <div className="row">
          <span className="muted small" role="status" aria-label="Сохранение">
            {busy
              ? 'сохраняется…'
              : blankReason
                ? 'укажите причину исключения'
                : rejected.length
                  ? 'снимите назначения, которые сервер не примет'
                  : draft.dirty
                    ? 'изменения сохранятся сами'
                    : 'сохранено'}
          </span>
          <button className="primary" disabled={disabled || stale || blocked || splitting} onClick={save}>
            Сохранить сопоставление
          </button>
          {draft.corrupt && <button onClick={draft.clear}>Очистить повреждённый черновик</button>}
        </div>
      )}
    </section>
  );
}
