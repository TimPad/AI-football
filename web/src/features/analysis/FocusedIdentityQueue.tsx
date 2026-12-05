import { ZoomIn, ZoomOut } from 'lucide-react';
import { useEffect, useId, useMemo, useRef, useState } from 'react';
import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import { clock, type identityConflicts, intervalsClash } from './candidates';
import { type FocusedTrack, focusedTrackOrder } from './queue';
import { TrackEvidence, type TrackInspection } from './TrackSplitEditor';
import type { IdentitySuggestion } from './understandingTypes';

const reasonText: Record<FocusedTrack['reason'], string> = {
  overlap: 'На это же время у игрока есть другой трек.',
  stitch: 'Внешность меняется после автоматической склейки.',
  lineup: 'Нужно сверить номер или игрока из состава.',
  link: 'Связанные треки указывают на разных игроков.',
  team: 'Команда на видео не определена.',
  events: 'Трек участвует в пасе или ударе.',
  sample: 'Образец для проверки.',
};

const question: Record<FocusedTrack['reason'], string> = {
  overlap: 'На каком треке этот игрок?',
  stitch: 'До и после склейки один и тот же игрок?',
  lineup: 'Кому принадлежит номер на форме?',
  link: 'На связанных треках один и тот же игрок?',
  team: 'За какую команду играет участник?',
  events: 'Кто участвовал в эпизоде?',
  sample: 'Кто на кадрах?',
};

type Track = AnalysisRun['tracks'][number];

export function FocusedIdentityQueue({
  run,
  assignments,
  sideMap,
  absent,
  conflicts,
  suggestions,
  visible,
  disabled,
  onInspect,
  onCheckLink,
  onAssign,
}: {
  run: AnalysisRun;
  assignments: AnalysisAssignment[];
  sideMap: AnalysisRun['side_map'];
  absent: string[];
  conflicts: ReturnType<typeof identityConflicts>;
  suggestions: IdentitySuggestion[];
  visible: boolean;
  disabled: boolean;
  onInspect?: (inspection: TrackInspection) => void;
  onCheckLink?: (inspection: TrackInspection) => void;
  onAssign: (id: number, value: string) => void;
}) {
  const key = JSON.stringify([
    run.tracks.map((track) => [track.track_id, track.review_join_s]),
    run.groups,
    run.track_event_counts,
    suggestions.map((hint) => [hint.track_id, hint.status, hint.player_id]),
  ]);
  const [order, setOrder] = useState(() => focusedTrackOrder(run, assignments, suggestions, conflicts));
  const [reviewed, setReviewed] = useState<number[]>([]);
  const [skipped, setSkipped] = useState<number[]>([]);
  const byId = useMemo(() => new Map(run.tracks.map((track) => [track.track_id, track])), [run.tracks]);
  const decisions = useMemo(() => new Map(assignments.map((item) => [item.track_id, item])), [assignments]);
  const overlapIds = new Set(conflicts.map(({ drop }) => drop));
  const queue: FocusedTrack[] = [
    ...[...overlapIds].map((id): FocusedTrack => ({ id, reason: 'overlap' })),
    ...order.filter(({ id, reason }) => reason !== 'overlap' && !overlapIds.has(id)),
  ];
  const waiting = queue.filter(({ id, reason }) => {
    if (!byId.has(id) || (reason !== 'overlap' && reviewed.includes(id))) return false;
    const decision = decisions.get(id);
    if (decision?.excluded_reason != null) return false;
    return (
      !decision?.player_id || reason === 'overlap' || reason === 'stitch' || reason === 'lineup' || reason === 'link'
    );
  });
  const current = waiting.find(({ id }) => !skipped.includes(id));
  const track = current && byId.get(current.id);
  const questionId = useId();
  const title = useRef<HTMLHeadingElement>(null);
  const needsFocus = useRef(false);
  const wasVisible = useRef(visible);
  const lastKey = useRef(key);

  useEffect(() => {
    // Save responses preserve the shortlist. New track structure or evidence can change it.
    if (lastKey.current === key) return;
    lastKey.current = key;
    setOrder(focusedTrackOrder(run, assignments, suggestions, conflicts));
  }, [key, run, assignments, suggestions, conflicts]);

  useEffect(() => {
    if (visible && (needsFocus.current || !wasVisible.current)) {
      title.current?.focus();
      needsFocus.current = false;
    }
    wasVisible.current = visible;
  }, [visible, current?.id]);

  if (!visible) return null;
  const done = waiting.filter(({ id }) => skipped.includes(id)).length;
  return (
    <section className="surface focused-review" aria-label="Выборочная проверка треков">
      {current && track ? (
        <>
          <div className="row wrap focused-review-heading">
            <h3 ref={title} tabIndex={-1} aria-describedby={questionId}>
              Трек {track.track_id}
            </h3>
            <span className="muted small">Осталось {waiting.length - done}</span>
          </div>
          <p id={questionId} className="review-question">
            {question[current.reason]}
          </p>
          <FocusedReviewCard
            key={track.track_id}
            run={run}
            track={track}
            reason={current.reason}
            sideMap={sideMap}
            absent={absent}
            decisions={decisions}
            byId={byId}
            conflicts={conflicts}
            suggestion={suggestions.find((hint) => hint.track_id === current.id)}
            disabled={disabled}
            onInspect={onInspect}
            onCheckLink={onCheckLink}
            onAssign={(value) => {
              onAssign(track.track_id, value);
              needsFocus.current = true;
              setReviewed((ids) => [...ids, track.track_id]);
            }}
            onSkip={() => {
              needsFocus.current = true;
              setSkipped((ids) => [...ids, track.track_id]);
            }}
          />
        </>
      ) : (
        <div className="row wrap">
          <h3 ref={title} tabIndex={-1}>
            {order.length ? 'Выборочная проверка завершена' : 'Треков для выборочной проверки нет'}
          </h3>
          {done > 0 && (
            <button
              type="button"
              onClick={() => {
                needsFocus.current = true;
                setSkipped([]);
              }}
            >
              Вернуться к пропущенным · {done}
            </button>
          )}
        </div>
      )}
    </section>
  );
}

function FocusedReviewCard({
  run,
  track,
  reason,
  sideMap,
  absent,
  decisions,
  byId,
  conflicts,
  suggestion,
  disabled,
  onInspect,
  onCheckLink,
  onAssign,
  onSkip,
}: {
  run: AnalysisRun;
  track: Track;
  reason: FocusedTrack['reason'];
  sideMap: AnalysisRun['side_map'];
  absent: string[];
  decisions: Map<number, AnalysisAssignment>;
  byId: Map<number, Track>;
  conflicts: ReturnType<typeof identityConflicts>;
  suggestion?: IdentitySuggestion;
  disabled: boolean;
  onInspect?: (inspection: TrackInspection) => void;
  onCheckLink?: (inspection: TrackInspection) => void;
  onAssign: (value: string) => void;
  onSkip: () => void;
}) {
  const [zoomed, setZoomed] = useState(false);
  const [choose, setChoose] = useState(false);
  const [playerId, setPlayerId] = useState('');
  const pickerId = useId();
  const select = useRef<HTMLSelectElement>(null);
  const pickButton = useRef<HTMLButtonElement>(null);
  const id = track.track_id;
  const side = track.team ? sideMap[track.team] : null;
  const playable = track.role === 'player' || track.role === 'goalkeeper';
  const group = run.groups?.find((item) => item.length > 1 && item.includes(id));
  const assigned = decisions.get(id)?.player_id;
  const currentPlayer = run.context.rosters.find((person) => person.player_id === assigned);
  const hintedPlayer = run.context.rosters.find((person) => person.player_id === suggestion?.player_id);
  const blockers = conflicts.filter(({ drop }) => drop === id).map(({ keep }) => keep);
  const overlappingPlayers = new Map<string, number[]>();
  for (const [other, item] of decisions) {
    if (other !== id && item.player_id && intervalsClash(track.intervals, byId.get(other)?.intervals ?? []))
      overlappingPlayers.set(item.player_id, [...(overlappingPlayers.get(item.player_id) ?? []), other]);
  }
  const players = run.context.rosters
    .filter((person) => (!side || person.side === side) && !absent.includes(person.player_id))
    .sort((a, b) => a.display_name.localeCompare(b.display_name, 'ru'));
  const selectedBlockers = overlappingPlayers.get(playerId);
  const canConfirm = players.some((person) => person.player_id === playerId) && (!selectedBlockers || !!onInspect);
  useEffect(() => {
    if (choose) select.current?.focus();
  }, [choose]);

  return (
    <>
      <div className="row wrap muted small">
        <span className="num">
          {clock(track.intervals[0][0])}–{clock(track.intervals[track.intervals.length - 1][1])}
        </span>
        {side && <span>{run.context.teams[side].name}</span>}
        <span>{reasonText[reason]}</span>
        {reason === 'stitch' && track.review_join_s != null && <span>Стык около {clock(track.review_join_s)}</span>}
      </div>
      <div className="track-evidence focused-review-media">
        <button
          type="button"
          className="review-zoom"
          aria-pressed={zoomed}
          aria-label="Увеличить кадры"
          onClick={() => setZoomed((v) => !v)}
        >
          {zoomed ? <ZoomOut aria-hidden="true" /> : <ZoomIn aria-hidden="true" />} 2×
        </button>
        <section className="review-frames" aria-label="Кадры игрока" tabIndex={zoomed ? 0 : undefined}>
          <TrackEvidence run={run} track={track} />
        </section>
      </div>
      {(currentPlayer || hintedPlayer || suggestion?.number) && (
        <div className="row wrap small">
          {currentPlayer && <span>В разметке · {currentPlayer.display_name}</span>}
          {(hintedPlayer || suggestion?.number) && (
            <span>
              На кадрах предположительно{suggestion?.number ? ` №${suggestion.number}` : ''}
              {hintedPlayer ? ` · ${hintedPlayer.display_name}` : ''}
            </span>
          )}
        </div>
      )}
      <div className="row wrap focused-review-actions">
        <button
          ref={pickButton}
          className="primary"
          type="button"
          aria-expanded={choose}
          aria-controls={pickerId}
          disabled={disabled || !playable || !players.length}
          onClick={() => setChoose(!choose)}
        >
          Выбрать игрока
        </button>
        {onInspect && playable && (
          <button type="button" disabled={disabled} onClick={() => onInspect({ ids: [id], startMode: 'cut' })}>
            Два игрока в треке
          </button>
        )}
        <button type="button" disabled={disabled} onClick={() => onAssign('exclude')}>
          Исключить ложный трек
        </button>
        <button type="button" onClick={onSkip}>
          Пропустить
        </button>
      </div>
      <form
        id={pickerId}
        hidden={!choose}
        aria-label="Выбор игрока для трека"
        onSubmit={(event) => {
          event.preventDefault();
          if (disabled || !canConfirm) return;
          if (selectedBlockers) onInspect?.({ ids: [id], blockers: selectedBlockers });
          else onAssign(playerId);
        }}
      >
        <label className="field" htmlFor={`${pickerId}-player`}>
          Игрок из состава
        </label>
        <div className="row wrap focused-review-picker">
          <select
            id={`${pickerId}-player`}
            ref={select}
            value={playerId}
            disabled={disabled}
            required
            onChange={(event) => setPlayerId(event.target.value)}
          >
            <option value="">Выберите игрока</option>
            {players.map(({ player_id, display_name, shirt_number, side: playerSide }) => (
              <option value={player_id} key={player_id} disabled={overlappingPlayers.has(player_id) && !onInspect}>
                {shirt_number ? `№${shirt_number} · ` : ''}
                {display_name}
                {!side ? ` · ${run.context.teams[playerSide].name}` : ''}
                {overlappingPlayers.has(player_id) ? ' · пересечение' : ''}
              </option>
            ))}
          </select>
          <button className="primary" type="submit" disabled={disabled || !canConfirm}>
            {selectedBlockers ? 'Уточнить, к какому треку относится игрок' : 'Подтвердить игрока'}
          </button>
          <button
            type="button"
            onClick={() => {
              setChoose(false);
              pickButton.current?.focus();
            }}
          >
            Отмена
          </button>
        </div>
      </form>
      {(blockers.length > 0 && onInspect) || (group && onCheckLink) ? (
        <div className="row wrap">
          {blockers.length > 0 && onInspect && (
            <button type="button" disabled={disabled} onClick={() => onInspect({ ids: [id], blockers })}>
              {blockers.length === 1 ? `Сверить треки ${blockers[0]} и ${id}` : 'Сверить пересечения'}
            </button>
          )}
          {group && onCheckLink && (
            <button type="button" disabled={disabled} onClick={() => onCheckLink({ ids: [id], group })}>
              Проверить склейку
            </button>
          )}
        </div>
      ) : null}
    </>
  );
}
