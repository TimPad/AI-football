import { type ReactNode, useEffect, useRef, useState } from 'react';
import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import { GlimpseDialog } from './CandidateGlimpse';
import { baseGroups, clock, HANDOFF_S } from './candidates';
import { type PartPlayers, TrackCutForm } from './TrackCutForm';
import { TrackThumb } from './TrackThumb';

export type TrackSplit = {
  track_id: number;
  /** Один разрез — прежние клиенты; новые присылают cuts по возрастанию. */
  at_s?: number;
  cuts?: number[];
  part_player_ids?: PartPlayers;
  use_player_teams?: boolean;
};
export type TrackInspection = { ids: number[]; blockers?: number[]; group?: number[]; startMode?: 'cut' };
export type TrackTransfer = { from: number; to: number; playerId: string };
export type TrackJoin = [number, number];
type Track = AnalysisRun['tracks'][number];
type Roster = AnalysisRun['context']['rosters'];

function overlap(a: Track, b: Track) {
  return a.intervals
    .flatMap(([start, end]) => b.intervals.map(([x, y]) => [Math.max(start, x), Math.min(end, y)]))
    .find(([from, until]) => until - from > HANDOFF_S);
}

function nearbyJoins(run: AnalysisRun, track: Track, byId: Map<number, Track>) {
  const groups = baseGroups(run);
  const anchor = groups.find((group) => group.includes(track.track_id));
  if (!anchor) return [];
  const start = (t: Track) => t.intervals[0][0];
  const end = (t: Track) => t.intervals[t.intervals.length - 1][1];
  const choices: { before: Track; after: Track; gap: number }[] = [];
  for (const group of groups) {
    if (group === anchor) continue;
    for (const [left, right] of [
      [anchor, group],
      [group, anchor],
    ]) {
      const before = byId.get(left[left.length - 1]);
      const after = byId.get(right[0]);
      if (!before || !after || before.team !== track.team || after.team !== track.team || start(after) < start(before))
        continue;
      const gap = start(after) - end(before);
      // Same short handoff tolerance as analytics.track_groups.OVERLAP_S.
      if (gap >= -1) choices.push({ before, after, gap });
    }
  }
  return choices.sort((a, b) => Math.abs(a.gap) - Math.abs(b.gap));
}

export function TrackEvidence({ run, track }: { run: AnalysisRun; track: Track }) {
  const [sheetReady, setSheetReady] = useState(false);
  const base = `/api/v1/matches/${run.match_id}/analysis/runs/${run.id}`;
  return (
    <>
      <img
        hidden={!sheetReady}
        className="track-storyboard"
        src={`${base}/track-storyboards/${track.track_id}`}
        alt={`Кадры трека ${track.track_id} по времени`}
        onLoad={() => setSheetReady(true)}
      />
      {!sheetReady && <TrackThumb run={run} track={track} alt={`Кадр трека ${track.track_id}`} />}
    </>
  );
}

export function TrackSplitEditor({
  run,
  inspection,
  disabled,
  busy,
  saveBlocked,
  validation,
  assignments = [],
  playersFor,
  sourceVideo,
  onChooseVideo,
  onSplit,
  onBreakGroup,
  onJoin,
  onExcludeDuplicate,
  onSeparate,
  onTransfer,
  onClose,
}: {
  run: AnalysisRun;
  inspection: TrackInspection;
  disabled: boolean;
  busy: boolean;
  saveBlocked?: boolean;
  validation?: ReactNode;
  assignments?: AnalysisAssignment[];
  playersFor?: (track: Track) => Roster;
  sourceVideo?: File;
  onChooseVideo: (file: File) => void;
  onSplit: (split: TrackSplit) => void;
  onBreakGroup?: (ids: number[]) => void;
  onJoin?: (pair: TrackJoin) => void;
  onExcludeDuplicate?: (id: number) => void;
  onSeparate?: () => void;
  onTransfer?: (transfer: TrackTransfer) => void;
  onClose: () => void;
}) {
  const { ids, blockers = [], group = [] } = inspection;
  const trackById = new Map(run.tracks.filter((t) => t.intervals.length).map((t) => [t.track_id, t]));
  const getTracks = (tracks: number[]) => tracks.flatMap((id) => trackById.get(id) ?? []);
  const candidates = getTracks(ids);
  const others = getTracks(blockers);
  const overlaps = candidates
    .flatMap((a) =>
      others.flatMap((b) => {
        const span = overlap(a, b);
        return span ? [{ a, b, span }] : [];
      }),
    )
    .sort((a, b) => a.span[0] - b.span[0]);
  const chain = getTracks(group);
  const [pairIndex, setPairIndex] = useState(0);
  const [linkIndex, setLinkIndex] = useState(() => Math.max(0, chain.findIndex((t) => t.track_id === ids[0]) - 1));
  const hasGroup = !!onBreakGroup && chain.length > 1;
  const [groupMode, setGroupMode] = useState(hasGroup && !overlaps.length && inspection.startMode !== 'cut');
  const [breaks, setBreaks] = useState<number[]>([]);
  const [choosingJoin, setChoosingJoin] = useState(false);
  const [joinIndex, setJoinIndex] = useState('');
  const [glimpse, setGlimpse] = useState(false);
  const pair = overlaps[pairIndex] ?? overlaps[0];
  const tracks = pair ? [pair.a, pair.b] : candidates;
  const [selected, setSelected] = useState<number>();
  const track = tracks.find((item) => item.track_id === selected) ?? tracks[0];
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => heading.current?.focus(), [selected, groupMode, choosingJoin]);
  if (!track) return null;
  const link = Math.min(linkIndex, Math.max(0, chain.length - 2));
  const before = chain[link];
  const after = chain[link + 1];
  const joins = choosingJoin ? nearbyJoins(run, track, trackById) : [];
  const chosenJoin = joinIndex ? joins[Number(joinIndex)] : undefined;
  const showGroup = !choosingJoin && groupMode && hasGroup;
  const showCut = !choosingJoin && !showGroup && (!pair || selected != null);
  const comparing = !choosingJoin && !!pair && !showGroup && selected == null;
  const shown = chosenJoin
    ? [chosenJoin.before, chosenJoin.after]
    : showGroup
      ? chain.slice(link, link + 2)
      : comparing
        ? tracks
        : [track];
  const confirmed = showGroup && run.group_joins?.some(([a, b]) => a === before.track_id && b === after.track_id);
  const assignedPlayer = (id: number) => assignments.find((item) => item.track_id === id)?.player_id;
  const personFor = (id: number) => run.context.rosters.find((person) => person.player_id === assignedPlayer(id));
  const left = pair && assignedPlayer(pair.a.track_id);
  const right = pair && assignedPlayer(pair.b.track_id);
  const duplicateAssignment = !!left && left === right;
  const playerId = comparing && onTransfer && (!left || !right || duplicateAssignment) ? left || right : undefined;
  const decidingPlayer = run.context.rosters.find((person) => person.player_id === playerId);
  const unassigned = pair && [pair.a, pair.b].find((item) => !assignedPlayer(item.track_id));

  return (
    <section className="surface track-split" aria-label={showCut ? 'Разрезание трека' : 'Сравнение треков'}>
      <div className="row wrap">
        <h3 ref={heading} tabIndex={-1}>
          {choosingJoin
            ? 'Какие треки объединить?'
            : showGroup
              ? 'Склейка треков'
              : decidingPlayer
                ? `В каком треке ${decidingPlayer.display_name}?`
                : comparing
                  ? 'На кадрах разные игроки?'
                  : 'Где сменился игрок?'}
        </h3>
        <button
          type="button"
          disabled={busy}
          onClick={() => {
            if (choosingJoin) {
              setChoosingJoin(false);
              setJoinIndex('');
            } else if (!pair || comparing) onClose();
            else {
              setSelected(undefined);
              setGroupMode(false);
            }
          }}
        >
          {choosingJoin || (pair && !comparing) ? 'К сравнению' : 'Вернуться к разметке'}
        </button>
      </div>
      {hasGroup && !pair && !choosingJoin && (
        <button type="button" disabled={busy} onClick={() => setGroupMode(!showGroup)}>
          {showGroup ? 'Разрезать внутри трека' : 'Проверить склейку'}
        </button>
      )}
      {onJoin && !pair && !choosingJoin && (
        <button type="button" disabled={disabled} onClick={() => setChoosingJoin(true)}>
          Склеить с другим треком
        </button>
      )}
      {choosingJoin ? (
        joins.length ? (
          <label className="field">
            <span>Пара треков</span>
            <select value={joinIndex} disabled={busy} onChange={(e) => setJoinIndex(e.target.value)}>
              <option value="">Выберите пару</option>
              {joins.map(({ before, after }, i) => (
                <option key={`${before.track_id}:${after.track_id}`} value={i}>
                  Трек {before.track_id} → {after.track_id} · {clock(after.intervals[0][0])}
                </option>
              ))}
            </select>
          </label>
        ) : (
          <p>Нет соседних треков той же команды, которые можно объединить.</p>
        )
      ) : showGroup ? (
        <label className="field">
          <span>Какие треки сравнить</span>
          <select value={link} disabled={busy} onChange={(e) => setLinkIndex(Number(e.target.value))}>
            {chain.slice(0, -1).map((item, i) => (
              <option key={item.track_id} value={i}>
                Трек {item.track_id} → {chain[i + 1].track_id}
              </option>
            ))}
          </select>
        </label>
      ) : (
        comparing &&
        overlaps.length > 1 && (
          <label className="field">
            <span>Пара с пересечением</span>
            <select
              value={pairIndex}
              disabled={busy}
              onChange={(e) => {
                setPairIndex(Number(e.target.value));
              }}
            >
              {overlaps.map(({ a, b, span }, i) => (
                <option key={`${a.track_id}:${b.track_id}`} value={i}>
                  Треки {a.track_id} и {b.track_id} · {clock(span[0])}–{clock(span[1])}
                </option>
              ))}
            </select>
          </label>
        )
      )}
      {comparing && pair && (
        <p className="small">
          Треки пересекаются по времени · {clock(pair.span[0])}–{clock(pair.span[1])}
        </p>
      )}
      {!showCut && shown.length > 0 && (
        <button type="button" onClick={() => setGlimpse(true)}>
          Кадры {shown.length > 1 ? 'треков' : 'трека'}: начало, середина, конец
        </button>
      )}
      {glimpse && !showCut && (
        <GlimpseDialog
          run={run}
          trackIds={shown.map((item) => item.track_id)}
          title={`Кадры ${shown.length > 1 ? 'треков' : 'трека'} ${shown.map((item) => item.track_id).join(' и ')}`}
          hint="Начало, середина и конец каждого трека: виден ли один и тот же человек. Esc — закрыть."
          onClose={() => setGlimpse(false)}
        />
      )}
      {!showCut && (
        <div className="track-split-pair">
          {shown.map((item) => {
            const person = personFor(item.track_id);
            return (
              <article key={item.track_id} className="track-evidence">
                <TrackEvidence run={run} track={item} />
                <div className="track-evidence-label">
                  <b>Трек {item.track_id}</b>
                  <span>
                    {clock(item.intervals[0][0])}–{clock(item.intervals[item.intervals.length - 1][1])}
                  </span>
                </div>
                <p className="small">
                  {person
                    ? `${person.shirt_number ? `№${person.shirt_number} · ` : ''}${person.display_name}`
                    : 'Игрок не выбран'}
                </p>
                {comparing && pair && playerId && (
                  <button
                    className={!person ? 'primary' : undefined}
                    type="button"
                    disabled={disabled}
                    onClick={() =>
                      onTransfer?.({
                        from: item.track_id === pair.a.track_id ? pair.b.track_id : pair.a.track_id,
                        to: item.track_id,
                        playerId,
                      })
                    }
                  >
                    {duplicateAssignment
                      ? `Назначить треку ${item.track_id}`
                      : person
                        ? `Оставить в треке ${item.track_id}`
                        : `Перенести на трек ${item.track_id}`}
                  </button>
                )}
              </article>
            );
          })}
        </div>
      )}
      {comparing && pair && (
        <>
          {playerId ? (
            <p className="small">При переносе прежний трек останется без назначения.</p>
          ) : (
            <div className="track-compare-choice">
              {unassigned && <p className="small">У трека {unassigned.track_id} пока нет игрока.</p>}
              <button
                className="primary"
                type="button"
                disabled={busy}
                onClick={onSeparate && !disabled ? onSeparate : onClose}
              >
                Это разные игроки
              </button>
            </div>
          )}
          <details className="track-compare-tools">
            <summary>Исправить трек</summary>
            <p className="small">
              Здесь можно разделить фрагмент, в котором сменился игрок, или убрать дублирующую рамку.
            </p>
            <div className="row wrap">
              {tracks.map((item) => (
                <button
                  key={item.track_id}
                  type="button"
                  disabled={disabled}
                  onClick={() => setSelected(item.track_id)}
                >
                  Разделить трек {item.track_id}
                </button>
              ))}
              {onExcludeDuplicate &&
                tracks.map((item) => (
                  <button
                    key={item.track_id}
                    type="button"
                    disabled={disabled || saveBlocked}
                    onClick={() => onExcludeDuplicate(item.track_id)}
                  >
                    Убрать дубль трека {item.track_id}
                  </button>
                ))}
              {hasGroup && (
                <button type="button" disabled={busy} onClick={() => setGroupMode(true)}>
                  Проверить склейку
                </button>
              )}
            </div>
          </details>
        </>
      )}
      {!comparing && validation}
      {choosingJoin && chosenJoin && (
        <button
          type="button"
          className="primary"
          disabled={disabled || saveBlocked}
          onClick={() => onJoin?.([chosenJoin.before.track_id, chosenJoin.after.track_id])}
        >
          Один игрок — объединить
        </button>
      )}
      {showGroup && (
        <>
          <div className="row wrap">
            {confirmed ? (
              <span role="status">Склейка подтверждена</span>
            ) : (
              onJoin && (
                <button
                  type="button"
                  className={!breaks.length ? 'primary' : undefined}
                  disabled={disabled || saveBlocked || breaks.includes(before.track_id)}
                  onClick={() => onJoin([before.track_id, after.track_id])}
                >
                  Один игрок — объединить
                </button>
              )
            )}
            <label className="check">
              <input
                name="different-players"
                type="checkbox"
                checked={breaks.includes(before.track_id)}
                disabled={disabled}
                onChange={(e) =>
                  setBreaks(
                    e.target.checked ? [...breaks, before.track_id] : breaks.filter((id) => id !== before.track_id),
                  )
                }
              />
              На кадрах разные игроки
            </label>
            <button
              type="button"
              className={breaks.length ? 'primary' : undefined}
              disabled={disabled || saveBlocked || !breaks.length}
              onClick={() => onBreakGroup?.(breaks)}
            >
              Разъединить отмеченные треки{breaks.length > 0 ? ` · ${breaks.length}` : ''}
            </button>
          </div>
        </>
      )}
      <div className="track-cut" hidden={!showCut}>
        {showCut && (
          <>
            <h4>Раскадровка трека {track.track_id}</h4>
            <TrackCutForm
              key={`${pairIndex}:${track.track_id}`}
              intervals={track.intervals}
              frameTimes={track.review_frames}
              framesUrl={`/matches/${run.match_id}/analysis/runs/${run.id}/track-frames/${track.track_id}`}
              boxesUrl={`/matches/${run.match_id}/analysis/runs/${run.id}/track-boxes/${track.track_id}`}
              trackId={track.track_id}
              videoUrl={
                run.manifest?.source_video
                  ? `/api/v1/matches/${run.match_id}/analysis/runs/${run.id}/source-video`
                  : undefined
              }
              players={playersFor?.(track) ?? []}
              teams={run.context.teams}
              sourceVideo={sourceVideo}
              onChooseVideo={onChooseVideo}
              disabled={disabled}
              blocked={saveBlocked}
              onCut={(cuts, players) =>
                onSplit({
                  track_id: track.track_id,
                  cuts,
                  ...(players && { part_player_ids: players, use_player_teams: true }),
                })
              }
            />
          </>
        )}
      </div>
    </section>
  );
}
