import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import { type Candidate, decisionOf, type identityConflicts } from './candidates';
import { candidateFeature, type MatchModel, MODEL_CONFIDENCE, predict } from './matchModel';
import { clash, cosine, type LookIndex, meanLook } from './similar';
import type { IdentitySuggestion } from './understandingTypes';

// Уверенная подсказка: лучший доступный игрок обходит второго по цвету формы не меньше чем на 0,05. Замер ВШЭ Ю —
// JWH (513 фрагментов, по одному вне выборки): такая подсказка у 20% фрагментов и верна в 97%; остальные без неё.
export const QUEUE_MARGIN = 0.05;
const KEYS = '1234567890';

type Roster = AnalysisRun['context']['rosters'];
export type QueuePlayer = { id: string; label: string; key: string; own: number[]; mean: ReturnType<typeof meanLook> };

const shirt = (value: string | null | undefined) =>
  value && Number.isFinite(Number(value)) ? Number(value) : Number.POSITIVE_INFINITY;

// Игроки стороны в постоянном порядке — по номеру, без номера по имени в конце; клавиши 1–9 и 0 по этому порядку.
// Не участвовавшие в матче не показываются.
export function queuePlayers(
  index: LookIndex,
  roster: Roster,
  side: string,
  absent: string[],
  assignments: AnalysisAssignment[],
): QueuePlayer[] {
  return roster
    .filter((p) => p.side === side && !absent.includes(p.player_id))
    .sort((a, b) => shirt(a.shirt_number) - shirt(b.shirt_number) || a.display_name.localeCompare(b.display_name, 'ru'))
    .map((p, i) => {
      const own = assignments.filter((x) => x.player_id === p.player_id).map((x) => x.track_id);
      return {
        id: p.player_id,
        label: `${p.shirt_number ? `№${p.shirt_number} ` : ''}${p.display_name}`,
        key: KEYS[i] ?? '',
        own,
        mean: own.length ? meanLook(index, own) : null,
      };
    });
}

export const eventCount = (candidate: Candidate, counts: Record<number, number> = {}) =>
  candidate.trackIds.reduce((total, id) => total + (counts[id] ?? 0), 0);

type FocusReason = 'overlap' | 'stitch' | 'lineup' | 'link' | 'team' | 'events' | 'sample';
export type FocusedTrack = { id: number; reason: FocusReason };
const PRIORITY: Record<FocusReason, number> = {
  overlap: 0,
  stitch: 1,
  lineup: 2,
  link: 3,
  team: 4,
  events: 5,
  sample: 6,
};
const CANDIDATE_LIMIT = 8;
const SAMPLE_LIMIT = 3;

// Предлагаем отдельные треки. Склейка сама по себе не подтверждает, что в разных треках один человек.
export function focusedTrackOrder(
  run: AnalysisRun,
  assignments: AnalysisAssignment[],
  suggestions: IdentitySuggestion[],
  conflicts: ReturnType<typeof identityConflicts>,
): FocusedTrack[] {
  const decided = new Map(assignments.map((a) => [a.track_id, a]));
  const suggested = new Map(suggestions.map((s) => [s.track_id, s]));
  const overlaps = new Set(conflicts.map(({ drop }) => drop));
  const groups = new Map<number, number[]>();
  const mixed = new Set<number[]>();
  for (const group of run.groups ?? []) {
    for (const id of group) groups.set(id, group);
    const identities = new Set(
      group.flatMap((id) => [decided.get(id)?.player_id, suggested.get(id)?.player_id].filter(Boolean)),
    );
    if (identities.size > 1) mixed.add(group);
  }
  const ranked = run.tracks
    .flatMap((track) => {
      const id = track.track_id;
      const saved = decided.get(id);
      if (!track.intervals.length || saved?.excluded_reason != null) return [];
      const player = track.role === 'player' || track.role === 'goalkeeper';
      const hint = suggested.get(id);
      const group = groups.get(id);
      const events = run.track_event_counts?.[id] ?? 0;
      const frames = track.review_frames?.length ? 2 : track.thumb ? 1 : 0;
      let reason: FocusReason;
      if (overlaps.has(id)) reason = 'overlap';
      else if (player && track.review_join_s != null) reason = 'stitch';
      else if (
        hint?.status === 'conflict' ||
        (hint?.status === 'candidate' && hint.player_id && saved?.player_id !== hint.player_id)
      )
        reason = 'lineup';
      else if (group && mixed.has(group)) reason = 'link';
      else if (saved?.player_id) return [];
      else if (player && !track.team && frames) reason = 'team';
      else if ((player || track.role === 'unknown') && events > 0) reason = 'events';
      else if (player && track.split_from == null) reason = 'sample';
      else return [];
      return [
        {
          id,
          reason,
          group,
          frames,
          events,
          seconds: track.intervals.reduce((sum, [start, end]) => sum + end - start, 0),
        },
      ];
    })
    .sort(
      (a, b) =>
        PRIORITY[a.reason] - PRIORITY[b.reason] ||
        b.events - a.events ||
        b.frames - a.frames ||
        b.seconds - a.seconds ||
        a.id - b.id,
    );
  const seenGroups = new Set<number[]>();
  const selected = ranked.filter(({ reason, group }) => {
    if (reason === 'sample') return false;
    if (reason === 'overlap' || reason === 'stitch' || reason === 'lineup' || !group) return true;
    if (seenGroups.has(group)) return false;
    seenGroups.add(group);
    return true;
  });
  const required = selected.filter(({ reason }) => reason === 'overlap');
  const open = selected.filter(({ reason }) => reason !== 'overlap');
  const result = selected.length ? [...required, ...open.slice(0, CANDIDATE_LIMIT)] : ranked.slice(0, SAMPLE_LIMIT);
  return result.map(({ id, reason }) => ({ id, reason }));
}

// Снимок очереди: сначала участники событий, затем более длинные фрагменты.
export function queueOrder(
  candidates: Candidate[],
  team: 'A' | 'B',
  assignments: AnalysisAssignment[],
  counts?: Record<number, number>,
): string[] {
  return candidates
    .filter((c) => c.team === team && decisionOf(assignments, c.trackIds).kind === 'none')
    .sort(
      (a, b) =>
        eventCount(b, counts) - eventCount(a, counts) ||
        b.seconds - a.seconds ||
        a.span[0] - b.span[0] ||
        a.key.localeCompare(b.key),
    )
    .map((c) => c.key);
}

// Игрок недоступен, если текущая разметка перекрывает кандидата дольше допустимой передачи трека.
export const available = (index: LookIndex, player: QueuePlayer, candidate: Candidate) =>
  !player.own.length || !clash(index, player.own, candidate.trackIds);

export function confidentHint(
  index: LookIndex,
  players: QueuePlayer[],
  candidate: Candidate,
  model?: MatchModel | null,
): string | null {
  // Модель матча, если она есть и у кандидата есть признак SigLIP; иначе — отрыв по цвету.
  const x = model ? candidateFeature(index, candidate) : null;
  if (model && x) {
    const result = predict(model, x, model.classes);
    const player = players.find((p) => p.id === result?.playerId);
    return result && result.p >= MODEL_CONFIDENCE && player && available(index, player, candidate) ? player.id : null;
  }
  const look = meanLook(index, candidate.trackIds);
  if (!look) return null;
  const scored = players
    .flatMap((player) => (player.mean ? [{ player, score: cosine(player.mean, look) }] : []))
    .sort((a, b) => b.score - a.score);
  if (!scored.length) return null;
  const [best, second] = scored;
  return second && best.score - second.score >= QUEUE_MARGIN && available(index, best.player, candidate)
    ? best.player.id
    : null;
}
