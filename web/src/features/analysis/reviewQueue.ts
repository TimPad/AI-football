import type { AnalysisAssignment, AnalysisOverview, AnalysisRun } from '../../api/domain';

export type JobResult = 'not_uploaded' | 'review' | 'confirmed';
export const JOB_LABEL: Record<JobResult, string> = {
  not_uploaded: 'Результат не загружен',
  review: 'На проверке',
  confirmed: 'Подтверждён',
};

// Статус задания — только по его собственным импортам; телеметрии внешней программы нет.
export function jobResultState(jobId: string, runs: AnalysisOverview['runs']): JobResult {
  const own = runs.filter((r) => r.job_id === jobId);
  return own.some((r) => r.status === 'confirmed') ? 'confirmed' : own.length ? 'review' : 'not_uploaded';
}

type TrackState = 'unassigned' | 'assigned' | 'excluded';
export type TrackFilter = 'all' | TrackState | 'split-home' | 'split-away';
export const TRACK_FILTERS: { id: TrackFilter; label: string }[] = [
  { id: 'unassigned', label: 'Не назначены' },
  { id: 'assigned', label: 'Назначены' },
  { id: 'excluded', label: 'Исключены' },
  { id: 'split-home', label: 'После разделения · хозяева' },
  { id: 'split-away', label: 'После разделения · гости' },
  { id: 'all', label: 'Все' },
];
export function trackState(assignments: readonly AnalysisAssignment[], trackId: number): TrackState {
  return statusOf(assignments.find((x) => x.track_id === trackId));
}

function statusOf(a: AnalysisAssignment | undefined): TrackState {
  return a?.player_id ? 'assigned' : a && a.excluded_reason != null ? 'excluded' : 'unassigned';
}

function filteredIds(run: AnalysisRun, filter: TrackFilter, assignments: readonly AnalysisAssignment[]) {
  if (filter === 'all') return run.tracks.map((t) => t.track_id);
  const decisions = new Map(assignments.map((a) => [a.track_id, a]));
  const split = filter === 'split-home' || filter === 'split-away';
  const ids = run.tracks
    .filter((t) => {
      const status = statusOf(decisions.get(t.track_id));
      if (!split) return status === filter;
      return status === 'unassigned' && t.split_from != null && t.team && filter === `split-${run.side_map[t.team]}`;
    })
    .map((t) => t.track_id);
  return split ? ids.sort((a, b) => b - a) : ids;
}

// Фильтр и страница меняют только видимость; полный набор назначений хранит черновик.
export function visibleTrackIds(
  run: AnalysisRun,
  filter: TrackFilter,
  page: number,
  pageSize: number,
  assignments: readonly AnalysisAssignment[] = run.assignments,
): number[] {
  const ids = filteredIds(run, filter, assignments);
  const start = Math.max(0, page - 1) * pageSize;
  return ids.slice(start, start + pageSize);
}
export function filteredCount(
  run: AnalysisRun,
  filter: TrackFilter,
  assignments: readonly AnalysisAssignment[] = run.assignments,
) {
  return filteredIds(run, filter, assignments).length;
}
