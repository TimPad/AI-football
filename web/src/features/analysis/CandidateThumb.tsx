import type { AnalysisRun } from '../../api/domain';
import type { Candidate } from './candidates';
import type { LookIndex } from './similar';
import { hasThumb, TrackThumb } from './TrackThumb';

// Кадр кандидата — миниатюра его самого длинного фрагмента, у которого кадр есть (у частей разреза — из записи).
export function CandidateThumb({
  run,
  index,
  candidate,
  className,
}: {
  run: AnalysisRun;
  index: LookIndex;
  candidate: Candidate;
  className: string;
}) {
  const seconds = (id: number) => index.tracks.get(id)?.intervals.reduce((s, [a, b]) => s + b - a, 0) ?? 0;
  const id = candidate.trackIds.filter((t) => hasThumb(index.tracks.get(t))).sort((a, b) => seconds(b) - seconds(a))[0];
  const track = id != null ? index.tracks.get(id) : undefined;
  return track ? (
    <TrackThumb run={run} track={track} className={className} />
  ) : (
    <span className={`thumb-missing ${className}`}>Кадр недоступен</span>
  );
}
