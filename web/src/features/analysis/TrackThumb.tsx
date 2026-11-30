import { useState } from 'react';
import type { AnalysisRun } from '../../api/domain';

type Track = AnalysisRun['tracks'][number];

// Кадр есть у трека из пакета и у части разреза: её миниатюру сервер вырезает из записи (без записи — 404).
export const hasThumb = (track: Pick<Track, 'thumb' | 'split_from'> | undefined) =>
  !!track && (!!track.thumb || track.split_from != null);

export function TrackThumb({
  run,
  track,
  className = '',
  alt = `Фрагмент ${track.track_id}`,
}: {
  run: AnalysisRun;
  track: Track;
  className?: string;
  alt?: string;
}) {
  const src = `/api/v1/matches/${run.match_id}/analysis/runs/${run.id}/thumbs/${track.track_id}`;
  const [failed, setFailed] = useState<string | null>(null);
  return hasThumb(track) && failed !== src ? (
    <img className={`track-thumb ${className}`.trim()} src={src} alt={alt} onError={() => setFailed(src)} />
  ) : (
    <span className={`thumb-missing ${className}`.trim()}>Кадр недоступен</span>
  );
}
