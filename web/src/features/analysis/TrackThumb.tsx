import { useEffect, useRef, useState } from 'react';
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
  const image = useRef<HTMLImageElement>(null);
  const available = hasThumb(track) && failed !== src;
  const defer = typeof IntersectionObserver !== 'undefined';
  const [loaded, setLoaded] = useState<string>();
  useEffect(() => {
    const node = image.current;
    if (!node || !available || !defer || loaded === src) return;
    // Быстрая прокрутка мимо плитки не должна ставить чтение архива в очередь.
    let timer: number | undefined;
    const observer = new IntersectionObserver(
      (entries) => {
        window.clearTimeout(timer);
        if (entries.at(-1)?.isIntersecting) timer = window.setTimeout(() => setLoaded(src), 90);
      },
      { rootMargin: '40px' },
    );
    observer.observe(node);
    return () => {
      window.clearTimeout(timer);
      observer.disconnect();
    };
  }, [src, available, defer, loaded]);
  return available ? (
    <img
      ref={image}
      className={`track-thumb ${className}`.trim()}
      src={defer ? (loaded === src ? src : undefined) : src}
      alt={alt}
      decoding="async"
      fetchPriority="low"
      onError={() => setFailed(src)}
    />
  ) : (
    <span className={`thumb-missing ${className}`.trim()}>Кадр недоступен</span>
  );
}
