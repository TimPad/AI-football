import { type CSSProperties, type RefObject, useEffect, useRef, useState } from 'react';
import { api } from '../../api/client';
import type { components } from '../../api/types';

type TrackBoxes = components['schemas']['ReviewTrackBoxes'];
type Box = TrackBoxes['boxes'][number];
// The browser presentation timestamp can differ slightly from the decoder's stored timestamp.
const TIME_TOLERANCE = 0.002;

function boxAt(data: TrackBoxes, time: number, intervals: number[][]): Box | null {
  if (!intervals.some(([start, end]) => start - TIME_TOLERANCE <= time && time < end + TIME_TOLERANCE)) return null;
  let first = 0;
  let last = data.boxes.length;
  while (first < last) {
    const middle = Math.floor((first + last) / 2);
    if (data.boxes[middle][0] <= time + TIME_TOLERANCE) first = middle + 1;
    else last = middle;
  }
  const box = data.boxes[first - 1];
  return box && time - box[0] <= data.hold_s ? box : null;
}

export function TrackVideo({
  src,
  boxesUrl,
  trackId,
  intervals,
  videoRef,
  visibleFrame,
  onReady,
  onPosition,
  onError,
}: {
  src: string;
  boxesUrl?: string;
  trackId?: number;
  intervals: number[][];
  videoRef: RefObject<HTMLVideoElement | null>;
  visibleFrame: RefObject<number | undefined>;
  onReady: () => void;
  onPosition: (position: number) => void;
  onError: () => void;
}) {
  const [data, setData] = useState<TrackBoxes | null>();
  const [box, setBox] = useState<Box | null>(null);
  const [ratio, setRatio] = useState(16 / 9);
  const [fullscreenFailed, setFullscreenFailed] = useState(false);
  const stage = useRef<HTMLDivElement>(null);
  const canFullscreen = document.fullscreenEnabled && !!boxesUrl;

  useEffect(() => {
    if (!boxesUrl) return;
    const controller = new AbortController();
    api<TrackBoxes | null>(boxesUrl, { signal: controller.signal }).then(
      (result) => {
        if (!controller.signal.aborted) setData(result);
      },
      () => {
        if (!controller.signal.aborted) setData(null);
      },
    );
    return () => controller.abort();
  }, [boxesUrl]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    const canObserve = typeof video.requestVideoFrameCallback === 'function';
    let handle: number;
    function show(time: number) {
      setBox(data ? boxAt(data, time, intervals) : null);
    }
    const seek = () => {
      visibleFrame.current = undefined;
      setBox(null);
    };
    const sync = () => {
      if (!video.seeking && video.readyState >= 2) show(visibleFrame.current ?? video.currentTime);
    };
    const observe: VideoFrameRequestCallback = (_now, metadata) => {
      if (!video.seeking) {
        visibleFrame.current = metadata.mediaTime;
        show(metadata.mediaTime);
      }
      handle = video.requestVideoFrameCallback(observe);
    };
    video.addEventListener('seeking', seek);
    video.addEventListener('seeked', sync);
    video.addEventListener('loadeddata', sync);
    if (canObserve) handle = video.requestVideoFrameCallback(observe);
    else video.addEventListener('timeupdate', sync);
    sync();
    return () => {
      video.removeEventListener('seeking', seek);
      video.removeEventListener('seeked', sync);
      video.removeEventListener('loadeddata', sync);
      if (canObserve) video.cancelVideoFrameCallback(handle);
      else video.removeEventListener('timeupdate', sync);
      visibleFrame.current = undefined;
    };
  }, [data, intervals, videoRef, visibleFrame]);

  const [, x1, y1, x2, y2] = box ?? [0, 0, 0, 0, 0];
  return (
    <>
      {trackId !== undefined && (
        <p className="small" role={boxesUrl && data === undefined ? 'status' : undefined}>
          {!boxesUrl || data === null
            ? `Для трека ${trackId} подсветка на этом видео недоступна.`
            : data === undefined
              ? 'Загружаем рамки трека…'
              : `Жёлтая рамка показывает трек ${trackId}. Когда трек пропадает из наблюдения, рамка исчезает.`}
        </p>
      )}
      <div className="track-video-stage" ref={stage}>
        <div className="track-video-picture" style={{ '--track-video-ratio': ratio } as CSSProperties}>
          <video
            ref={videoRef}
            src={src}
            controls
            controlsList={canFullscreen ? 'nofullscreen' : undefined}
            playsInline
            muted
            preload="metadata"
            aria-label="Исходная запись матча"
            onLoadedMetadata={(e) => {
              const { videoWidth, videoHeight } = e.currentTarget;
              if (videoWidth && videoHeight) setRatio(videoWidth / videoHeight);
              onReady();
            }}
            onTimeUpdate={(e) => onPosition(e.currentTarget.currentTime)}
            onError={onError}
          />
          {box && (
            <div
              className="track-video-box"
              aria-hidden="true"
              data-label-align={x1 > 0.85 ? 'right' : undefined}
              style={{
                left: `${x1 * 100}%`,
                top: `${y1 * 100}%`,
                width: `${(x2 - x1) * 100}%`,
                height: `${(y2 - y1) * 100}%`,
              }}
            >
              <span className={y1 < 0.05 ? 'track-video-label-inside' : undefined}>Трек {trackId}</span>
            </div>
          )}
        </div>
      </div>
      {canFullscreen && (
        <button
          type="button"
          onClick={() => {
            void stage.current?.requestFullscreen().catch(() => setFullscreenFailed(true));
          }}
        >
          Видео во весь экран
        </button>
      )}
      {fullscreenFailed && <p role="status">Браузер не открыл полноэкранный режим.</p>}
    </>
  );
}
