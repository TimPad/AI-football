import { useEffect, useState } from 'react';
import { api } from '../../api/client';
import type { components } from '../../api/types';
import './moment-frames.css';

type Frames = components['schemas']['MomentFrames'];

const at = (s: number) => {
  const whole = Math.floor(s);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')},${Math.floor((s - whole) * 10)}`;
};

// Кадры действия с сервера (из записи, которую обрабатывали): видно, что произошло, без своей записи и перемотки.
// Щелчок по кадру увеличивает его на всю ширину.
export function MomentFrames({ path, title, empty }: { path: string; title: string; empty: string }) {
  const [frames, setFrames] = useState<Frames | null | 'failed'>();
  const [large, setLarge] = useState<number | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    setFrames(undefined);
    setLarge(null);
    api<Frames | null>(path, { signal: controller.signal }).then(
      (value) => {
        if (!controller.signal.aborted) setFrames(value);
      },
      () => {
        if (!controller.signal.aborted) setFrames('failed');
      },
    );
    return () => controller.abort();
  }, [path]);
  const list = frames && frames !== 'failed' ? frames.frames : [];
  return (
    <figure className="moment-frames" aria-label={title} aria-busy={frames === undefined}>
      <figcaption className="muted small">{title}</figcaption>
      {frames === undefined ? (
        <ol className="loading" aria-hidden="true">
          {[0, 1].map((i) => (
            <li key={i}>
              <span className="moment-skeleton" />
            </li>
          ))}
        </ol>
      ) : !list.length ? (
        <p className="muted small">{empty}</p>
      ) : (
        <ol>
          {list.map((frame, i) => (
            <li key={frame.at_s} className={large === i ? 'large' : undefined}>
              <button
                type="button"
                className="moment-frame"
                aria-pressed={large === i}
                aria-label={`${frame.label}, ${at(frame.at_s)}${large === i ? ' — уменьшить' : ' — увеличить'}`}
                onClick={() => setLarge(large === i ? null : i)}
              >
                <img src={frame.image} alt="" />
              </button>
              <span className="muted small num">
                {frame.label} · {at(frame.at_s)}
              </span>
            </li>
          ))}
        </ol>
      )}
    </figure>
  );
}
