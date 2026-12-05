import { useLayoutEffect, useRef } from 'react';

// Centre only the strip. scrollIntoView would also move the page away from the score.
export function useSelectedStrip<T extends HTMLElement>(key: string) {
  const ref = useRef<T>(null);
  useLayoutEffect(() => {
    const strip = ref.current;
    if (!key || !strip) return;
    const align = () => {
      if (strip.scrollWidth <= strip.clientWidth) return;
      const active = strip.querySelector<HTMLElement>(
        '[aria-current="step"], [aria-current="page"], [aria-pressed="true"], .open',
      );
      if (!active) return;
      const a = active.getBoundingClientRect();
      const s = strip.getBoundingClientRect();
      strip.scrollLeft += a.left + a.width / 2 - s.left - s.width / 2;
    };
    align();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(align);
    observer.observe(strip);
    return () => observer.disconnect();
  }, [key]);
  return ref;
}
