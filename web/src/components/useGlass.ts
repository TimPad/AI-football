import { useEffect, useState } from 'react';
import { useMedia } from './useMedia';

export type Glass = typeof import('./Glass');

// Пока модуль загружается или недоступен, работают обычные элементы управления.
export function useGlass() {
  const plain = useMedia('(forced-colors: active), (prefers-reduced-transparency: reduce)');
  const [glass, setGlass] = useState<Glass>();
  const active = !plain && typeof window.WebGL2RenderingContext !== 'undefined';
  useEffect(() => {
    if (active && !glass) void import('./Glass').then(setGlass).catch(() => {});
  }, [active, glass]);
  return active ? glass : undefined;
}
