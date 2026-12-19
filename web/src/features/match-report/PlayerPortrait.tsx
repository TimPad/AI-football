import { ZoomIn, ZoomOut } from 'lucide-react';
import { useState } from 'react';

// Загружаем один и тот же кадр для обоих размеров только при открытии карточки.
// Пока изображение не загрузилось, кнопка не занимает место и не участвует в навигации по Tab.
export function PlayerPortrait({ src, name }: { src: string; name: string }) {
  const [state, setState] = useState<'loading' | 'small' | 'large' | 'error'>('loading');
  if (state === 'error') return null;
  const expanded = state === 'large';
  const Zoom = expanded ? ZoomOut : ZoomIn;
  return (
    <button
      type="button"
      className="player-portrait"
      hidden={state === 'loading'}
      disabled={state === 'loading'}
      aria-expanded={state === 'loading' ? undefined : expanded}
      aria-label={expanded ? 'Уменьшить кадр из матча' : 'Увеличить кадр из матча'}
      onClick={() => setState(expanded ? 'small' : 'large')}
      onKeyDown={(e) => {
        if (expanded && e.key === 'Escape') {
          e.preventDefault();
          e.stopPropagation();
          setState('small');
        }
      }}
    >
      <span className="portrait-photo">
        <img
          src={src}
          alt={`${name} · кадр из матча`}
          width={160}
          height={160}
          onLoad={() => setState('small')}
          onError={() => setState('error')}
        />
        <Zoom className="portrait-zoom" aria-hidden="true" size={22} />
      </span>
      Кадр из матча
    </button>
  );
}
