import type { ReactNode } from 'react';
import { useDarkTheme } from './Theme';
import { useGlass } from './useGlass';
import { useSelectedStrip } from './useSelectedStrip';
import './glass-switch.css';

type Props = {
  value: string;
  backdrop: string;
  vertical?: boolean;
  matchLabel?: string;
  children: ReactNode;
};

// Ссылки и кнопки остаются на месте при загрузке эффекта и смене системных настроек.
export function GlassSwitch({ value, backdrop, vertical = false, matchLabel, children }: Props) {
  const glass = useGlass();
  const strip = useSelectedStrip<HTMLDivElement>(matchLabel ? value : '');
  const dark = useDarkTheme();
  const Root = matchLabel ? 'nav' : 'div';
  return (
    <Root
      ref={strip}
      className={matchLabel ? 'section-nav' : 'glass-switch'}
      aria-label={matchLabel}
      data-orientation={vertical ? 'vertical' : 'horizontal'}
      data-glass-host={glass ? '' : undefined}
    >
      {glass && value && (
        <glass.SelectionGlass
          key={dark ? 'dark' : 'light'}
          value={value}
          orientation={vertical ? 'vertical' : 'horizontal'}
          backdrop={backdrop}
        />
      )}
      {children}
    </Root>
  );
}

export function GlassHighlight() {
  return <span aria-hidden="true" data-glass-highlight="" />;
}
