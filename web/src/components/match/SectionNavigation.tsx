import { Check } from 'lucide-react';
import type { MouseEvent } from 'react';
import { GlassHighlight, GlassSwitch } from '../GlassSwitch';
import { useSelectedStrip } from '../useSelectedStrip';
export type SectionItem = { id: string; label: string; state?: 'attention' | 'done'; steps?: SectionItem[] };
const STATE_TITLE = { attention: 'Требует внимания', done: 'Готово' } as const;

// Состояние — словами («нужно внести») или галочкой «готово», а не цветной точкой; имя ссылки не меняется.
// Разделы — одной строкой. У раздела могут быть шаги: они видны строкой ниже, только когда раздел открыт.
// Ссылка раздела ведёт на его первый шаг (id раздела совпадает с одним из шагов).
export function SectionNavigation({
  items,
  selected,
  onSelect,
  label = 'Разделы',
  href,
  matchHeader = false,
}: {
  items: SectionItem[];
  selected: string;
  onSelect: (id: string) => void;
  label?: string;
  href?: (id: string) => string;
  matchHeader?: boolean;
}) {
  const strip = useSelectedStrip<HTMLDivElement>([selected, ...items.map((i) => i.id)].join('|'));
  const open = (e: MouseEvent, id: string) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
    e.preventDefault();
    onSelect(id);
  };
  const active = items.find((i) => i.id === selected || i.steps?.some((s) => s.id === selected));
  const steps = active?.steps && active.steps.length > 1 ? active.steps : null;
  const link = (item: SectionItem) => (
    <a
      key={item.id}
      href={href?.(item.id) ?? `?tab=${item.id}`}
      aria-current={item.id === selected && !(item === active && steps) ? 'page' : undefined}
      className={item === active && steps ? 'open' : undefined}
      title={item.state ? STATE_TITLE[item.state] : undefined}
      onClick={(e) => open(e, item.id)}
    >
      {item === active && <GlassHighlight />}
      {item.label}
      {item.state === 'attention' && (
        <span className="nav-state-text" aria-hidden="true">
          нужно внести
        </span>
      )}
      {item.state === 'done' && <Check className="nav-state-done" aria-hidden="true" />}
    </a>
  );
  if (matchHeader) {
    return (
      <GlassSwitch value={selected} backdrop=".match-header" matchLabel={label}>
        {items.map(link)}
      </GlassSwitch>
    );
  }
  return (
    <nav className="section-switch" aria-label={label}>
      <div ref={strip} className="section-scroll">
        <GlassSwitch value={active?.id ?? ''} backdrop=".section-scroll">
          {items.map(link)}
        </GlassSwitch>
      </div>
      {steps && <div className="section-steps">{steps.map(link)}</div>}
    </nav>
  );
}
