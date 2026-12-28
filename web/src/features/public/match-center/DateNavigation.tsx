import { CalendarDays, ChevronLeft, ChevronRight } from 'lucide-react';
import type { ComponentType } from 'react';
import { ZONE } from '../../../components/match/MatchRow';
import { useSelectedStrip } from '../../../components/useSelectedStrip';
import { localDay, shiftDay } from '../../matches/timezone';

export { ZONE };
export const today = () => localDay(new Date().toISOString(), ZONE);
export function DateNavigation({
  day,
  onDayChange,
  Glass,
}: {
  day: string;
  onDayChange: (d: string) => void;
  Glass?: ComponentType<{ track?: boolean }>;
}) {
  const strip = useSelectedStrip<HTMLDivElement>(day);
  const current = today();
  const date = new Date(day + 'T12:00:00Z');
  const month = new Intl.DateTimeFormat('ru-RU', { month: 'long', timeZone: 'UTC' }).format(date);
  const label = `${month[0].toUpperCase()}${month.slice(1)} ${day.slice(0, 4)}`;
  const host = Glass ? '' : undefined;
  return (
    <div className={Glass ? 'center-dates calendar-glass' : 'center-dates'}>
      <div className="center-date-head">
        <h2>{label}</h2>
        <button type="button" data-glass-host={host} onClick={() => onDayChange(today())}>
          {Glass && <Glass />}
          Сегодня
        </button>
        <label className="center-date-picker" data-glass-host={host}>
          {Glass && <Glass />}
          <CalendarDays />
          <span className="sr-only">Выбрать дату</span>
          <input
            type="date"
            aria-label="Дата матчей"
            value={day}
            onChange={(e) => {
              if (e.target.value) onDayChange(e.target.value);
            }}
          />
        </label>
      </div>
      <div className="center-date-strip">
        <button
          type="button"
          data-glass-host={host}
          className="icon-button"
          aria-label="Предыдущий день"
          onClick={() => onDayChange(shiftDay(day, -1))}
        >
          {Glass && <Glass />}
          <ChevronLeft />
        </button>
        <div ref={strip} className="center-date-days" data-glass-host={host}>
          {Glass && <Glass track />}
          {Array.from({ length: 7 }, (_, i) => shiftDay(day, i - 3)).map((d) => (
            <button
              type="button"
              key={d}
              aria-current={d === current ? 'date' : undefined}
              aria-pressed={day === d}
              onClick={() => onDayChange(d)}
            >
              <span>{new Intl.DateTimeFormat('ru-RU', { weekday: 'short' }).format(new Date(d + 'T12:00:00Z'))}</span>
              <b>{Number(d.slice(-2))}</b>
            </button>
          ))}
        </div>
        <button
          type="button"
          data-glass-host={host}
          className="icon-button"
          aria-label="Следующий день"
          onClick={() => onDayChange(shiftDay(day, 1))}
        >
          {Glass && <Glass />}
          <ChevronRight />
        </button>
      </div>
    </div>
  );
}
// Полоса игровых дней турнира или команды: те же кнопки, что в календаре главной.
// Системный выбор даты — только по иконке календаря; выбранный так день тоже встаёт в полосу.
export function GameDays({
  days,
  day,
  onChange,
  allowAll = false,
}: {
  days: string[];
  day: string;
  onChange: (d: string | null) => void;
  allowAll?: boolean;
}) {
  const shown = [...new Set(day ? [...days, day] : days)].sort();
  const strip = useSelectedStrip<HTMLDivElement>([day, ...shown].join('|'));
  const month = (d: string) =>
    new Intl.DateTimeFormat('ru-RU', { month: 'short' }).format(new Date(d + 'T12:00:00Z')).replace('.', '');
  return (
    <div className="game-days">
      <div ref={strip} className="center-date-days" role="group" aria-label="Дни матчей">
        {allowAll && (
          <button type="button" aria-pressed={!day} onClick={() => onChange(null)}>
            <span>все</span>
            <b>дни</b>
          </button>
        )}
        {shown.map((d) => (
          <button
            type="button"
            key={d}
            aria-pressed={day === d}
            aria-label={new Intl.DateTimeFormat('ru-RU', { day: 'numeric', month: 'long', weekday: 'long' }).format(
              new Date(d + 'T12:00:00Z'),
            )}
            onClick={() => onChange(d)}
          >
            <span>{new Intl.DateTimeFormat('ru-RU', { weekday: 'short' }).format(new Date(d + 'T12:00:00Z'))}</span>
            <b>{Number(d.slice(-2))}</b>
            <span>{month(d)}</span>
          </button>
        ))}
      </div>
      <label className="center-date-picker">
        <CalendarDays />
        <span className="sr-only">Выбрать дату</span>
        <input type="date" aria-label="Дата" value={day} onChange={(e) => onChange(e.target.value || null)} />
      </label>
    </div>
  );
}
