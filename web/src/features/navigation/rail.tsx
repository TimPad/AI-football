import { Calendar, ChartColumn, ListOrdered, Settings, Trophy, Users, Video } from 'lucide-react';
import { createContext, type ReactNode, useContext, useEffect } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { GlassHighlight, GlassSwitch } from '../../components/GlassSwitch';
import { analysisQueueReturn, scheduleReturn } from './query';

// Страница задаёт контекст рейла (турнир), оболочка его показывает.
export const RailContext = createContext<(node: ReactNode) => void>(() => {});
export function useCabinetRail(node: ReactNode, deps: unknown[]) {
  const set = useContext(RailContext);
  useEffect(() => {
    set(node);
    return () => set(null);
  }, deps);
}

export const TOURNAMENT_TABS = ['table', 'matches', 'teams', 'analysis', 'ratings', 'rules', 'info'] as const;
export type TournamentTab = (typeof TOURNAMENT_TABS)[number];
// Прежние ссылки разделов, которые вошли в другие: публикация видна в списке матчей, игроки — в заявках команд.
export const LEGACY_TOURNAMENT_TABS: Record<string, TournamentTab> = {
  publication: 'matches',
  players: 'teams',
  halls: 'matches',
};
export function readTournamentTab(raw: string | null): TournamentTab {
  const value = LEGACY_TOURNAMENT_TABS[raw ?? ''] ?? raw;
  return (TOURNAMENT_TABS as readonly string[]).includes(value ?? '') ? (value as TournamentTab) : 'matches';
}

// Разделы турнира; «Настройки» — регламент и сведения о турнире.
const ITEMS: { tab: TournamentTab; label: string; icon: ReactNode; analytics?: boolean; also?: TournamentTab[] }[] = [
  { tab: 'matches', label: 'Матчи', icon: <Calendar /> },
  { tab: 'teams', label: 'Команды', icon: <Users /> },
  { tab: 'table', label: 'Таблица', icon: <ListOrdered /> },
  { tab: 'analysis', label: 'Обработка', icon: <Video />, analytics: true },
  { tab: 'ratings', label: 'Рейтинги', icon: <ChartColumn />, analytics: true },
  { tab: 'rules', label: 'Настройки', icon: <Settings />, also: ['info'] },
];

export function TournamentRail({
  id,
  name,
  active,
  analytics,
}: {
  id: string;
  name: string;
  active: TournamentTab | null;
  analytics: boolean;
}) {
  const { pathname, search, state } = useLocation();
  const selected = ITEMS.find((item) => item.tab === active || (active && item.also?.includes(active)))?.tab;
  const base = `/tournaments/${id}`;
  // У календаря и очереди разные фильтры status. Сохраняем их раздельно в истории переходов.
  const current = pathname === base ? pathname + search : null;
  const calendar = scheduleReturn(current && active === 'matches' ? current : state?.scheduleReturn, id);
  const queue = analytics
    ? analysisQueueReturn(current && active === 'analysis' ? current : state?.analysisReturn, id)
    : null;
  const back = { scheduleReturn: calendar, analysisReturn: queue };
  function destination(tab: TournamentTab) {
    if (tab === 'matches') return calendar;
    if (tab === 'analysis' && queue) return queue;
    return `${base}?tab=${tab}`;
  }
  return (
    <>
      <Link className="rail-tournament" to={calendar} state={back}>
        <Trophy />
        <span>{name}</span>
      </Link>
      <GlassSwitch value={selected ?? ''} vertical backdrop=".cabinet-rail">
        {ITEMS.filter((item) => !item.analytics || analytics).map((item) => (
          <Link
            key={item.tab}
            to={destination(item.tab)}
            state={back}
            aria-current={selected === item.tab ? 'page' : undefined}
          >
            {selected === item.tab && <GlassHighlight />}
            {item.icon}
            {item.label}
          </Link>
        ))}
      </GlassSwitch>
    </>
  );
}
