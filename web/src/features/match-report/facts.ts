import type { components } from '../../api/types';
import { metrics, num, reason } from '../ratings/types';

type Fact = components['schemas']['MetricFactView'];
export type StatGroup = 'summary' | 'shots' | 'passes' | 'progression' | 'defense' | 'goalkeepers' | 'movement';
export const STAT_GROUPS: { id: StatGroup; label: string }[] = [
  { id: 'summary', label: 'Главное' },
  { id: 'shots', label: 'Удары' },
  { id: 'passes', label: 'Передачи' },
  { id: 'progression', label: 'Продвижение' },
  { id: 'defense', label: 'Защита' },
  { id: 'goalkeepers', label: 'Вратари' },
  { id: 'movement', label: 'Перемещения' },
];
// Индивидуальные сохранённые факты рейтинга; командные суммы не считаются.
export const GROUP_FACTS: Record<Exclude<StatGroup, 'movement' | 'summary'>, string[]> = {
  shots: ['npg_count', 'npg_rate10', 'shots_on_target_pct'],
  passes: ['assists_count', 'assists_rate10', 'key_pass_rate10', 'pass_completion_pct', 'progression_rate10'],
  // Входы передачами считаются по координатам текущего матча, отдельно от progression_rate10.
  progression: [],
  defense: [
    'recoveries_count',
    'recoveries_rate10',
    'duel_win_pct',
    'blocks_rate10',
    'dangerous_turnover_rate10',
    'discipline_cost_rate10',
  ],
  goalkeepers: ['save_pct', 'distribution_pct'],
};
export const factLabel = (key: string) => metrics[key] ?? key;

const unresolvedKey = (key: string) => key.replace(/_pct$/, '') + '_unresolved_count';
// «18 / 23 · 78%», при нуле возможностей — причина, а не 0%.
export function formatFact(key: string, facts: Record<string, Fact>): { text: string; note: string | null } {
  const fact = facts[key];
  if (!fact) return { text: 'Нет данных', note: null };
  const unresolved = facts[unresolvedKey(key)]?.value;
  const note = unresolved ? `Неопределённых исходов: ${num(unresolved, 0)}` : null;
  if (fact.reason) return { text: reason(fact.reason), note };
  if (fact.unit === 'percent')
    return { text: `${num(fact.numerator, 0)} / ${num(fact.denominator, 0)} · ${num(fact.value, 0)}%`, note };
  return { text: num(fact.value), note };
}
