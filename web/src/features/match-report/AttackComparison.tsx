import type { TeamActionStats } from '../../api/domain';
import { num } from '../ratings/types';
import { ATTACK_NOTE, type AttackTeam, attackMetrics } from './attack';
import { StatCard, StatRow } from './StatBlocks';
import type { Cell, StatLine } from './stats';

const count = (value: number | null): Cell => ({ value, text: value == null ? '—' : num(value, 0) });

function attackLines(teams: Record<'home' | 'away', AttackTeam>): StatLine[] {
  const { home, away } = teams;
  const line = (key: string, label: string, cell: (t: AttackTeam) => Cell): StatLine => ({
    key,
    label,
    home: cell(home),
    away: cell(away),
    better: 'higher',
    source: 'actions',
  });
  const lines = [
    line('progressive', 'Продвигающие передачи', (t) => count(t.progressive)),
    line('third', 'Точные в финальную треть', (t) => ({
      ...count(t.third),
      note: t.thirdAttempts ? `из ${t.thirdAttempts}` : undefined,
    })),
    line('danger', 'Точные к воротам', (t) => count(t.danger)),
  ];
  if (home.circulation != null && away.circulation != null && home.tilt != null && away.tilt != null) {
    const total = home.circulation + away.circulation;
    const share = Math.round(home.tilt * 100);
    lines.push(
      line('tilt', 'Доля передач внутри финальной трети', (t) => ({
        value: t.tilt,
        text: `${t === home ? share : 100 - share} %`,
        note: `${t.circulation} из ${total}`,
      })),
    );
  }
  return lines;
}

export function AttackComparison({
  stats,
  homeName,
  awayName,
  wide,
}: {
  stats: TeamActionStats;
  homeName: string;
  awayName: string;
  wide: boolean;
}) {
  const { teams } = attackMetrics(stats);
  const known = teams.home.observed + teams.away.observed;
  if (!known) return null;
  const totals = stats.rows.find((r) => r.key === 'passes_total');
  const total =
    totals?.home.value != null && totals.away.value != null
      ? totals.home.value + totals.away.value
      : stats.pass_players.reduce((sum, p) => sum + p.total, 0);
  const source = stats.rows.find((r) => r.category === 'passes')?.source;
  const origin =
    source === 'cv_auto' ? 'Авто по видео' : source === 'cv_reviewed' ? 'Проверено по видео' : 'По разметке';
  return (
    <StatCard
      title="Продвижение мяча"
      wide={wide}
      footer={
        <>
          <span>
            {origin} · учтено передач — {known}
            {total > known && ` из ${total}`}
          </span>
          <details className="attack-method">
            <summary>Как считаем продвижение</summary>
            <p>{ATTACK_NOTE}</p>
            <p>
              Доля внутри трети показывает, сколько из всех точных передач в атакующих третях сделали игроки каждой
              команды. Обе точки передачи должны быть внутри одной трети.
            </p>
            <p>
              Нужны координаты обеих точек, направление атаки и исход. Передачи без известного автора учитываются в
              командном итоге.
            </p>
          </details>
        </>
      }
    >
      <div className="attack-sides">
        <span>{homeName}</span>
        <span>{awayName}</span>
      </div>
      {attackLines(teams).map((row) => (
        <StatRow key={row.key} line={row} />
      ))}
    </StatCard>
  );
}
