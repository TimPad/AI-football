import type { ReactNode } from 'react';
import type { AnalysisAssignment } from '../../api/domain';

// Сокращение числа карточек и решения по фрагментам — разные величины.
// Ни одна из них не является оценкой точности распознавания игрока.
export function GroupingProgress({
  tracks,
  cards,
  assignments,
  children,
}: {
  tracks: number[];
  cards: number;
  assignments: AnalysisAssignment[];
  children?: ReactNode;
}) {
  if (!tracks.length) return null;
  const own = new Set(tracks);
  let assigned = 0;
  let excluded = 0;
  for (const item of assignments) {
    if (!own.has(item.track_id)) continue;
    if (item.player_id) assigned++;
    else if (item.excluded_reason?.trim()) excluded++;
  }
  const decided = assigned + excluded;
  const fewer = own.size - cards;
  const reduction = Math.round((100 * fewer) / own.size);
  return (
    <div className="grouping-progress small num">
      <div>
        <strong>Фрагментов {own.size}</strong>
        {fewer > 0 ? (
          <>
            <span> → карточек {cards}</span>
            <span className="grouping-gain" title="Сокращение числа карточек до ручных правок">
              {reduction === 0 || reduction === 100 ? `на ${fewer} меньше` : `−${reduction}%`}
            </span>
          </>
        ) : (
          <span className="muted"> · все по одному</span>
        )}
      </div>
      <div className="grouping-decisions">
        <output className="muted" aria-label="Решения по фрагментам">
          Назначено {assigned} · исключено {excluded} · осталось {own.size - decided}
        </output>
        <progress aria-label="Разобрано фрагментов команды" max={own.size} value={decided} />
      </div>
      {children}
    </div>
  );
}
