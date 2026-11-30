import type { MatchRatingsView, PublicAnalysis } from '../../api/domain';
import { useSortable } from '../../components/sortable';
import { num, roles } from '../ratings/types';
import { factLabel, formatFact, GROUP_FACTS, MOVEMENT, type StatGroup } from './facts';
import type { PlayerSelection } from './model';

type RatingRow = MatchRatingsView['items'][number];
type Select = (s: PlayerSelection) => void;

function NameButton({
  id,
  name,
  origin,
  onSelect,
  selected,
}: {
  id: string;
  name: string;
  origin: PlayerSelection['origin'];
  onSelect: Select;
  selected: boolean;
}) {
  return (
    <button className="link-button" aria-pressed={selected} onClick={() => onSelect({ playerId: id, origin })}>
      {name}
    </button>
  );
}

// Строки — по UUID игрока и роли; номер и имя только подписи.
export function PlayerTable({
  group,
  ratings,
  cv,
  teamName,
  selectedId,
  onSelect,
}: {
  group: StatGroup;
  ratings: MatchRatingsView | null;
  cv: PublicAnalysis | null;
  teamName: (row: { team_id?: string; side?: string | null }) => string;
  selectedId: string | null;
  onSelect: Select;
}) {
  if (group === 'movement') {
    if (!cv) return <p className="muted">Перемещения появятся после публикации видеоанализа.</p>;
    return <MovementTable cv={cv} teamName={teamName} selectedId={selectedId} onSelect={onSelect} />;
  }
  if (!ratings)
    return (
      <p className="muted">Показатели этой группы берутся из опубликованных оценок; издание ещё не опубликовано.</p>
    );
  return (
    <RatingTable group={group} ratings={ratings} teamName={teamName} selectedId={selectedId} onSelect={onSelect} />
  );
}

type TeamName = (row: { team_id?: string; side?: string | null }) => string;

function MovementTable({
  cv,
  teamName,
  selectedId,
  onSelect,
}: {
  cv: PublicAnalysis;
  teamName: TeamName;
  selectedId: string | null;
  onSelect: Select;
}) {
  type Row = PublicAnalysis['players'][number];
  const table = useSortable<Row>(cv.players, {
    number: (p) => (p.shirt_number == null ? null : Number(p.shirt_number)),
    name: (p) => p.display_name,
    team: (p) => teamName(p),
    ...Object.fromEntries(MOVEMENT.map((m) => [m.key, (p: Row) => p.metrics[m.key] as number | null | undefined])),
  });
  return (
    <div className="table-scroll">
      <table className="stat-table" aria-label="Показатели игроков">
        <thead>
          <tr>
            {table.header('number', '#')}
            {table.header('name', 'Игрок')}
            {table.header('team', 'Команда')}
            {MOVEMENT.map((m) => table.header(m.key, m.label))}
          </tr>
        </thead>
        <tbody>
          {table.rows.map((p) => (
            <tr key={p.player_id} aria-selected={p.player_id === selectedId}>
              <td className="num">{p.shirt_number ?? '—'}</td>
              <td>
                <NameButton
                  id={p.player_id}
                  name={p.display_name}
                  origin="cv"
                  onSelect={onSelect}
                  selected={p.player_id === selectedId}
                />
              </td>
              <td>{teamName(p)}</td>
              {MOVEMENT.map((m) => (
                <td key={m.key} className="num">
                  {num(p.metrics[m.key])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">Физическая работа относится к наблюдаемому видео; вес в оценке 0.</p>
    </div>
  );
}

function RatingTable({
  group,
  ratings,
  teamName,
  selectedId,
  onSelect,
}: {
  group: Exclude<StatGroup, 'movement'>;
  ratings: MatchRatingsView;
  teamName: TeamName;
  selectedId: string | null;
  onSelect: Select;
}) {
  const keys = GROUP_FACTS[group];
  const table = useSortable<RatingRow>(ratings.items, {
    name: (r) => r.display_name,
    team: (r) => teamName(r),
    role: (r) => roles[r.role as keyof typeof roles] ?? r.role,
    rating: (r) => r.display_rating,
    ...Object.fromEntries(keys.map((k) => [k, (r: RatingRow) => (r.facts[k]?.reason ? null : r.facts[k]?.value)])),
  });
  return (
    <div className="table-scroll">
      <table className="stat-table" aria-label="Показатели игроков">
        <thead>
          <tr>
            {table.header('name', 'Игрок')}
            {table.header('team', 'Команда')}
            {table.header('role', 'Роль')}
            {keys.map((k) => table.header(k, factLabel(k)))}
            {table.header('rating', 'Оценка')}
          </tr>
        </thead>
        <tbody>
          {table.rows.map((r: RatingRow) => (
            <tr key={`${r.player_id}:${r.role}`} aria-selected={r.player_id === selectedId}>
              <td>
                <NameButton
                  id={r.player_id}
                  name={r.display_name}
                  origin="rating"
                  onSelect={onSelect}
                  selected={r.player_id === selectedId}
                />
              </td>
              <td>{teamName(r)}</td>
              <td>{roles[r.role as keyof typeof roles] ?? r.role}</td>
              {keys.map((k) => {
                const f = formatFact(k, r.facts);
                return (
                  <td key={k} className="num">
                    {f.text}
                    {f.note && <small>{f.note}</small>}
                  </td>
                );
              })}
              <td className="num strong">{r.display_rating == null ? '—' : r.display_rating.toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">
        Значения — сохранённые факты выбранного издания по роли игрока. Неизвестное не превращается в ноль.
      </p>
    </div>
  );
}
