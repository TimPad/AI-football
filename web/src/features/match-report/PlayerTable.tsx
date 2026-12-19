import { useState } from 'react';
import type { MatchRatingsView, TeamActionStats } from '../../api/domain';
import { useSortable } from '../../components/sortable';
import { num, roles } from '../ratings/types';
import { factLabel, formatFact, GROUP_FACTS, STAT_GROUPS, type StatGroup } from './facts';
import type { PlayerSelection } from './model';
import { autoPasses } from './PassStats';
import { ProgressionHelp } from './PlayerVisuals';
import { MIN_PASSES_FOR_PERCENT } from './passes';
import { clock } from './playerCard';
import {
  columns,
  finishSource,
  ID_MOVEMENT_NOTE,
  labels,
  type PlayerStats,
  thirdPasses,
  type ValueKey,
} from './playerStats';

type RatingRow = MatchRatingsView['items'][number];
type Select = (s: PlayerSelection) => void;

// Сопоставляем с командными строками того же периода и источника, включая эпизоды без координат.
function coverageNote(stats: TeamActionStats | null, group: StatGroup, side: string, players: PlayerStats[]) {
  if (!stats || group === 'movement') return null;
  const counts = [
    ['passes', 'passes_total', 'передачи', 'passes'],
    ['shots', 'shots_total', 'удары', 'shots'],
    ['defense', 'interceptions', 'перехваты', 'interceptions'],
    ['goalkeepers', 'saves', 'сейвы', 'saves'],
  ] as const;
  const details = counts.flatMap(([section, rowKey, label, key]) => {
    if (section !== group && !(group === 'summary' && (key === 'passes' || key === 'shots'))) return [];
    const row = stats.rows.find((r) => r.key === rowKey);
    if (!row) return [];
    const h = row.home.value,
      a = row.away.value;
    const total = side === 'home' ? h : side === 'away' ? a : h != null && a != null ? h + a : null;
    const known = players.reduce((sum, p) => sum + (p.values[key] ?? 0), 0);
    return total != null && total > known ? [label + ' ' + known + ' из ' + total] : [];
  });
  return details.length ? 'Учтено по игрокам · ' + details.join(' · ') : null;
}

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

type TeamName = (row: { team_id?: string; side?: string | null }) => string;

function RatingTable({
  group,
  ratings,
  teamName,
  selectedId,
  onSelect,
}: {
  group: Exclude<StatGroup, 'movement' | 'summary'>;
  ratings: MatchRatingsView;
  teamName: TeamName;
  selectedId: string | null;
  onSelect: Select;
}) {
  const keys = GROUP_FACTS[group].filter((k) => ratings.items.some((r) => r.facts[k]));
  const table = useSortable<RatingRow>(
    ratings.items.filter((r) => keys.some((k) => r.facts[k])),
    {
      name: (r) => r.display_name,
      team: (r) => teamName(r),
      role: (r) => roles[r.role as keyof typeof roles] ?? r.role,
      rating: (r) => r.display_rating,
      ...Object.fromEntries(keys.map((k) => [k, (r: RatingRow) => (r.facts[k]?.reason ? null : r.facts[k]?.value)])),
    },
  );
  return (
    <div className="table-scroll player-grid" role="region" aria-label="Оценки по ролям" tabIndex={0}>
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
              <th scope="row">
                <NameButton
                  id={r.player_id}
                  name={r.display_name}
                  origin="rating"
                  onSelect={onSelect}
                  selected={r.player_id === selectedId}
                />
              </th>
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
      <p className="muted small">По амплуа за весь матч · выбранное издание рейтинга.</p>
    </div>
  );
}

type Props = {
  players: PlayerStats[];
  requested: StatGroup | null;
  ratings: MatchRatingsView | null;
  actions: TeamActionStats | null;
  teamName: TeamName;
  selectedId: string | null;
  onSelect: Select;
  onGroup: (g: StatGroup) => void;
  period: string;
  showAll: boolean;
  preliminary: boolean;
  pinned: boolean;
};
export function PlayerTable(props: Props) {
  const {
    players,
    requested,
    ratings,
    actions,
    teamName,
    selectedId,
    onSelect,
    onGroup,
    period,
    showAll,
    preliminary,
    pinned,
  } = props;
  const [side, setSide] = useState('all');
  const groups = STAT_GROUPS.map((g) => {
    const keys = columns[g.id].filter((k) => players.some((p) => p.values[k] != null));
    const facts = g.id !== 'summary' && g.id !== 'movement' ? GROUP_FACTS[g.id] : [];
    const edition =
      period === 'all' &&
      ratings?.items.some((r) =>
        facts.some((k) => r.facts[k]?.value != null || r.facts[k]?.reason === 'no_opportunities'),
      );
    return { ...g, keys, edition };
  }).filter((g) => (g.keys.length > 0 || g.edition) && (g.id !== 'summary' || g.keys.some((k) => k !== 'distance_m')));
  const movement = groups.find((g) => g.id === 'movement');
  const current = groups.find((g) => g.id === requested);
  const primary = !actions && !players.some((p) => p.values.rating != null) && movement;
  const active = showAll ? movement : (current ?? (primary || groups[0]));
  if (!active)
    return (
      <p className="muted">
        {period === 'all'
          ? 'Индивидуальные показатели пока недоступны.'
          : 'Для этого тайма нет индивидуальных показателей. Выберите весь матч.'}
      </p>
    );
  const group = active.id;
  const forEdition =
    group !== 'summary' && group !== 'movement' && active.edition && ratings ? (
      <RatingTable group={group} ratings={ratings} teamName={teamName} selectedId={selectedId} onSelect={onSelect} />
    ) : null;
  const useEdition = !!forEdition && (!active.keys.length || pinned);
  const rows = players.filter((p) => active.keys.some((k) => p.values[k] != null));
  if (group === 'summary') rows.sort((a, b) => (b.values.rating ?? -1) - (a.values.rating ?? -1));
  if (group === 'progression') rows.sort((a, b) => (b.values.progressive ?? -1) - (a.values.progressive ?? -1));
  const both = rows.some((p) => p.row.side === 'home') && rows.some((p) => p.row.side === 'away');
  const visible = both && side !== 'all' ? rows.filter((p) => p.row.side === side) : rows;
  const note = coverageNote(actions, group, both ? side : 'all', visible);
  const approximate = !!actions && autoPasses(actions);
  const matchTable = rows.length > 0 && (
    <>
      {both && (
        <div className="team-filter" role="group" aria-label="Команда игрока">
          {['all', 'home', 'away'].map((s) => (
            <button type="button" key={s} onClick={() => setSide(s)} aria-pressed={side === s}>
              {s !== 'all' && <span className={'side-dot ' + s} />}
              {s === 'all' ? 'Обе команды' : teamName({ side: s })}
            </button>
          ))}
        </div>
      )}
      <MatchTable
        key={group}
        rows={visible}
        keys={active.keys}
        teamName={teamName}
        selectedId={selectedId}
        onSelect={onSelect}
        approximate={approximate}
      />
      {note && <p className="small muted player-source">{note}</p>}
      {group === 'progression' && <ProgressionHelp />}
      {active.keys.includes('distance_m') && visible.some((p) => p.row.videoAlias && p.values.distance_m != null) && (
        <p className="small muted player-source">{ID_MOVEMENT_NOTE}</p>
      )}
      <p className="muted small player-source">
        {group === 'movement'
          ? 'По времени в кадре · перемещения не влияют на оценку.'
          : [
              group === 'summary' && finishSource(visible),
              group === 'summary' &&
                active.keys.includes('rating') &&
                (preliminary ? 'Оценка предварительная' : 'Оценка матча'),
              group === 'summary' && active.keys.includes('distance_m') && 'Дистанция по видео',
              group === 'progression' && 'Только передачи с координатами, известным исходом и направлением атаки',
              actions?.source.kind === 'cv_auto'
                ? 'Автоматически по видео · возможны пропуски'
                : actions && 'По разметке действий',
              actions &&
                actions.source.kind !== 'cv_auto' &&
                Object.values(actions.coverage).some((c) => c === 'partial') &&
                'Разметка неполная',
              group === 'passes' &&
                'Точность от ' +
                  MIN_PASSES_FOR_PERCENT +
                  ' передач с известным исходом' +
                  (approximate ? ' · ≈ оценка по видео' : ''),
            ]
              .filter(Boolean)
              .join(' · ')}
      </p>
    </>
  );
  const additional = useEdition ? matchTable : forEdition;
  return (
    <>
      {!showAll && groups.length > 1 && (
        <div className="chips player-groups" role="group" aria-label="Группа показателей">
          {groups.map((g) => (
            <button type="button" key={g.id} aria-pressed={group === g.id} onClick={() => onGroup(g.id)}>
              {g.label}
            </button>
          ))}
        </div>
      )}
      {requested && !current && !showAll && (
        <p className="muted small">
          Нет данных в разделе «{STAT_GROUPS.find((g) => g.id === requested)?.label}». Открыт раздел «{active.label}».
        </p>
      )}
      {useEdition ? forEdition : matchTable}
      {additional && (
        <details className="additional-stats" key={group}>
          <summary>{useEdition ? 'Данные матча' : 'По амплуа из рейтинга турнира'}</summary>
          {additional}
        </details>
      )}
    </>
  );
}
function MatchTable({
  rows,
  keys,
  teamName,
  selectedId,
  onSelect,
  approximate,
}: {
  rows: PlayerStats[];
  keys: ValueKey[];
  teamName: TeamName;
  selectedId: string | null;
  onSelect: Select;
  approximate: boolean;
}) {
  const table = useSortable(rows, {
    name: (p) => p.row.name,
    ...Object.fromEntries(keys.map((k) => [k, (p: PlayerStats) => p.values[k]])),
  });
  const display = (p: PlayerStats, k: ValueKey) => {
    const v = p.values[k];
    if (v == null) return '—';
    if (k === 'observed_s') return clock(v);
    if (k === 'third') return thirdPasses(p);
    if (k === 'rating')
      return (
        <b className={'player-score ' + (v >= 7 ? 'high' : v >= 6 ? 'mid' : 'low')}>{v.toFixed(1).replace('.', ',')}</b>
      );
    if (k === 'accuracy') return (approximate ? '≈' : '') + Math.round(v) + '%';
    if (k === 'accurate' && p.pass?.known) return num(v, 0) + ' / ' + num(p.pass?.known, 0);
    return num(v);
  };
  return (
    <div className="table-scroll player-grid" role="region" tabIndex={0} aria-label="Сравнение игроков">
      <table className="stat-table" aria-label="Показатели игроков">
        <thead>
          <tr>
            {table.header('name', 'Игрок', { scope: 'col' })}
            {keys.map((k) => table.header(k, labels[k], { scope: 'col' }))}
          </tr>
        </thead>
        <tbody>
          {table.rows.map((p) => {
            const r = p.row;
            return (
              <tr key={r.playerId} aria-selected={selectedId === r.playerId}>
                <th scope="row">
                  <NameButton
                    id={r.playerId}
                    name={r.name}
                    selected={r.playerId === selectedId}
                    onSelect={onSelect}
                    origin={r.cv ? 'cv' : r.sources[0]}
                  />
                  <small>
                    {r.side && <span className={'side-dot ' + r.side} />}
                    {r.shirtNumber ? '№ ' + r.shirtNumber + ' · ' : ''}
                    {teamName(r)}
                  </small>
                </th>
                {keys.map((k) => (
                  <td className="num" key={k}>
                    {display(p, k)}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
