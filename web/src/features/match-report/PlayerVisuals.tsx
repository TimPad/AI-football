import { useState } from 'react';
import type { PublicAnalysis, TeamActionStats } from '../../api/domain';
import { cellStep, sharedHeatmapMax, validMatrix } from '../../components/pitch/heatmap';
import { PitchLines, PitchMap } from '../../components/pitch/PitchMap';
import { num } from '../ratings/types';
import { ATTACK_NOTE } from './attack';
import { ORIENTATION_NOTE } from './passes';
import { clock, heatmapCenter } from './playerCard';
import { columns, labels, type PlayerStats, thirdPasses, type ValueKey } from './playerStats';
import './player-visuals.css';
import './player-progression.css';

export function ProgressionHelp() {
  return (
    <details className="additional-stats small">
      <summary>Как считаем по игрокам</summary>
      <p className="muted">{ATTACK_NOTE}</p>
      <p className="muted">
        Если не удалось определить автора передачи или получателя мяча, сумма по игрокам может быть меньше командного
        итога.
      </p>
    </details>
  );
}

export function PlayerProgression({ player }: { player: PlayerStats }) {
  const keys = columns.progression.filter((k) => player.values[k] != null);
  if (!keys.length) return null;
  return (
    <section className="player-progression" aria-label="Продвижение мяча">
      <h3>Продвижение мяча</h3>
      <div className="card-tiles">
        {keys.map((k) => (
          <div className="card-tile" key={k}>
            <span className="muted small">{labels[k]}</span>
            <b className="num">{k === 'third' ? thirdPasses(player) : num(player.values[k], 0)}</b>
          </div>
        ))}
      </div>
      <ProgressionHelp />
    </section>
  );
}

type Axis = { label: string; value: number; max: number; unit: string; median?: number; count?: number };
const components: Record<string, string> = {
  Finishing: 'Удары',
  Creation: 'Создание',
  Defence: 'Защита',
  Security: 'Контроль',
  Discipline: 'Дисциплина',
  'GK stopping': 'Сейвы',
  'GK distribution': 'Вводы',
};
export function RoleRadar({ values }: { values: Record<string, number | null> }) {
  const axes = Object.entries(components).flatMap(([key, label]) => {
    const v = values[key];
    return v != null && Number.isFinite(v) && v >= 0 && v <= 100 ? [{ label, value: v, max: 100, unit: '' }] : [];
  });
  return <Radar axes={axes} title="Профиль по амплуа" description="Компоненты оценки за матч по шкале от 0 до 100." />;
}

const activity: [ValueKey, string, string][] = [
  ['shots', 'Удары', ''],
  ['passes', 'Передачи', ''],
  ['recoveries', 'Возвраты', ''],
  ['interceptions', 'Перехваты', ''],
  ['duels', 'Выиграно', ''],
  ['tackles', 'Отборы', ''],
  ['saves', 'Сейвы', ''],
  ['m_per_min', 'Темп', ' м/мин'],
  ['vmax_ms', 'Макс. скор.', ' м/с'],
  ['distance_m', 'Пробег', ' м'],
  ['sprints', 'Спринты', ''],
  ['hsr_m', 'Бег > 4 м/с', ' м'],
  ['blocks', 'Блоки', ''],
  ['pickups', 'Подборы', ''],
];
export function activityAxes(player: PlayerStats, peers: PlayerStats[]): Axis[] {
  return activity
    .flatMap(([key, label, unit]) => {
      const value = player.values[key];
      if (value == null || !Number.isFinite(value) || value < 0) return [];
      const sample = peers
        .map((p) => p.values[key])
        .filter((n): n is number => n != null && Number.isFinite(n) && n >= 0);
      sample.sort((a, b) => a - b);
      const n = sample.length;
      const max = sample[n - 1];
      if (n < 2 || !(max > 0)) return [];
      const median = (sample[Math.floor((n - 1) / 2)] + sample[Math.floor(n / 2)]) / 2;
      return [{ label, value, max, unit, median, count: n }];
    })
    .slice(0, 6);
}
export function ActivityRadar({ player, peers }: { player: PlayerStats; peers: PlayerStats[] }) {
  return (
    <Radar
      axes={activityAxes(player, peers)}
      title="Профиль активности"
      description="Пунктир — медиана, внешний контур — максимум среди игроков с данными за этот период."
    />
  );
}

function Radar({ axes, title, description }: { axes: Axis[]; title: string; description: string }) {
  if (axes.length < 3) return null;
  const compare = axes.every((a) => a.median != null);
  const polar = (i: number, r: number) => {
    const angle = (i * 2 * Math.PI) / axes.length;
    return [180 + r * Math.sin(angle), 136 - r * Math.cos(angle)];
  };
  const polygon = (ratio: (axis: Axis) => number) => axes.map((a, i) => polar(i, 78 * ratio(a)).join(',')).join(' ');
  return (
    <figure className="activity-chart">
      <h3>{title}</h3>
      <svg
        viewBox="0 0 360 272"
        role="img"
        aria-label={
          title + '. ' + axes.map((a) => a.label + ' ' + num(a.value) + a.unit + ' из ' + num(a.max)).join(', ')
        }
      >
        {[1, 0.75, 0.5, 0.25].map((r) => (
          <polygon className="radar-ring" key={r} points={polygon(() => r)} />
        ))}
        {axes.map((a, i) => {
          const [x, y] = polar(i, 78);
          const [tx, ty] = polar(i, 118);
          return (
            <g key={a.label}>
              <line x1="180" y1="136" x2={x} y2={y} />
              <text x={tx} y={ty - 3}>
                {a.label}
              </text>
              <text x={tx} y={ty + 14} className="axis-value">
                {num(a.value) + a.unit}
              </text>
            </g>
          );
        })}
        {compare && <polygon className="radar-median" points={polygon((a) => (a.median ?? 0) / a.max)} />}
        <polygon className="radar-shape" points={polygon((a) => a.value / a.max)} />
        {axes.map((a, i) => {
          const [x, y] = polar(i, (78 * a.value) / a.max);
          return <circle key={a.label} cx={x} cy={y} r={3.7} />;
        })}
      </svg>
      <figcaption className="small muted">{description}</figcaption>
      <details>
        <summary>Числа для сравнения</summary>
        <table>
          <caption className="sr-only">{title}</caption>
          <thead>
            <tr>
              <th scope="col">Показатель</th>
              <th scope="col">Игрок</th>
              {compare && <th scope="col">Медиана</th>}
              <th scope="col">Макс.</th>
            </tr>
          </thead>
          <tbody>
            {axes.map((a) => (
              <tr key={a.label}>
                <th scope="row">
                  {a.label}
                  {a.count && <small className="muted"> · {a.count} чел.</small>}
                </th>
                <td>{num(a.value) + a.unit}</td>
                {compare && <td>{num(a.median) + a.unit}</td>}
                <td>{num(a.max) + a.unit}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}

export function PlayerMap({
  player,
  cv,
  actions,
}: {
  player: PlayerStats;
  cv: PublicAnalysis | null;
  actions: TeamActionStats | null;
}) {
  const [average, setAverage] = useState(false);
  const { position } = player;
  const pitch = cv?.pitch as { length_m: number; width_m: number; cell_m?: number; orientation?: string } | undefined;
  const cells = validMatrix(player.metrics?.heatmap_s);
  const max = sharedHeatmapMax([cells]);
  // Геометрия ровно та же, что в PitchMap. Координаты карты передач могут быть развёрнуты.
  const center =
    pitch && cells && max > 0
      ? heatmapCenter(
          cells,
          cellStep(pitch.length_m, cells.length, pitch.cell_m),
          cellStep(pitch.width_m, cells[0].length, pitch.cell_m),
          pitch.length_m,
          pitch.width_m,
        )
      : null;
  // В одном тайме сохраняем координаты камеры и восстановленные части разрезанных треков.
  // За весь матч средняя с учётом смены ворот берётся из сети передач.
  const tactical = position && actions?.pitch && (!center || actions.period === 'all') ? position : null;
  const showHeat = !!center && !!pitch && !average;
  const point = !showHeat && tactical ? [tactical.x, tactical.y] : center;
  const size = !showHeat && tactical ? actions?.pitch : pitch;
  if (!point || !size) return null;
  const { length_m: L, width_m: W } = size;
  const { name, shirtNumber } = player.row;
  return (
    <section className="individual-map">
      {center ? (
        <div className="map-switch" role="group" aria-label="Вид карты игрока">
          <button type="button" aria-pressed={!average} onClick={() => setAverage(false)}>
            Тепловая карта
          </button>
          <button type="button" aria-pressed={average} onClick={() => setAverage(true)}>
            Средняя позиция
          </button>
        </div>
      ) : (
        <h3>Средняя позиция</h3>
      )}
      {showHeat ? (
        <PitchMap
          cells={cells}
          lengthM={L}
          widthM={W}
          cellM={pitch.cell_m}
          orientation={pitch.orientation ?? 'camera'}
          maxSeconds={max}
          scaleLabel="индивидуальная шкала"
          label={name}
          marker={center}
          markerLabel={shirtNumber}
        />
      ) : (
        <figure className="pitch-map position-field">
          <svg
            viewBox={'0 0 ' + L + ' ' + W}
            role="img"
            aria-label={'Средняя позиция · ' + name + ' · ' + num(point[0]) + ' × ' + num(point[1]) + ' м'}
          >
            <PitchLines lengthM={L} widthM={W} />
            <path
              d={'M0 ' + point[1] + 'H' + point[0] + 'V0'}
              stroke="white"
              fill="none"
              strokeWidth={0.1}
              strokeDasharray=".38 .35"
            />
            <circle cx={point[0]} cy={point[1]} r={W / 9} fill="white" opacity=".22" />
            <circle className="pitch-marker" cx={point[0]} cy={point[1]} r={W / 14} />
            <text
              x={point[0]}
              y={point[1]}
              textAnchor="middle"
              dominantBaseline="central"
              fill="#163a2c"
              fontWeight="700"
              fontSize={W / 13}
            >
              {shirtNumber || '•'}
            </text>
          </svg>
          <figcaption>
            {tactical && actions?.positions_orientation
              ? ORIENTATION_NOTE[actions.positions_orientation]
              : 'Как на видео · без смены сторон'}
          </figcaption>
        </figure>
      )}
      <div className="position-data">
        <span>
          От левого края <b>≈ {num(point[0])} м</b>
        </span>
        <span>
          От верхнего края <b>≈ {num(point[1])} м</b>
        </span>
      </div>
      <p className="muted small">
        {cv?.partial ? 'Фрагмент видео' : 'По видео'} · точка — средняя позиция по времени в кадре
        {!showHeat && tactical ? ' (' + clock(tactical.observed_s) + ')' : ''}.
        {player.metrics?.heatmap_partial && (showHeat || !tactical) && ' В карте есть пропуски.'}
      </p>
    </section>
  );
}
