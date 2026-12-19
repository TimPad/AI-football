import { useId } from 'react';
import { cellStep, heatCellOpacity, validMatrix } from './heatmap';
import './pitch.css';

export type PitchTone = 'home' | 'away' | 'neutral';
type Props = {
  cells: number[][] | null;
  lengthM: number;
  widthM: number;
  cellM?: number;
  orientation: string;
  maxSeconds: number;
  scaleLabel: string;
  label?: string;
  tone?: PitchTone;
  // Точка средней позиции в метрах тех же координат.
  markerLabel?: string | null;
  marker?: [number, number] | null;
};

const format = (value: number) => value.toLocaleString('ru-RU', { maximumFractionDigits: 1 });

// Разметка футзала в метрах; радиус штрафной ограничен фактической шириной зала.
export function PitchLines({ lengthM: l, widthM: w }: { lengthM: number; widthM: number }) {
  const mid = w / 2,
    goal = 1.5,
    r = Math.max(0, Math.min(6, (w - 2 * goal) / 2, l / 4));
  const area = (x: number, dir: 1 | -1) =>
    `M${x} ${mid - goal - r}A${r} ${r} 0 0 ${dir > 0 ? 1 : 0} ${x + dir * r} ${mid - goal}V${mid + goal}A${r} ${r} 0 0 ${dir > 0 ? 1 : 0} ${x} ${mid + goal + r}`;
  return (
    <g className="pitch-lines">
      <rect x="0" y="0" width={l} height={w} />
      <path d={`M${l / 2} 0V${w}`} />
      <circle cx={l / 2} cy={mid} r={Math.min(3, w / 4)} />
      {r > 0 && (
        <>
          <path d={area(0, 1)} />
          <path d={area(l, -1)} />
        </>
      )}
      <path d={`M0 ${mid - goal}V${mid + goal}M${l} ${mid - goal}V${mid + goal}`} className="pitch-goal" />
    </g>
  );
}

// Интенсивность задают секунды, цвет появляется после сглаживания поля плотности.
// Одинаковые пределы шкалы дают одинаковый цвет обеим командам.
const heatColors = [
  '#155641',
  '#168558',
  '#24b862',
  '#7add50',
  '#dcec42',
  '#ffe339',
  '#ffb42c',
  '#ff8226',
  '#ff5127',
  '#fa3225',
  '#d81728',
];
const channel = (offset: number) =>
  heatColors.map((hex) => Number.parseInt(hex.slice(offset, offset + 2), 16) / 255).join(' ');
const legend = heatColors.map((c, i) => c + ' ' + i * i + '%').join(', ');

export function PitchMap({
  cells,
  lengthM,
  widthM,
  cellM,
  orientation,
  maxSeconds,
  scaleLabel,
  label = 'Площадка',
  tone = 'neutral',
  marker = null,
  markerLabel,
}: Props) {
  const filterId = useId();
  const valid = validMatrix(cells);
  const title = marker ? 'Средняя позиция · ' + format(marker[0]) + ' × ' + format(marker[1]) + ' м' : null;
  const observed = !!valid && maxSeconds > 0 && valid.some((row) => row.some((v) => v > 0));
  const empty =
    !valid || !(lengthM > 0 && widthM > 0 && Number.isFinite(maxSeconds))
      ? 'Карта недоступна'
      : !observed
        ? 'Нет наблюдений'
        : null;
  if (empty)
    return (
      <div className="pitch-map pitch-empty">
        <p>{empty}</p>
      </div>
    );
  const cw = cellStep(lengthM, valid!.length, cellM),
    ch = cellStep(widthM, valid![0].length, cellM);
  return (
    <figure className={`pitch-map heat-field pitch-tone-${tone}`}>
      <svg
        viewBox={`0 0 ${lengthM} ${widthM}`}
        role="img"
        aria-label={`${label}: время наблюдения по ячейкам, ${scaleLabel}${title ? '. ' + title : ''}`}
      >
        <defs>
          <filter id={filterId} x="0%" y="0%" width="100%" height="100%" colorInterpolationFilters="sRGB">
            <feGaussianBlur stdDeviation={Math.min(cw * 0.68, ch * 0.68, widthM / 14)} edgeMode="duplicate" />
            <feColorMatrix values="0 0 0 1 0  0 0 0 1 0  0 0 0 1 0  0 0 0 0 1" />
            <feComponentTransfer>
              <feFuncR type="gamma" amplitude="1" exponent="0.5" offset="0" />
              <feFuncG type="gamma" amplitude="1" exponent="0.5" offset="0" />
              <feFuncB type="gamma" amplitude="1" exponent="0.5" offset="0" />
            </feComponentTransfer>
            <feComponentTransfer>
              <feFuncR type="table" tableValues={channel(1)} />
              <feFuncG type="table" tableValues={channel(3)} />
              <feFuncB type="table" tableValues={channel(5)} />
            </feComponentTransfer>
          </filter>
        </defs>
        <rect fill={heatColors[0]} width={lengthM} height={widthM} />
        <g filter={'url(#' + filterId + ')'}>
          <rect width={lengthM} height={widthM} fill="transparent" />
          {valid!.flatMap((row, x) =>
            row.map((seconds, y) => {
              const opacity = heatCellOpacity(seconds, maxSeconds);
              return opacity > 0 ? (
                <rect
                  key={`${x}:${y}`}
                  className="heat-cell"
                  x={x * cw}
                  y={y * ch}
                  width={Math.min(cw, lengthM - x * cw)}
                  height={Math.min(ch, widthM - y * ch)}
                  fillOpacity={opacity}
                >
                  <title>{`${format(seconds)} с`}</title>
                </rect>
              ) : null;
            }),
          )}
        </g>
        <PitchLines lengthM={lengthM} widthM={widthM} />
        {marker && (
          <g transform={'translate(' + marker.join(' ') + ')'}>
            <title>{title}</title>
            <circle className="pitch-marker" r={widthM / 17} />
            {markerLabel ? (
              <text
                textAnchor="middle"
                dominantBaseline="central"
                fontWeight="700"
                fontSize={widthM / 16}
                fill="#142721"
              >
                {markerLabel}
              </text>
            ) : (
              <circle r={widthM / 40} fill="#142721" />
            )}
          </g>
        )}
      </svg>
      <figcaption>
        <span className="pitch-legend">
          <span
            className="pitch-legend-ramp"
            aria-hidden="true"
            style={{ background: 'linear-gradient(90deg, ' + legend + ')' }}
          />
          {`0 — ${format(maxSeconds)} с · ${scaleLabel}`}
        </span>
        <span className="pitch-orientation">
          {orientation === 'camera' ? 'Как на видео · без смены сторон' : 'Ориентация не задана'}
        </span>
      </figcaption>
    </figure>
  );
}
