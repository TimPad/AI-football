import './player-chips.css';

// Выбор игрока кнопками: номер и фамилия, игроки в кадре — первыми и с рамкой. Для разметки ударов и защиты
// и проверки передач.
export type Person = { player_id: string; display_name: string; side: string; shirt_number?: string | number | null };

// Игрок в кадре за секунду до отметки или после неё: кнопку жмут чуть позже момента, а фрагмент может оборваться.
const NEAR_S = 1;

export function onScreenAt(onScreen: Map<string, number[][]>, ms: number): Set<string> {
  const t = ms / 1000;
  const near = [...onScreen].filter(([, spans]) => spans.some(([a, b]) => a - NEAR_S <= t && t <= b + NEAR_S));
  return new Set(near.map(([id]) => id));
}

// «Швецов Данил Игоревич» → «Швецов»; заглушки состава («JWH · игрок 4») — целиком.
const shortName = (name: string) => (name.includes('·') ? name : name.split(' ')[0]);
const shirt = (p: Person) => (p.shirt_number == null || p.shirt_number === '' ? null : String(p.shirt_number));

export function PlayerChoice({
  label,
  players,
  value,
  near,
  emptyLabel,
  locked,
  onChange,
}: {
  label: string;
  players: Person[];
  value: string | null;
  near: Set<string>;
  emptyLabel: string;
  locked: boolean;
  onChange: (id: string | null) => void;
}) {
  // Сначала те, кто в кадре; дальше по номеру, без номера — в конце.
  const order = (p: Person) => [near.has(p.player_id) ? 0 : 1, Number(shirt(p) ?? 1000)];
  const sorted = [...players].sort((a, b) => {
    const [x, y] = [order(a), order(b)];
    return x[0] - y[0] || x[1] - y[1] || a.display_name.localeCompare(b.display_name, 'ru');
  });
  return (
    <fieldset className="tag-choice">
      <legend>{label}</legend>
      <div className="tag-chips">
        <button type="button" disabled={locked} aria-pressed={value === null} onClick={() => onChange(null)}>
          {emptyLabel}
        </button>
        {sorted.map((p) => (
          <button
            key={p.player_id}
            type="button"
            className={near.has(p.player_id) ? 'near' : undefined}
            disabled={locked}
            aria-pressed={value === p.player_id}
            aria-label={`${p.display_name}${shirt(p) ? `, №${shirt(p)}` : ''}${near.has(p.player_id) ? ', в кадре' : ''}`}
            title={p.display_name}
            onClick={() => onChange(p.player_id)}
          >
            {shirt(p) && <span className="num">{shirt(p)}</span>}
            {shortName(p.display_name)}
          </button>
        ))}
      </div>
    </fieldset>
  );
}
