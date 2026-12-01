import { type Side, TAG_LABEL, TAG_ROLES, type Tag } from './tagging';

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

function PlayerChoice({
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

// Кто сделал выбранную отметку: игрок своей команды, у удара — ещё соперник (кто заблокировал, вратарь). Без игрока
// отбор, перехват, блок и удар в створ в оценки игроков не входят.
export function TagPlayers({
  tag,
  minute,
  lineup,
  team,
  onScreen,
  locked,
  onChange,
}: {
  tag: Tag;
  minute: string;
  lineup: Person[];
  team: (side: Side) => string;
  onScreen: Map<string, number[][]>;
  locked: boolean;
  onChange: (patch: Partial<Tag>) => void;
}) {
  const role = TAG_ROLES[tag.kind];
  const rival: Side = tag.side === 'home' ? 'away' : 'home';
  const near = onScreenAt(onScreen, tag.ms);
  return (
    <section className="tag-detail" aria-label="Кто сделал отметку">
      <h3>
        <span className="num">{minute}</span> · {TAG_LABEL[tag.kind]} · {team(tag.side)}
      </h3>
      <PlayerChoice
        label={`${role.own} · ${team(tag.side)}`}
        players={lineup.filter((p) => p.side === tag.side)}
        value={tag.playerId}
        near={near}
        emptyLabel="Не указан"
        locked={locked}
        onChange={(playerId) => onChange({ playerId })}
      />
      {role.opponent && (
        <PlayerChoice
          label={`${role.opponent} · ${team(rival)}`}
          players={lineup.filter((p) => p.side === rival)}
          value={tag.opponentId}
          near={near}
          emptyLabel={tag.kind === 'on_target' ? 'Вратарь на площадке' : 'Не указан'}
          locked={locked}
          onChange={(opponentId) => onChange({ opponentId })}
        />
      )}
      <p className="muted small">
        {near.size
          ? 'Первыми — игроки, которые в этот момент в кадре (по разметке видео).'
          : 'Кто в этот момент в кадре, неизвестно: фрагменты рядом не размечены.'}
        {tag.kind === 'goal' && ' Если гол есть в протоколе, автор берётся из протокола.'}
        {tag.kind === 'on_target' && ' Сейв засчитывается вратарю; не указан — вратарю на площадке по участию.'}
      </p>
    </section>
  );
}
