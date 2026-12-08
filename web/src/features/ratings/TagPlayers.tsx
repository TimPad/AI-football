import { onScreenAt, type Person, PlayerChoice } from './PlayerChips';
import { type Side, TAG_LABEL, TAG_ROLES, type Tag } from './tagging';

// Кто сделал выбранную отметку: игрок своей команды, у удара — ещё соперник (кто заблокировал, вратарь). Без игрока
// отбор, перехват, блок и удар в створ в оценки игроков не входят.
export function TagPlayers({
  tag,
  minute,
  lineup,
  team,
  onScreen,
  suggested = null,
  locked,
  onChange,
}: {
  tag: Tag;
  minute: string;
  lineup: Person[];
  team: (side: Side) => string;
  onScreen: Map<string, number[][]>;
  /** Игрок, подставленный по видео: у его трека мяч в момент удара-подсказки обработчика. */
  suggested?: string | null;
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
        {suggested &&
          tag.playerId === suggested &&
          ' Бьющий подставлен по видео: у его трека мяч в момент удара — проверьте.'}
        {tag.kind === 'goal' && ' Если гол есть в протоколе, автор берётся из протокола.'}
        {tag.kind === 'on_target' && ' Сейв засчитывается вратарю; не указан — вратарю на площадке по участию.'}
      </p>
    </section>
  );
}
