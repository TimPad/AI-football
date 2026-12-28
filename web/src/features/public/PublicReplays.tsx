import './publicReplays.css';
import './match-glass.css';
import { Box } from 'lucide-react';
import { lazy, Suspense } from 'react';
import type { PublicMatch } from '../../api/domain';
import { Modal } from '../../components/ui';
import type { Glass } from '../../components/useGlass';
import { useQueryPatch } from '../navigation/useQueryPatch';

type Pack = {
  name: string;
  matches: Record<
    string,
    { protocol: string; starts: number[]; events?: Record<string, number[]>; archiveFrom?: number }
  >;
};
const pack: Pack | null =
  import.meta.env.VITE_STATIC_SITE === '1' && import.meta.env.VITE_REPLAY_PACK
    ? JSON.parse(import.meta.env.VITE_REPLAY_PACK)
    : null;
const ReplayPlayer = lazy(() => import('./ReplayPlayer'));

function published(match: PublicMatch) {
  const entry = pack?.matches[match.id];
  return entry?.starts.length && entry.protocol === match.public_protocol_id && match.status === 'ended' ? entry : null;
}

// Links are scoped to one published match and protocol. A list position is never an event ID.
export function eventReplay(match: PublicMatch, id: string, open: (n: number) => void) {
  const entry = published(match);
  const items = entry?.events?.[id]?.filter((n) => Number.isInteger(n) && n >= 1 && n <= entry.starts.length);
  if (!items?.length) return null;
  return (
    <span className="event-replays">
      {items.map((n, i) => (
        <button
          type="button"
          className="event-replay"
          key={n}
          aria-haspopup="dialog"
          aria-label={`Смотреть в 3D · повтор ${n}`}
          title={`Смотреть в 3D · повтор ${n}`}
          onClick={() => open(n)}
        >
          <Box size={15} aria-hidden="true" />
          <span>3D-повтор{items.length > 1 ? ` ${i + 1}` : ''}</span>
        </button>
      ))}
    </span>
  );
}

export function PublicReplays({ match, glass }: { match: PublicMatch; glass?: Glass }) {
  const [params, update] = useQueryPatch();
  const entry = published(match);
  if (!pack || !entry) return null;
  const number = Number(params.get('replay'));
  const open = Number.isInteger(number) && number > 0 && number <= entry.starts.length;
  const choose = (n: number) => update({ eyes: null, back: null, replay: n ? String(n) : null }, { replace: true });
  return (
    <>
      <button
        type="button"
        className="public-replays"
        data-glass-host={glass ? '' : undefined}
        aria-haspopup="dialog"
        onClick={() => choose(1)}
      >
        {glass && <glass.ControlGlass backdrop=".match-header" tinted />}
        <Box size={17} aria-hidden="true" />
        3D-повторы <span>{entry.starts.length}</span>
      </button>
      {open && (
        <Modal
          className={glass ? 'viewer-replay replay-glass' : 'viewer-replay'}
          title={`${match.home_name} — ${match.away_name}`}
          onClose={() => choose(0)}
        >
          <Suspense fallback={<p role="status">Загружаем плеер…</p>}>
            <ReplayPlayer
              glass={glass}
              root={`/assets/${pack.name}`}
              match={match.id}
              starts={entry.starts}
              archiveFrom={entry.archiveFrom}
              number={number}
              initialEyes={params.get('eyes')}
              initialBack={params.get('back')}
              choose={choose}
            />
          </Suspense>
        </Modal>
      )}
    </>
  );
}
