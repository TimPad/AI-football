import { type FormEvent, useState } from 'react';
import type { DraftCommand, Match, MatchEvent } from '../../api/domain';
import { kinds } from '../../api/domain';
import { Check, ErrorBox, Field } from '../../components/ui';
import { AddLineupPlayer } from '../matches/AddLineupPlayer';

type EventInput = Extract<DraftCommand, { kind: 'add_event' }>['payload']['event'];
export type EventDraft = { kind: MatchEvent['kind']; editId: string | null; values: Record<string, string> };
export function isEventDraft(v: unknown): v is EventDraft | null {
  if (v === null) return true;
  if (!v || typeof v !== 'object') return false;
  const x = v as EventDraft;
  return (
    x.kind in kinds &&
    (x.editId === null || typeof x.editId === 'string') &&
    !!x.values &&
    typeof x.values === 'object' &&
    Object.values(x.values).every((v) => typeof v === 'string')
  );
}
export function newEventDraft(kind: MatchEvent['kind'], e?: MatchEvent): EventDraft {
  const values: Record<string, string> = {
    side: 'home',
    period: '',
    elapsed_ms: '',
    player_id: '',
    assist_id: '',
    assist_known: 'false',
    own_goal: 'false',
    accumulated: 'true',
    card: 'yellow',
    outcome: 'unknown',
    attempt_number: '1',
    penalty_id: 'new',
    notes: '',
    reason: '',
  };
  if (e)
    Object.entries(e).forEach(([k, v]) => {
      values[k] = v === null ? '' : String(v);
    });
  return { kind, editId: e?.id ?? null, values };
}
export function EventForm({
  match,
  draft,
  onChange,
  onSaved,
  onLineup,
  disabled = false,
}: {
  match: Match;
  draft: EventDraft;
  onChange: (d: EventDraft) => void;
  onSaved: (d: DraftCommand) => Promise<unknown>;
  onLineup?: (d: DraftCommand) => Promise<unknown>;
  disabled?: boolean;
}) {
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const f = draft.values;
  const kind = draft.kind;
  const set = (key: string, v: string) =>
    onChange({
      ...draft,
      values: {
        ...f,
        ...(kind === 'goal' && key === 'player_id' && v && v === f.assist_id
          ? { assist_id: '', assist_known: 'false' }
          : {}),
        [key]: v,
      },
    });
  const nullable = (key: string) => (f[key] ? f[key] : null);
  const numeric = (key: string) => (f[key] !== '' && f[key] !== undefined ? Number(f[key]) : null);
  const players = (side: string) => match.lineup.filter((p) => p.side === side);
  const player = (label: string, key: string, side = f.side) => (
    <Field label={label}>
      <select value={f[key] ?? ''} onChange={(e) => set(key, e.target.value)}>
        <option value="">Неизвестен / не указан</option>
        {players(side).map((p) => (
          <option key={p.player_id} value={p.player_id}>
            {p.shirt_number ?? '—'} · {p.display_name}
          </option>
        ))}
      </select>
    </Field>
  );
  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(undefined);
    try {
      const common = {
        id: draft.editId ?? crypto.randomUUID(),
        side: f.side === 'none' ? null : (f.side as 'home' | 'away'),
        period: numeric('period'),
        elapsed_ms: numeric('elapsed_ms'),
        notes: f.notes ?? '',
        video_ms: null,
      };
      let event: EventInput;
      const related: EventInput[] = [];
      const remove: string[] = [];
      switch (kind) {
        case 'goal':
          event = {
            ...common,
            kind,
            player_id: nullable('player_id'),
            assist_id: f.own_goal === 'true' ? null : nullable('assist_id'),
            assist_known: f.own_goal === 'true' || Boolean(f.assist_id) || f.assist_known === 'true',
            own_goal: f.own_goal === 'true',
          };
          break;
        case 'foul':
          event = {
            ...common,
            kind,
            player_id: nullable('player_id'),
            victim_id: nullable('victim_id'),
            accumulated: f.accumulated === 'true',
            reason: f.reason,
          };
          break;
        case 'card':
          event = {
            ...common,
            kind,
            player_id: nullable('player_id'),
            card: f.card as 'yellow' | 'second_yellow' | 'red',
            previous_yellow_id: f.card === 'second_yellow' ? nullable('previous_yellow_id') : null,
            reason: f.reason,
          };
          break;
        case 'penalty_awarded':
          event = { ...common, kind, player_id: nullable('player_id'), reason: f.reason };
          break;
        case 'penalty_attempt': {
          const penaltyId = f.penalty_id === 'new' ? crypto.randomUUID() : f.penalty_id;
          if (f.penalty_id === 'new')
            related.push({ ...common, id: penaltyId, kind: 'penalty_awarded', player_id: null, reason: f.reason });
          const oldGoal = match.protocol.events.find((e) => e.kind === 'goal' && e.penalty_id === penaltyId);
          event = {
            ...common,
            kind,
            player_id: nullable('player_id'),
            penalty_id: penaltyId,
            outcome: f.outcome as 'goal' | 'saved' | 'off_target' | 'unknown',
          };
          if (f.outcome === 'goal')
            related.push({
              ...common,
              id: oldGoal?.id ?? crypto.randomUUID(),
              kind: 'goal',
              player_id: nullable('player_id'),
              assist_id: null,
              assist_known: true,
              own_goal: false,
              from_penalty: true,
              penalty_id: penaltyId,
            });
          else if (oldGoal) remove.push(oldGoal.id);
          break;
        }
        case 'shootout_attempt':
          event = {
            ...common,
            kind,
            period: null,
            elapsed_ms: null,
            player_id: nullable('player_id'),
            attempt_number: Number(f.attempt_number),
            outcome: f.outcome as 'goal' | 'saved' | 'off_target' | 'unknown',
          };
          break;
        case 'timeout':
          event = { ...common, kind, duration_ms: numeric('duration_ms') };
          break;
        case 'substitution':
          event = { ...common, kind, player_out_id: nullable('player_out_id'), player_in_id: nullable('player_in_id') };
          break;
        case 'stoppage':
          event = {
            ...common,
            kind,
            reason: (f.reason as 'injury' | 'technical' | 'other') || 'other',
            duration_ms: numeric('duration_ms'),
          };
          break;
        case 'period_start':
        case 'period_end':
          event = { ...common, kind, side: null, period: Number(f.period) };
          break;
      }
      await onSaved({
        kind: draft.editId ? 'replace_event' : 'add_event',
        payload: { event, related_events: related, remove_related_ids: remove },
      });
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }
  const timed = kind !== 'shootout_attempt';
  const maxPeriods =
    match.regulation.rules.periods_s.length +
    (match.regulation.rules.extra.enabled ? match.regulation.rules.extra.periods_s.length : 0);
  return (
    <form onSubmit={submit}>
      <p className="muted">
        {kind === 'goal'
          ? 'Выберите автора гола и ассистента, если они известны.'
          : 'Игрока и время можно оставить неизвестными.'}
      </p>
      {kind === 'goal' && f.own_goal !== 'true' && onLineup && (f.side === 'home' || f.side === 'away') && (
        <AddLineupPlayer key={f.side} side={f.side} match={match} disabled={disabled || busy} dispatch={onLineup} />
      )}
      <div className="form-grid">
        {!kind.startsWith('period_') && (
          <Field label="Команда события">
            <select
              value={f.side}
              onChange={(e) => {
                onChange({
                  ...draft,
                  values: {
                    ...f,
                    side: e.target.value,
                    player_id: '',
                    assist_id: '',
                    assist_known: 'false',
                    victim_id: '',
                    player_in_id: '',
                    player_out_id: '',
                    previous_yellow_id: '',
                  },
                });
              }}
            >
              <option value="home">{match.home.team.name}</option>
              <option value="away">{match.away.team.name}</option>
              {kind === 'stoppage' && <option value="none">Без команды</option>}
            </select>
          </Field>
        )}
        {['goal', 'foul', 'card', 'penalty_awarded', 'penalty_attempt', 'shootout_attempt'].includes(kind) &&
          player(kind === 'goal' ? 'Автор гола' : 'Игрок', 'player_id')}
        {kind === 'goal' && (
          <>
            {f.own_goal !== 'true' && (
              <Field label="Голевая передача">
                <select
                  value={f.assist_id || (f.assist_known === 'true' ? 'none' : '')}
                  onChange={(e) => {
                    const value = e.target.value;
                    onChange({
                      ...draft,
                      values: { ...f, assist_id: value === 'none' ? '' : value, assist_known: String(!!value) },
                    });
                  }}
                >
                  <option value="">Неизвестно</option>
                  <option value="none">Без ассиста</option>
                  {players(f.side)
                    .filter((p) => p.player_id !== f.player_id)
                    .map((p) => (
                      <option key={p.player_id} value={p.player_id}>
                        {p.shirt_number ?? '—'} · {p.display_name}
                      </option>
                    ))}
                </select>
              </Field>
            )}
            <Check
              label="Автогол (в пользу соперника)"
              checked={f.own_goal === 'true'}
              onChange={(v) => set('own_goal', String(v))}
            />
          </>
        )}
        {timed && (
          <>
            <Field label="Тайм события">
              <select
                value={f.period}
                onChange={(e) => set('period', e.target.value)}
                required={kind.startsWith('period_')}
              >
                <option value="">Неизвестен</option>
                {Array.from({ length: maxPeriods }, (_, i) => (
                  <option key={i} value={i + 1}>
                    {i + 1}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Прошедшее игровое время, секунд">
              <input
                type="number"
                step="0.001"
                min="0"
                value={f.elapsed_ms ? Number(f.elapsed_ms) / 1000 : ''}
                onChange={(e) =>
                  set('elapsed_ms', e.target.value ? String(Math.round(Number(e.target.value) * 1000)) : '')
                }
              />
            </Field>
            <button
              type="button"
              onClick={() => {
                const state = match.clock;
                const duration =
                  match.regulation.rules.periods_s[state.period - 1] ??
                  match.regulation.rules.extra.periods_s[state.period - match.regulation.rules.periods_s.length - 1];
                const current = Math.min(
                  duration * 1000,
                  state.elapsed_ms +
                    (state.phase === 'running' && state.anchor_utc_ms
                      ? Math.max(0, match.server_now_ms - state.anchor_utc_ms)
                      : 0),
                );
                onChange({ ...draft, values: { ...f, period: String(state.period), elapsed_ms: String(current) } });
              }}
            >
              Подставить ручные часы при последней синхронизации
            </button>
          </>
        )}
        {kind === 'foul' && (
          <>
            {player('Пострадавший', 'victim_id', f.side === 'home' ? 'away' : 'home')}
            <Check
              label="Накопленный фол"
              checked={f.accumulated === 'true'}
              onChange={(v) => set('accumulated', String(v))}
            />
          </>
        )}
        {kind === 'card' && (
          <>
            <Field label="Вид карточки">
              <select value={f.card} onChange={(e) => set('card', e.target.value)}>
                <option value="yellow">Жёлтая</option>
                <option value="second_yellow">Вторая жёлтая + удаление</option>
                <option value="red">Прямая красная</option>
              </select>
            </Field>
            {f.card === 'second_yellow' && (
              <Field label="Предыдущая жёлтая карточка">
                <select value={f.previous_yellow_id ?? ''} onChange={(e) => set('previous_yellow_id', e.target.value)}>
                  <option value="">Неизвестна (игрок также неизвестен)</option>
                  {match.protocol.events
                    .filter(
                      (e) =>
                        e.kind === 'card' &&
                        e.card === 'yellow' &&
                        e.side === f.side &&
                        e.player_id === (f.player_id || null),
                    )
                    .map((e) => (
                      <option key={e.id} value={e.id}>
                        Жёлтая · тайм {e.period ?? '—'} ·{' '}
                        {e.elapsed_ms === null ? 'время неизвестно' : e.elapsed_ms / 1000 + ' с'}
                      </option>
                    ))}
                </select>
              </Field>
            )}
          </>
        )}
        {kind === 'penalty_attempt' && (
          <Field label="Назначение пенальти">
            <select disabled={!!draft.editId} value={f.penalty_id} onChange={(e) => set('penalty_id', e.target.value)}>
              {!draft.editId && <option value="new">Новое назначение в этом эпизоде</option>}
              {match.protocol.events
                .filter(
                  (e) =>
                    e.kind === 'penalty_awarded' &&
                    e.side === f.side &&
                    (draft.editId ||
                      !match.protocol.events.some((a) => a.kind === 'penalty_attempt' && a.penalty_id === e.id)),
                )
                .map((e) => (
                  <option key={e.id} value={e.id}>
                    Назначение · тайм {e.period ?? '—'}
                  </option>
                ))}
            </select>
          </Field>
        )}
        {['penalty_attempt', 'shootout_attempt'].includes(kind) && (
          <Field label="Результат попытки">
            <select value={f.outcome} onChange={(e) => set('outcome', e.target.value)}>
              <option value="unknown">Неизвестен</option>
              <option value="goal">Гол</option>
              <option value="saved">Сейв</option>
              <option value="off_target">Мимо</option>
            </select>
          </Field>
        )}
        {kind === 'shootout_attempt' && (
          <Field label="Номер попытки команды">
            <input
              type="number"
              min="1"
              max="1000"
              required
              value={f.attempt_number}
              onChange={(e) => set('attempt_number', e.target.value)}
            />
          </Field>
        )}
        {kind === 'substitution' && (
          <>
            {player('Уходит с поля', 'player_out_id')}
            {player('Выходит на поле', 'player_in_id')}
          </>
        )}
        {['timeout', 'stoppage'].includes(kind) && (
          <Field label="Длительность остановки, секунд">
            <input
              type="number"
              min="0"
              step="0.001"
              value={f.duration_ms ? Number(f.duration_ms) / 1000 : ''}
              onChange={(e) =>
                set('duration_ms', e.target.value ? String(Math.round(Number(e.target.value) * 1000)) : '')
              }
            />
          </Field>
        )}
        {kind === 'stoppage' ? (
          <Field label="Причина остановки">
            <select value={f.reason || 'other'} onChange={(e) => set('reason', e.target.value)}>
              <option value="other">Другая</option>
              <option value="injury">Травма</option>
              <option value="technical">Техническая</option>
            </select>
          </Field>
        ) : (
          ['foul', 'card', 'penalty_awarded', 'penalty_attempt'].includes(kind) && (
            <Field label="Причина">
              <input value={f.reason} maxLength={2000} onChange={(e) => set('reason', e.target.value)} />
            </Field>
          )
        )}
      </div>
      <Field label="Внутреннее примечание к событию">
        <textarea value={f.notes} maxLength={4000} onChange={(e) => set('notes', e.target.value)} />
      </Field>
      <ErrorBox error={error} />
      <button className="primary" disabled={busy || disabled}>
        {draft.editId ? 'Сохранить событие' : 'Добавить событие'}
      </button>
    </form>
  );
}
