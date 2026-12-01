import { type KeyboardEvent, useEffect, useRef, useState } from 'react';
import { api } from '../../api/client';
import type { components } from '../../api/types';
import { PassMap } from '../../components/pitch/PassMap';
import { Loading, useLoad } from '../../components/ui';
import { useDraft } from '../protocol/drafts';
import { CommandStatus, useRatingCommand } from './commands';
import { MomentFrames } from './MomentFrames';
import { onScreenAt, type Person, PlayerChoice } from './PlayerChips';
import type { Action, ActionDoc, Actions, ActionsVersion } from './types';
import './pass-review.css';

type Review = 'auto' | 'checked';
type Draft = { revision: number; matchRevision: number; document: ActionDoc };
type Filter = 'unchecked' | 'all' | 'failure';
type Side = 'home' | 'away';
type Outcome = 'accurate' | 'inaccurate' | 'none';
type Moments = components['schemas']['RunMoments'];
const OUTCOMES: [Outcome, string, string][] = [
  ['accurate', 'Точная', '1'],
  ['inaccurate', 'Неточная', '2'],
  ['none', 'Не передача', 'X'],
];
const outcomeOf = (a: Action): Outcome | null =>
  a.decision === 'rejected' ? 'none' : a.success === true ? 'accurate' : a.success === false ? 'inaccurate' : null;

function validDraft(v: unknown): v is Draft {
  const d = v as Draft;
  return (
    !!d &&
    Number.isInteger(d.revision) &&
    Number.isInteger(d.matchRevision) &&
    !!d.document &&
    Array.isArray(d.document.actions) &&
    d.document.actions.every((a) => a && typeof a.id === 'string' && typeof a.kind === 'string')
  );
}

// У автоматической версии, сохранённой до поля проверки, передачи считаются непроверенными.
const reviewOf = (a: Action, auto: boolean): Review | null =>
  (a.review as Review | null | undefined) ?? (auto && a.kind === 'pass' ? 'auto' : null);

const clock = (ms: number | null | undefined, video: boolean) => {
  if (ms == null) return '—';
  if (!video) return `${Math.floor(ms / 60000) + 1}'`;
  const s = Math.floor(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
};
const outcomeText = (a: Action) =>
  a.success === true ? 'точная' : a.success === false ? 'неточная' : 'исход неизвестен';
const statusText = (a: Action) =>
  a.review === 'auto' ? 'не проверена' : a.decision === 'rejected' ? 'не передача' : 'проверена';

// Проверка передач из видео: исход (точная, неточная, не передача), кто отдал и кому; у неточной — кому хотел отдать
// и кто из соперников забрал мяч (это его перехват в рейтинге матча).
// Кадры передачи и запись матча берутся с сервера (запись, которую обрабатывали); без неё запись можно открыть
// с компьютера — файл никуда не уходит, время передач из видео — время этого файла.
export function PassReview({
  matchId,
  actorId,
  selectedRunId,
  teams,
  onSaved,
}: {
  matchId: string;
  actorId: string;
  selectedRunId?: string;
  /** Названия команд для подписей выбора игрока. */
  teams?: Record<Side, string>;
  onSaved?: () => void;
}) {
  const suffix = selectedRunId ? `?run_id=${encodeURIComponent(selectedRunId)}` : '';
  const state = useLoad(() => api<Actions>(`/matches/${matchId}/performance-actions${suffix}`), matchId + suffix);
  if (!state.data) return <Loading error={state.error} retry={state.reload} />;
  const current = state.data.current;
  const auto = !!current?.auto;
  if (!current || !current.document.actions.some((a) => a.kind === 'pass' && reviewOf(a, auto) !== null)) return null;
  return (
    <PassReviewForm
      key={current.revision}
      value={state.data}
      selectedRunId={selectedRunId}
      actorId={actorId}
      teams={teams ?? { home: 'Хозяева', away: 'Гости' }}
      onSaved={() => {
        state.reload();
        onSaved?.();
      }}
    />
  );
}

function PassReviewForm({
  value,
  actorId,
  selectedRunId,
  teams,
  onSaved,
}: {
  value: Actions;
  actorId: string;
  selectedRunId?: string;
  teams: Record<Side, string>;
  onSaved: () => void;
}) {
  const current = value.current!;
  const scope = selectedRunId ? `${value.match_id}:${selectedRunId}` : value.match_id;
  const auto = !!current.auto;
  const draft = useDraft<Draft>(
    `aifootball:pass-review:${actorId}:${scope}`,
    {
      revision: value.revision,
      matchRevision: value.match_revision,
      document: {
        ...current.document,
        actions: current.document.actions.map((a) => ({ ...a, review: reviewOf(a, auto) })),
      },
    },
    validDraft,
  );
  const command = useRatingCommand<ActionsVersion>(`aifootball:pass-review-command:${actorId}:${scope}`, () => {
    draft.clear();
    onSaved();
  });
  const doc = draft.value.document;
  const stale = draft.value.revision !== value.revision || draft.value.matchRevision !== value.match_revision;
  const locked = command.locked || draft.corrupt || stale;
  const video = doc.clock_basis === 'video';
  const lineup = value.lineup as Person[];
  const person = (id: string | null | undefined) => lineup.find((p) => p.player_id === id);
  const name = (id: string | null | undefined) => (id ? (person(id)?.display_name ?? 'Игрок') : null);
  const passes = doc.actions
    .filter((a) => a.kind === 'pass' && a.review != null)
    .sort((a, b) => (a.start_ms ?? 0) - (b.start_ms ?? 0));
  const checked = passes.filter((a) => a.review === 'checked').length;
  const [filter, setFilter] = useState<Filter>('unchecked');
  const [selected, setSelected] = useState<string | null>(
    () => passes.find((a) => a.review === 'auto')?.id ?? passes[0]?.id ?? null,
  );
  const shown = passes.filter((a) =>
    filter === 'unchecked'
      ? a.review === 'auto' || a.id === selected
      : filter === 'failure'
        ? a.success === false
        : true,
  );
  const pass = passes.find((a) => a.id === selected) ?? null;
  const side = pass?.side ?? null;
  const rival: Side = side === 'home' ? 'away' : 'home';
  const mates = lineup.filter((p) => p.side === side);
  const rivals = lineup.filter((p) => p.side === rival);
  const runId = doc.clock_basis === 'video' ? doc.source_analysis_run_id : null;
  const runPath = runId ? `/matches/${value.match_id}/analysis/runs/${runId}` : null;
  // Кто когда в кадре — по разметке видео: такие игроки идут первыми. Без закладок выбор просто по номерам.
  const moments = useLoad(
    async () => (runPath ? api<Moments>(`${runPath}/moments`).catch(() => undefined) : undefined),
    runPath ?? '',
  );
  const onScreen = new Map((moments.data?.on_screen ?? []).map((p) => [p.player_id, p.intervals]));
  const near = (ms: number | null | undefined) => (ms == null ? new Set<string>() : onScreenAt(onScreen, ms));

  function change(id: string, patch: Partial<Action>) {
    draft.change({
      ...draft.value,
      document: {
        ...doc,
        actions: doc.actions.map((a) => (a.id === id ? { ...a, ...patch, review: 'checked' } : a)),
      },
    });
  }
  // Следующая непроверенная после текущей, иначе просто следующая.
  function next(from = selected) {
    const at = passes.findIndex((a) => a.id === from);
    const later = [...passes.slice(at + 1), ...passes.slice(0, Math.max(0, at))];
    const target = later.find((a) => a.review === 'auto' && a.id !== from) ?? passes[at + 1] ?? null;
    if (target) setSelected(target.id);
  }
  function step(delta: number) {
    const at = passes.findIndex((a) => a.id === selected);
    const target = passes[at + delta];
    if (target) setSelected(target.id);
  }
  // «Готово»: передача проверена в том виде, как сейчас на карточке, — к следующей непроверенной.
  const accept = () => {
    if (!pass) return;
    change(pass.id, pass.decision === 'rejected' ? {} : { decision: 'accepted' });
    next();
  };
  // Исход: у точной соперник не нужен; «не передача» убирает её из статистики и сразу ведёт дальше.
  const setOutcome = (outcome: Outcome) => {
    if (!pass) return;
    if (outcome === 'none') {
      change(pass.id, { decision: 'rejected' });
      next();
    } else if (outcome === 'accurate')
      change(pass.id, { decision: 'accepted', success: true, outcome: 'success', opponent_id: null });
    else change(pass.id, { decision: 'accepted', success: false, outcome: 'failure' });
  };
  const toggle = () => pass && setOutcome(pass.success === true ? 'inaccurate' : 'accurate');
  const setPasser = (id: string | null) =>
    pass &&
    change(pass.id, {
      decision: 'accepted',
      player_id: id,
      recipient_id: pass.recipient_id === id ? null : pass.recipient_id,
    });
  function onKey(e: KeyboardEvent<HTMLDivElement>) {
    const tag = (e.target as HTMLElement).tagName;
    if (locked || ['INPUT', 'SELECT', 'TEXTAREA', 'VIDEO', 'BUTTON'].includes(tag)) return;
    const key = e.key.toLowerCase();
    const actions: Record<string, () => void> = {
      enter: accept,
      '1': () => setOutcome('accurate'),
      '2': () => setOutcome('inaccurate'),
      x: () => setOutcome('none'),
      ч: () => setOutcome('none'),
      t: toggle,
      е: toggle,
      arrowright: () => step(1),
      arrowleft: () => step(-1),
    };
    if (actions[key]) {
      e.preventDefault();
      actions[key]();
    }
  }
  function save(status: 'review' | 'confirmed') {
    void command.execute(
      `/matches/${value.match_id}/performance-actions`,
      {
        expected_revision: draft.value.revision,
        expected_match_revision: draft.value.matchRevision,
        status,
        document: doc,
      },
      'PUT',
    );
  }
  const pitch = value.pitch as { length_m: number; width_m: number } | null;
  const shownOutcome = pass ? outcomeOf(pass) : null;
  return (
    <section className="surface pass-review" aria-label="Проверка передач">
      <div className="panel-head">
        <div>
          <h2>Проверка передач</h2>
          <p className="muted">
            Передачи найдены по видео: около двух третей, и неточные среди них часто ошибочны. Проверенные передачи в
            статистике идут без пометки «≈».
          </p>
        </div>
        <div className="pass-review-progress" role="status" aria-label="Проверено передач">
          <b className="num">
            {checked} / {passes.length}
          </b>
          <span className="muted small">проверено</span>
          <span className="pass-bar" aria-hidden="true">
            <span className="ok home" style={{ width: `${(100 * checked) / Math.max(1, passes.length)}%` }} />
          </span>
        </div>
      </div>
      {stale && (
        <div className="warning">
          <p>Версия действий изменилась, пока шла проверка. Начните проверку заново с новой версии.</p>
          <button type="button" onClick={() => draft.clear()}>
            Отбросить черновик проверки
          </button>
        </div>
      )}
      {/* biome-ignore lint/a11y/noStaticElementInteractions: горячие клавиши проверки — для всей области, кнопки дублируют их */}
      <div className="pass-review-grid" onKeyDown={onKey} tabIndex={-1}>
        <div className="pass-review-main">
          <ClipPlayer
            clip={
              pass && video && pass.start_ms != null
                ? { from: pass.start_ms / 1000 - 2, to: (pass.end_ms ?? pass.start_ms) / 1000 + 1.5, id: pass.id }
                : null
            }
            video={video}
            serverUrl={runPath && `/api/v1${runPath}/source-video`}
          />
          {passes.length > 0 && checked === passes.length && (
            <p className="pass-review-done" role="note">
              Все передачи проверены — сохраните проверку.
            </p>
          )}
          {pass ? (
            <div className="pass-review-card">
              <p className="pass-review-title">
                <i className={`side-dot ${side}`} aria-hidden="true" />{' '}
                <b className="num">{clock(pass.start_ms, video)}</b> · {name(pass.player_id) ?? 'игрок не определён'}
                {pass.recipient_id ? ` → ${name(pass.recipient_id)}` : ''} · {outcomeText(pass)}
                {pass.success === false && pass.opponent_id ? `, забрал ${name(pass.opponent_id)}` : ''} ·{' '}
                <span className={`pass-status ${pass.review === 'auto' ? 'open' : pass.decision}`}>
                  {statusText(pass)}
                </span>
              </p>
              {runPath && (
                <MomentFrames
                  path={`${runPath}/action-frames/${pass.id}`}
                  title="Кадры передачи: жёлтая рамка — игрок, за которым следил трек"
                  empty="Кадров нет: запись не найдена на сервере или передача добавлена вручную."
                />
              )}
              <fieldset className="pass-outcome-choice">
                <legend>Исход</legend>
                <div className="segmented">
                  {OUTCOMES.map(([outcome, label, key]) => (
                    <button
                      key={outcome}
                      type="button"
                      disabled={locked}
                      aria-pressed={shownOutcome === outcome}
                      className={shownOutcome === outcome ? 'active' : ''}
                      onClick={() => setOutcome(outcome)}
                    >
                      {label} <kbd>{key}</kbd>
                    </button>
                  ))}
                </div>
              </fieldset>
              {pass.decision !== 'rejected' && (
                <div className="pass-review-people">
                  <PlayerChoice
                    label={`Отдал · ${teams[(side ?? 'home') as Side]}`}
                    players={mates}
                    value={pass.player_id ?? null}
                    near={near(pass.start_ms)}
                    emptyLabel="Не определён"
                    locked={locked}
                    onChange={setPasser}
                  />
                  <PlayerChoice
                    label={`${pass.success === false ? 'Кому хотел отдать' : 'Принял'} · ${teams[(side ?? 'home') as Side]}`}
                    players={mates.filter((p) => p.player_id !== pass.player_id)}
                    value={pass.recipient_id ?? null}
                    near={near(pass.end_ms ?? pass.start_ms)}
                    emptyLabel="Не определён"
                    locked={locked}
                    onChange={(id) => change(pass.id, { decision: 'accepted', recipient_id: id })}
                  />
                  {pass.success === false && (
                    <PlayerChoice
                      label={`Мяч забрал · ${teams[rival]}`}
                      players={rivals}
                      value={pass.opponent_id ?? null}
                      near={near(pass.end_ms ?? pass.start_ms)}
                      emptyLabel="Никто: аут или мимо"
                      locked={locked}
                      onChange={(id) => change(pass.id, { decision: 'accepted', opponent_id: id })}
                    />
                  )}
                </div>
              )}
              <div className="pass-review-actions">
                <button type="button" className="primary" disabled={locked} onClick={accept}>
                  Готово, дальше <kbd>Enter</kbd>
                </button>
                <button type="button" disabled={locked} onClick={() => step(-1)} aria-label="Предыдущая передача">
                  ←
                </button>
                <button type="button" disabled={locked} onClick={() => step(1)} aria-label="Следующая передача">
                  →
                </button>
              </div>
              {pitch && pass.start_xy && pass.end_xy && (
                <PassMap
                  passes={[
                    {
                      id: pass.id,
                      side: (side ?? 'home') as 'home' | 'away',
                      x1: pass.start_xy[0],
                      y1: pass.start_xy[1],
                      x2: pass.end_xy[0],
                      y2: pass.end_xy[1],
                      length: Math.hypot(pass.end_xy[0] - pass.start_xy[0], pass.end_xy[1] - pass.start_xy[1]),
                      success: pass.success ?? null,
                      player: name(pass.player_id),
                      recipient: name(pass.recipient_id),
                      time: clock(pass.start_ms, video),
                    },
                  ]}
                  lengthM={pitch.length_m}
                  widthM={pitch.width_m}
                  homeName="Хозяева"
                  awayName="Гости"
                  note="Как на видео: точки передачи и приёма по обработчику."
                  compact
                />
              )}
              <p className="muted small">
                Если обработчик ошибся, выберите, кто отдал и кому, и исход; у неточной — кто из соперников забрал мяч:
                это его перехват в рейтинге матча. Клавиши: 1 — точная, 2 — неточная, X — не передача, Enter — готово и
                к следующей, ← → — соседние передачи.
              </p>
            </div>
          ) : (
            <p className="muted">Все передачи проверены.</p>
          )}
        </div>
        <div className="pass-review-list">
          <div className="segmented" role="group" aria-label="Какие передачи показать">
            {(
              [
                ['unchecked', `Не проверены · ${passes.length - checked}`],
                ['failure', 'Неточные'],
                ['all', `Все · ${passes.length}`],
              ] as const
            ).map(([f, label]) => (
              <button
                key={f}
                type="button"
                className={filter === f ? 'active' : ''}
                aria-pressed={filter === f}
                onClick={() => setFilter(f)}
              >
                {label}
              </button>
            ))}
          </div>
          <ol className="pass-review-items" aria-label="Передачи">
            {shown.map((a) => (
              <li key={a.id} aria-current={a.id === selected ? 'true' : undefined}>
                <button type="button" className="link-button" onClick={() => setSelected(a.id)}>
                  <span className="num">{clock(a.start_ms, video)}</span> <i className={`side-dot ${a.side}`} />{' '}
                  {name(a.player_id) ?? 'игрок?'}
                  {a.recipient_id ? ` → ${name(a.recipient_id)}` : ''}
                  {a.success === false && a.opponent_id ? ` · забрал ${name(a.opponent_id)}` : ''}
                </button>
                <span className={`pass-outcome ${a.success === false ? 'failure' : ''}`}>{outcomeText(a)}</span>
                <span className={`pass-status ${a.review === 'auto' ? 'open' : a.decision}`}>{statusText(a)}</span>
              </li>
            ))}
          </ol>
        </div>
      </div>
      <CommandStatus command={command} />
      <div className="team-save-bar">
        <button type="button" className="primary" disabled={locked || !checked} onClick={() => save('confirmed')}>
          Сохранить и подтвердить проверку
        </button>
        <button type="button" disabled={locked || !checked} onClick={() => save('review')}>
          Сохранить как черновик версии
        </button>
      </div>
      <p className="muted small">
        Сохранение создаёт новую версию действий: отклонённые передачи не идут в статистику, непроверенные остаются с
        пометкой «≈». Подтверждённая проверка сразу видна зрителям опубликованного видеоанализа — с пометкой «проверено,
        точность не 100%», без публикации остальных действий матча.
      </p>
    </section>
  );
}

// Запись матча — с сервера, иначе с компьютера: при выборе передачи — переход за 2 с до неё и остановка через 1,5 с
// после приёма.
function ClipPlayer({
  clip,
  video,
  serverUrl,
}: {
  clip: { from: number; to: number; id: string } | null;
  video: boolean;
  serverUrl: string | null;
}) {
  const [url, setUrl] = useState<string | null>(serverUrl);
  const [serverFailed, setServerFailed] = useState(false);
  const ref = useRef<HTMLVideoElement>(null);
  const stopAt = useRef<number | null>(null);
  useEffect(() => () => void (url?.startsWith('blob:') && URL.revokeObjectURL(url)), [url]);
  const play = () => {
    const v = ref.current;
    if (!v || !clip) return;
    v.currentTime = Math.max(0, clip.from);
    stopAt.current = clip.to;
    try {
      const started = v.play();
      if (started && typeof started.catch === 'function') started.catch(() => undefined);
    } catch {
      /* браузер без воспроизведения — остаётся перемотка */
    }
  };
  // biome-ignore lint/correctness/useExhaustiveDependencies: перематываем при смене передачи или файла
  useEffect(play, [clip?.id, url]);
  if (!video)
    return (
      <p className="muted small">
        Время передач — игровое: момент в записи неизвестен. Проверяйте по своей записи матча вручную.
      </p>
    );
  return (
    <div className="pass-clip">
      {url ? (
        <video
          ref={ref}
          src={url}
          controls
          muted
          playsInline
          aria-label="Запись матча"
          onError={() => {
            if (url !== serverUrl) return;
            setServerFailed(true);
            setUrl(null);
          }}
          onTimeUpdate={(e) => {
            if (stopAt.current != null && e.currentTarget.currentTime >= stopAt.current) {
              e.currentTarget.pause();
              stopAt.current = null;
            }
          }}
        />
      ) : (
        <p className="muted small">
          {serverFailed ? 'Запись на сервере недоступна. ' : ''}Откройте ту же запись, что обрабатывалась: по выбранной
          передаче видео перейдёт к её моменту. Файл остаётся на компьютере.
        </p>
      )}
      <div className="row wrap">
        <label className="button">
          {url ? 'Открыть другую запись' : 'Открыть запись матча'}
          <input
            type="file"
            accept="video/*"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) setUrl(URL.createObjectURL(f));
              e.target.value = '';
            }}
          />
        </label>
        {url && clip && (
          <button type="button" onClick={play}>
            Повторить момент
          </button>
        )}
      </div>
    </div>
  );
}
