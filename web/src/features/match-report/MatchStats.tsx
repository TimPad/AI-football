import type { PublicAnalysis, PublicMatch, PublicProtocol, TeamActionStats } from '../../api/domain';
import { PassNetwork } from '../../components/pitch/PassNetwork';
import { type Shot, ShotMap } from '../../components/pitch/ShotMap';
import { useSortable } from '../../components/sortable';
import { AttackComparison } from './AttackComparison';
import { videoAliases } from './adapters';
import { boardGoals } from './board';
import { matchFlow } from './flow';
import { MatchFlow } from './MatchFlow';
import { breakdown, decimal, missingNotes, type PointsItem } from './matchPoints';
import type { ReportModel, Resource } from './model';
import { PassNetworkStats, PassStats } from './PassStats';
import { clock } from './playerCard';
import { isPreliminary, isVideoPreview } from './playerStats';
import { AUTO_HINT, StatCard } from './StatBlocks';
import { actionLines, cvLines, cvPeriodKey, cvThirds, protocolLines, type StatLine } from './stats';
import { TeamComparison } from './TeamComparison';

const ready = <T,>(r: Resource<T>) => (r.status === 'ready' ? r.value : null);

// Имя игрока по UUID: протокол, затем видеоанализ и оценки — у матча без протокола имена есть только там.
export function playerName(model: ReportModel) {
  const names = new Map<string, string>();
  for (const a of videoAliases(model.points && ready(model.points))) names.set(a.player_id, a.display_name);
  for (const r of ready(model.ratings)?.items ?? []) names.set(r.player_id, r.display_name);
  for (const p of ready(model.cv)?.players ?? []) names.set(p.player_id, p.display_name);
  for (const l of ready(model.protocol)?.lineup ?? []) names.set(l.player_id, l.display_name);
  return (id: string | null | undefined) => (id ? (names.get(id) ?? null) : null);
}

export function playerNumber(model: ReportModel) {
  const numbers = new Map<string, string>();
  for (const p of ready(model.cv)?.players ?? []) if (p.shirt_number) numbers.set(p.player_id, p.shirt_number);
  for (const l of ready(model.protocol)?.lineup ?? [])
    if (l.shirt_number) numbers.set(l.player_id, String(l.shirt_number));
  return (id: string | null | undefined) => (id ? (numbers.get(id) ?? null) : null);
}
export type PeriodOption = { key: string; label: string };

// Периоды: из ручной версии действий, иначе из регламента протокола, иначе из таймов CV
// (у автоматических передач таймы видеоанализа, которые запись может и не различать).
export function periodOptions(model: ReportModel): PeriodOption[] {
  const actions = ready(model.actions);
  if (actions && actions.source.kind !== 'cv_auto') return actions.periods;
  const protocol = ready(model.protocol);
  if (protocol)
    return [
      { key: 'all', label: 'Весь матч' },
      ...protocol.regulation.rules.periods_s.map((_, i) => ({ key: String(i + 1), label: `${i + 1}-й тайм` })),
    ];
  const cv = ready(model.cv);
  const halves = cv
    ? (cv.periods as { key: string }[])
        .filter((p) => /^h\d$/.test(p.key))
        .map((p) => ({ key: p.key.slice(1), label: `${p.key.slice(1)}-й тайм` }))
    : [];
  return [{ key: 'all', label: 'Весь матч' }, ...halves];
}

export function PeriodChips({
  options,
  label = 'Период',
  value,
  onChange,
}: {
  options: PeriodOption[];
  label?: string;
  value: string;
  onChange: (key: string) => void;
}) {
  if (options.length < 2) return null;
  return (
    <div className="chips" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.key} aria-pressed={value === o.key} onClick={() => onChange(o.key)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

// Главные показатели — по одному из каждого доступного источника, как «Топ статистика».
export function topLines(
  protocol: PublicProtocol | null,
  actions: TeamActionStats | null,
  cv: PublicAnalysis | null,
  period: string,
): StatLine[] {
  const p = protocol ? protocolLines(protocol, period) : [];
  const a = actions ? Object.values(actionLines(actions)).flat() : [];
  const cvKey = cv ? cvPeriodKey(cv, period) : null;
  const c = cv && cvKey ? cvLines(cv, cvKey).physical : [];
  const pick = (lines: StatLine[], keys: string[]) =>
    keys.map((k) => lines.find((l) => l.key === k)).filter((l): l is StatLine => !!l);
  return [
    ...pick(p, ['goals']),
    ...pick(a, ['shots_total', 'shots_on_target', 'passes_accurate', 'saves']),
    ...pick(p, ['fouls', 'yellow']),
    ...pick(c, ['distance_m']),
  ];
}

function Zones({
  thirds,
  homeName,
  awayName,
}: {
  thirds: Record<'home' | 'away', number[] | null>;
  homeName: string;
  awayName: string;
}) {
  const labels = ['Своя треть', 'Средняя', 'Чужая треть'];
  return (
    <div className="zones" aria-label="Доли времени по третям поля">
      {(['home', 'away'] as const).map((side) => {
        const v = thirds[side];
        return (
          <div key={side} className="zone-team">
            <span className="zone-name">
              <i className={`side-dot ${side}`} />
              {side === 'home' ? homeName : awayName}
            </span>
            {v ? (
              <div className="zone-bars">
                {v.map((share, i) => (
                  <span
                    key={i}
                    className={`zone ${side}`}
                    style={{ opacity: 0.35 + (0.65 * share) / 100 }}
                    title={`${labels[i]}: ${share} %`}
                  >
                    {share} %
                  </span>
                ))}
              </div>
            ) : (
              <span className="muted small">Направление атаки не определено</span>
            )}
          </div>
        );
      })}
      <div className="zone-axis">
        <span>своя треть</span>
        <span>средняя</span>
        <span>чужая треть</span>
      </div>
    </div>
  );
}

// Карта ударов — только когда удары размечены: без строк ударов «ударов нет» читалось бы как ноль.
export function MatchStats({
  match,
  model,
  period,
  onPeriod,
  players,
  onOpenPlayer,
  showAll = false,
}: {
  match: PublicMatch;
  model: ReportModel;
  period: string;
  onPeriod: (k: string) => void;
  players: React.ReactNode;
  onOpenPlayer?: (playerId: string) => void;
  showAll?: boolean;
}) {
  const protocol = ready(model.protocol),
    actions = ready(model.actions),
    cv = ready(model.cv);
  const cvKey = cv ? cvPeriodKey(cv, period) : null;
  const groups = actions ? actionLines(actions) : null;
  const physical = cv && cvKey ? cvLines(cv, cvKey) : null;
  const thirds = cv && cvKey ? cvThirds(cv, cvKey) : null;
  const name = playerName(model);
  const number = playerNumber(model);
  // Ход матча — по всему матчу: у тайма свой отрезок графика не нужен.
  const flow = period === 'all' ? matchFlow(cv, actions, protocol) : [];
  const points = period === 'all' && model.points && ready(model.points);
  const shots: Shot[] = actions ? actions.shots.map((s) => ({ ...s, player: name(s.player_id ?? null) })) : [];
  const showShots =
    !!actions?.pitch && (shots.length > 0 || actions.rows.some((r) => r.category === 'shots' && r.source === 'manual'));
  const passes = actions?.pitch && actions.rows.some((r) => r.category === 'passes') && actions.pass_players.length > 0;
  // «Главное» здесь не повторяется: каждая строка уже есть в своей карточке, голы — вместе с дисциплиной.
  const discipline = protocol ? protocolLines(protocol, period) : [];
  const anything = protocol || actions || cv;
  const lines = [...discipline, ...(groups ? Object.values(groups).flat() : [])];
  const missing =
    showAll && cv && model.actions.status !== 'loading'
      ? [
          period === 'all' && !flow.length ? 'давление' : null,
          !groups?.shots.length ? 'удары' : null,
          !groups?.passes.length ? 'передачи' : null,
          !actions?.positions.length ? 'средние позиции' : null,
        ].filter(Boolean)
      : [];
  const partial = lines.some((l) => l.partial),
    auto = lines.some((l) => l.auto);
  return (
    <>
      <section className="report-block stats-toolbar">
        <h2>Статистика</h2>
        <PeriodChips options={periodOptions(model)} value={period} onChange={onPeriod} />
        <a href="#team-statistics">К командам ↓</a>
      </section>
      {players}
      <section id="team-statistics" className="report-block stats-block">
        <h2>Статистика команд</h2>
        {!anything ? (
          <p className="muted">
            Статистика появится после публикации протокола, проверенных действий или видеоанализа.
          </p>
        ) : (
          <div className="stat-grid">
            {cv && (
              <p className="muted small stats-auto-note">
                По видео автоматически · возможны ошибки.
                {cv.partial && ' Показатели по обработанному фрагменту.'}
              </p>
            )}
            {flow.length > 0 && (
              <StatCard title="Давление и ход матча" wide>
                <MatchFlow
                  minutes={flow}
                  homeName={match.home_name}
                  awayName={match.away_name}
                  goalsFrom={boardGoals(cv, protocol) ? 'board' : 'protocol'}
                />
              </StatCard>
            )}
            {actions?.pitch && showShots && (
              <StatCard
                title="Карта ударов"
                footer={
                  actions.rows.some((r) => r.category === 'shots' && r.source === 'cv_auto')
                    ? 'Авто по видео · только найденные кандидаты'
                    : undefined
                }
              >
                <ShotMap
                  videoTime={actions.rows.some((r) => r.category === 'shots' && r.source === 'cv_auto')}
                  shots={shots}
                  lengthM={actions.pitch.length_m}
                  widthM={actions.pitch.width_m}
                  homeName={match.home_name}
                  awayName={match.away_name}
                />
              </StatCard>
            )}
            {actions?.period === period && actions.pitch && (
              <AttackComparison
                stats={actions}
                homeName={match.home_name}
                awayName={match.away_name}
                wide={!showShots}
              />
            )}
            {passes && (
              <StatCard title="Передачи: карта и точность" wide>
                <PassStats
                  stats={actions!}
                  homeName={match.home_name}
                  awayName={match.away_name}
                  name={name}
                  onOpenPlayer={onOpenPlayer}
                />
              </StatCard>
            )}
            {passes && actions!.passes.some((p) => p.success === true && p.recipient_id) && (
              <StatCard title="Сеть передач" wide>
                <PassNetworkStats
                  stats={actions!}
                  homeName={match.home_name}
                  awayName={match.away_name}
                  name={name}
                  number={number}
                  onOpenPlayer={onOpenPlayer}
                />
              </StatCard>
            )}
            {actions?.pitch && actions.positions.length > 0 && (
              <StatCard
                title="Средние позиции"
                wide
                footer="Авто по видео · средняя точка по времени наблюдения игрока"
              >
                <div className="form-grid">
                  {(['home', 'away'] as const).map((side) => {
                    const team = side === 'home' ? match.home_name : match.away_name;
                    const dots = actions.positions
                      .filter((p) => p.side === side)
                      .map((p) => ({
                        id: p.player_id,
                        x: p.x,
                        y: p.y,
                        touches: 0,
                        number: number(p.player_id),
                        label: name(p.player_id) ?? 'Игрок',
                        caption: `в кадре ${clock(p.observed_s)}`,
                      }));
                    return (
                      <div key={side}>
                        <h4>{team}</h4>
                        {dots.length ? (
                          <PassNetwork
                            dots={dots}
                            links={[]}
                            side={side}
                            lengthM={actions.pitch!.length_m}
                            widthM={actions.pitch!.width_m}
                            selected={null}
                            onSelect={(id) => {
                              if (id) onOpenPlayer?.(id);
                            }}
                            label={`Средние позиции · ${team}`}
                          />
                        ) : (
                          <p className="muted">Нет наблюдений</p>
                        )}
                      </div>
                    );
                  })}
                </div>
              </StatCard>
            )}
            {points && (
              <StatCard
                title={isVideoPreview(points) ? 'Предварительный рейтинг матча по видео' : 'Рейтинг матча'}
                wide
                footer={
                  isPreliminary(points)
                    ? 'Предварительные оценки по доступным действиям · возможны ошибки.'
                    : 'Оценки рассчитаны по действиям игроков.'
                }
              >
                {points.items.length > 0 && (
                  <RatingPointsTable
                    items={[...points.items].sort((a, b) => b.rating - a.rating)}
                    playerName={name}
                    reasons={(p) => breakdown(p).join(' · ') || 'Базовая оценка'}
                    onOpenPlayer={onOpenPlayer}
                  />
                )}
                {!points.items.length && <p className="muted">Пока недостаточно данных для расчёта оценок.</p>}
                {missingNotes(points, (s) => (s === 'home' ? match.home_name : match.away_name)).map((note) => (
                  <p key={note} className="muted small">
                    {note}
                  </p>
                ))}
              </StatCard>
            )}
            {groups && (
              <>
                <StatCard title="Удары" lines={groups.shots} />
                <StatCard title="Передачи и ведение" lines={groups.passes} />
                <StatCard title="Защита и единоборства" lines={groups.defense} />
                <StatCard title="Вратари" lines={groups.goalkeeping} />
              </>
            )}
            <StatCard title="Голы и дисциплина" lines={discipline} />
            {physical && (
              <StatCard
                title="Физика · видеоанализ"
                lines={physical.physical}
                footer={cv!.partial ? 'По обработанному фрагменту записи' : undefined}
              />
            )}
            {physical && (
              <StatCard title="Построение · видеоанализ" lines={physical.shape}>
                {thirds && <Zones thirds={thirds} homeName={match.home_name} awayName={match.away_name} />}
              </StatCard>
            )}
            {cv && cvKey && (
              <StatCard title="Тепловые карты" wide>
                <TeamComparison
                  cv={cv}
                  periodKey={cvKey}
                  homeName={match.home_name}
                  awayName={match.away_name}
                  rows={false}
                />
              </StatCard>
            )}
            {cv && !cvKey && (
              <StatCard title="Видеоанализ" wide>
                <p className="muted">Для этого тайма видеоанализа нет: запись не разделена на таймы.</p>
              </StatCard>
            )}
          </div>
        )}
        {model.actions.status === 'error' && <p role="alert">{model.actions.message}</p>}
        {model.points?.status === 'error' && <p role="alert">{model.points.message}</p>}
        {missing.length > 0 && <p className="muted small">Нет данных для показателей · {missing.join(', ')}.</p>}
        <p className="muted small stats-note">
          {[
            partial ? '* — разметка категории неполная, показаны известные значения' : null,
            auto ? `авто — ${AUTO_HINT.charAt(0).toLowerCase()}${AUTO_HINT.slice(1)}` : null,
            actions && actions.untimed ? `Без времени и не вошли в тайм: ${actions.untimed}` : null,
            'Неизвестный исход не входит в процент',
          ]
            .filter(Boolean)
            .join(' · ')}
        </p>
      </section>
    </>
  );
}

type PointsRow = PointsItem;

function RatingPointsTable({
  items,
  playerName,
  reasons,
  onOpenPlayer,
}: {
  items: PointsRow[];
  playerName: (id: string) => string | null;
  reasons: (row: PointsRow) => string;
  onOpenPlayer?: (id: string) => void;
}) {
  const name = (p: PointsRow) => p.display_name ?? playerName(p.player_id) ?? 'Игрок';
  const table = useSortable(items, { name, rating: (p) => p.rating, reasons });
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            {table.header('name', 'Игрок')}
            {table.header('rating', 'Оценка')}
            <th>За что</th>
          </tr>
        </thead>
        <tbody>
          {table.rows.map((p) => (
            <tr key={p.player_id}>
              <td>
                {onOpenPlayer && playerName(p.player_id) ? (
                  <button className="link-button" type="button" onClick={() => onOpenPlayer(p.player_id)}>
                    {name(p)}
                  </button>
                ) : (
                  name(p)
                )}
              </td>
              <td className="num">{decimal(p.rating)}</td>
              <td>{reasons(p)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
