import type { TeamActionStats } from '../../api/domain';
import type { PassPoint, Side } from './passes';

export type AttackKind = 'progressive' | 'third' | 'danger';
type Passing = Record<AttackKind | 'thirdAttempts', number | null>;
export type AttackPlayer = Passing & { received: number | null };
export type AttackTeam = Passing & { circulation: number | null; tilt: number | null; observed: number };

export const ATTACK_LABELS: Record<keyof AttackPlayer, string> = {
  progressive: 'Продвигающие',
  third: 'В финальную треть',
  thirdAttempts: 'Попытки входа',
  danger: 'К воротам',
  received: 'Приёмы в трети',
};

export const ATTACK_NOTE =
  'Продвигающая передача начинается в средней или финальной трети и сокращает расстояние до центра чужих ворот хотя бы на 25%. ' +
  'Вход в финальную треть и приём в ней считаем только при передаче из другой трети. ' +
  'К воротам — вход в радиус 20% длины поля от центра ворот (около 8 м на площадке 40 м). ' +
  'Учитываем точные передачи. Для входов в треть также показываем число попыток с известным исходом. Одна передача может попасть в несколько категорий.';

function emptyPassing(): Passing {
  return { progressive: null, third: null, thirdAttempts: null, danger: null };
}

function emptyTeam(): AttackTeam {
  return { ...emptyPassing(), observed: 0, circulation: null, tilt: null };
}

// Входные координаты даны как на видео. Вращение для отрисовки карты здесь неприменимо:
// у каждой передачи своё направление атаки, в том числе при смене ворот.
function classify(p: PassPoint, length: number, width: number) {
  if (
    (p.attacking_direction !== 'left' && p.attacking_direction !== 'right') ||
    typeof p.success !== 'boolean' ||
    ![p.start_xy, p.end_xy].every(
      (pt) =>
        pt &&
        Number.isFinite(pt[0]) &&
        Number.isFinite(pt[1]) &&
        pt[0] >= 0 &&
        pt[0] <= length &&
        pt[1] >= 0 &&
        pt[1] <= width,
    )
  )
    return null;
  const forward = (x: number) => (p.attacking_direction === 'right' ? x : length - x);
  const start = forward(p.start_xy[0]);
  const end = forward(p.end_xy[0]);
  const from = Math.hypot(length - start, p.start_xy[1] - width / 2);
  const to = Math.hypot(length - end, p.end_xy[1] - width / 2);
  const line = (2 * length) / 3;
  const entry = start < line && end >= line;
  return {
    progressive: p.success && start >= length / 3 && from > 0 && to <= 0.75 * from,
    third: p.success && entry,
    thirdAttempts: entry,
    danger: p.success && from > length / 5 && to <= length / 5,
    circulation: p.success && start >= line && end >= line,
  };
}

export const ATTACK_KINDS: readonly AttackKind[] = ['progressive', 'third', 'danger'];
function addPass(counts: Passing, pass: NonNullable<ReturnType<typeof classify>>) {
  for (const key of ATTACK_KINDS) counts[key] = (counts[key] ?? 0) + Number(pass[key]);
  counts.thirdAttempts = (counts.thirdAttempts ?? 0) + Number(pass.thirdAttempts);
}

/** Same selection for team totals, player cards and map filters. No attribution by proximity. */
export function attackMetrics(stats: TeamActionStats) {
  const teams = { home: emptyTeam(), away: emptyTeam() };
  const passIds: Record<AttackKind, Set<string>> = { progressive: new Set(), third: new Set(), danger: new Set() };
  const players = new Map<string, AttackPlayer & { side: Side }>();
  const result = { teams, players, passIds };
  if (!stats.pitch) return result;
  const { length_m: length, width_m: width } = stats.pitch;
  if (![length, width].every((v) => Number.isFinite(v) && v > 0)) return result;

  const conflicts = new Set<string>();
  const participant = (id: string, side: Side) => {
    const current = players.get(id);
    if (current && current.side !== side) conflicts.add(id);
    const value = current ?? { ...emptyPassing(), received: null, side };
    players.set(id, value);
    return value;
  };
  for (const point of stats.passes ?? []) {
    if (stats.period !== 'all' && point.period !== stats.period) continue;
    const pass = classify(point, length, width);
    if (!pass) continue;
    const team = teams[point.side];
    team.observed++;
    addPass(team, pass);
    team.circulation = (team.circulation ?? 0) + Number(pass.circulation);
    for (const key of ATTACK_KINDS) if (pass[key]) passIds[key].add(point.id);
    if (point.player_id) addPass(participant(point.player_id, point.side), pass);
    if (point.success && point.recipient_id) {
      const receiver = participant(point.recipient_id, point.side);
      receiver.received = (receiver.received ?? 0) + Number(pass.third);
    }
  }
  for (const id of conflicts) players.delete(id);
  const home = teams.home.circulation;
  const away = teams.away.circulation;
  if (home != null && away != null && home + away > 0) {
    teams.home.tilt = home / (home + away);
    teams.away.tilt = away / (home + away);
  }
  return result;
}
