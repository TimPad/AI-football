import type { MatchPoints } from '../../api/domain';

// Рейтинг матча по очкам за действия (как у FotMob): 6,0 + очки, итог от 3 до 10. Тексты расшифровки и того,
// чего не хватает для полного рейтинга.
export type PointsItem = MatchPoints['items'][number];

export const PART_LABEL: Record<string, string> = {
  goal: 'Гол',
  assist: 'Ассист',
  shot_on_target: 'Удар в створ',
  tackle: 'Отбор',
  interception: 'Перехват',
  shot_block: 'Блок удара',
  pass: 'Передачи',
  save: 'Сейв',
  goal_conceded: 'Пропущенный гол',
  team_goal: 'Гол команды при игроке',
  team_conceded: 'Гол соперника при игроке',
  yellow: 'Жёлтая карточка',
  red: 'Удаление',
  own_goal: 'Автогол',
  loss_own: 'Потеря в своей трети',
  loss_middle: 'Потеря в средней трети',
  loss_attack: 'Потеря в трети соперника',
  loss_shot: 'Потеря с ответным ударом',
  chance_close: 'Пас под удар с близкой позиции',
  chance_medium: 'Пас под удар со средней позиции',
  chance_other: 'Пас под удар с другой позиции',
  defence_own: 'Поправка за защиту в своей трети',
  defence_attack: 'Поправка за защиту в трети соперника',
};
const CATEGORY_LABEL: Record<string, string> = {
  shots: 'удары',
  saves: 'сейвы',
  shot_blocks: 'блоки',
  duels: 'единоборства',
  recoveries: 'возвраты мяча',
  passes: 'передачи',
  turnovers: 'потери',
};
const CONTEXT_LABEL: Record<string, string> = {
  loss_location: 'неизвестна зона потери',
  loss_author: 'неизвестен автор потери',
  loss_time: 'неизвестно время потери',
  unrated_losses: 'потери игроков без оценки',
  defence_location: 'неизвестна зона защитного действия',
  chance_location: 'неизвестна позиция удара после передачи',
  chance_link: 'не подтверждена связь передачи с ударом',
  pass_author: 'неизвестен автор передачи',
  pass_outcome: 'неизвестен исход передачи',
};

// 1 → «1,0», 0.15 → «0,15», 0.4 → «0,4».
export const decimal = (v: number) => {
  const text = Math.abs(v).toFixed(2);
  return (text.endsWith('0') ? text.slice(0, -1) : text).replace('.', ',');
};
export const signed = (v: number) => `${v < 0 ? '−' : '+'}${decimal(v)}`;

export function pointsIndex(view: MatchPoints | null): Record<string, PointsItem> {
  return Object.fromEntries((view?.items ?? []).map((i) => [i.player_id, i]));
}

// «Гол ×1 +1,0», «Передачи ×50 +0,4» — построчно.
export function breakdown(item: PointsItem): string[] {
  return item.parts.map((p) =>
    p.key === 'pass' && item.completed_passes != null
      ? `Точные передачи ${item.completed_passes}/${p.count} ${signed(p.points)}`
      : `${PART_LABEL[p.key] ?? p.key} ×${p.count} ${signed(p.points)}`,
  );
}

// Как считается: база и очки за действия из политики сервиса.
export function method(view: MatchPoints): string {
  const { base, min, max, pass_cap, points } = view.policy;
  if (view.model_version === 'match-points-v2') {
    const prices = Object.keys(PART_LABEL)
      .filter((key) => key in points && key !== 'pass')
      .map((key) => `${PART_LABEL[key].toLowerCase()} ${signed(points[key])}`);
    return [
      `v2. База ${decimal(base)}, итог от ${decimal(min)} до ${decimal(max)}.`,
      `За каждую передачу с известным исходом начисляем ${signed(points.pass)} до лимита ${signed(pass_cap)}, затем умножаем сумму на квадрат доли точных передач.`,
      `Очки за действия и поправки — ${prices.join(', ')}.`,
      'Для передач под удар и потерь с ответным ударом учитываем прямую связь в пределах 6 секунд. За одну потерю действует один штраф.',
    ].join(' ');
  }
  const parts = Object.keys(PART_LABEL)
    .filter((key) => key in points)
    .map((key) =>
      key === 'pass'
        ? `передача ${signed(points[key])} (не больше ${signed(pass_cap)})`
        : `${PART_LABEL[key].toLowerCase()} ${signed(points[key])}`,
    );
  return `${decimal(base)} + очки за действия: ${parts.join(', ')}; итог от ${decimal(min)} до ${decimal(max)}.`;
}

export function ratingReadiness(view: MatchPoints): string | null {
  if (view.ready) return null;
  const total = view.missing.goals_total;
  const authored = total - view.missing.goals_without_author;
  const minimum = Math.ceil(total * view.policy.goal_authors_min);
  return `Для рейтинга матча нужны авторы минимум ${minimum} из ${total} голов. Сейчас указаны у ${authored} из ${total}.`;
}

// Почему у команды нет оценок, хотя у соперника есть: оценки считаются по каждой команде отдельно.
function unratedTeamNotes(view: MatchPoints, teamName: (side: 'home' | 'away') => string): string[] {
  // Ответ сервера до разделения по командам (кеш, старая версия) — без этих полей: все команды готовы.
  const ready = view.ready_sides ?? ['home', 'away'];
  if (!view.ready) return [];
  return (['home', 'away'] as const)
    .filter((side) => !ready.includes(side))
    .map((side) => {
      const goals = view.missing.goals_by_side?.[side];
      const reasons: string[] = [];
      if (view.missing.unlabelled_sides?.includes(side)) reasons.push('игроки команды не размечены по видео');
      const authored = goals ? goals.total - goals.without_author : 0;
      if (goals?.total && authored / goals.total < view.policy.goal_authors_min)
        reasons.push(
          `авторы указаны у ${authored} из ${goals.total} голов команды, нужно не меньше ${Math.ceil(goals.total * view.policy.goal_authors_min)}`,
        );
      return `Оценки «${teamName(side)}» не показаны: ${reasons.join('; ') || 'нет данных об игроках'}. Оценки соперника посчитаны без них.`;
    });
}

const WITHOUT_PLAYER: Record<string, string> = {
  tackle: 'отборы',
  interception: 'перехваты',
  shot_block: 'блоки',
  shot_on_target: 'удары в створ',
  save: 'сейвы',
};

// Действия без игрока: по видам, чтобы было видно, что дополнить в разметке; удары, найденные видео, — отдельно.
function unattributedNotes(m: MatchPoints['missing']): string[] {
  const order = Object.keys(WITHOUT_PLAYER);
  const rank = (k: string) => (order.includes(k) ? order.indexOf(k) : order.length);
  const kinds = Object.entries(m.without_player ?? {})
    .filter(([, n]) => n > 0)
    .sort(([a], [b]) => rank(a) - rank(b));
  const video = m.cv_shots_without_player ?? 0;
  // Ответ сервера без разбивки (старая версия) — одной строкой.
  if (!kinds.length && !video && m.actions_without_player)
    return [`У ${m.actions_without_player} отметок разметки не выбран игрок — они в рейтинг не вошли.`];
  const notes: string[] = [];
  if (kinds.length)
    notes.push(
      `Не вошли в оценки — не выбран игрок: ${kinds.map(([k, n]) => `${WITHOUT_PLAYER[k] ?? k} ${n}`).join(', ')}. Игрока выбирают у отметки в разметке ударов и защиты.`,
    );
  if (video) notes.push(`Удары, найденные видео без игрока (${video}), в оценки не входят.`);
  return notes;
}

// Чего не хватает: авторы голов, игроки у отметок разметки, вратари, время на площадке, полнота разметки.
export function missingNotes(view: MatchPoints, teamName: (side: 'home' | 'away') => string): string[] {
  const m = view.missing;
  const notes: string[] = [];
  const readiness = ratingReadiness(view);
  if (readiness) notes.push(readiness);
  else if (m.goals_without_author) notes.push(`Без автора голов: ${m.goals_without_author} из ${m.goals_total}.`);
  notes.push(...unratedTeamNotes(view, teamName));
  notes.push(...unattributedNotes(m));
  const context = Object.entries(m.context ?? {})
    .filter(([, n]) => n > 0)
    .map(([key, n]) => `${CONTEXT_LABEL[key] ?? key} (${n})`);
  if (context.length) notes.push(`Часть поправок не учтена — ${context.join(', ')}.`);
  if (m.goalkeeper_unknown.length)
    notes.push(
      `Не указан вратарь: ${m.goalkeeper_unknown.map(teamName).join(', ')}. Сейвы и пропущенные голы без вратаря не учтены.`,
    );
  if (view.on_court_source == null) notes.push('Время на площадке неизвестно — голы при игроке на площадке не учтены.');
  else {
    if (view.on_court_source === 'video')
      notes.push('Время на площадке — по фрагментам видео: на трансляции это время в кадре.');
    if (m.without_on_court) notes.push(`У ${m.without_on_court} игроков неизвестно время на площадке.`);
  }
  if (m.partial_categories.length)
    notes.push(
      `Размечено не всё: ${m.partial_categories.map((c) => CATEGORY_LABEL[c] ?? c).join(', ')} — рейтинг неполный.`,
    );
  return notes;
}
