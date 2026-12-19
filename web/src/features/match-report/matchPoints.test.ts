import { describe, expect, it } from 'vitest';
import type { MatchPoints } from '../../api/domain';
import { breakdown, decimal, method, missingNotes, signed } from './matchPoints';

const policy = {
  base: 6,
  min: 3,
  max: 10,
  pass_cap: 0.4,
  goal_authors_min: 0.8,
  points: { goal: 1, assist: 0.6, pass: 0.01, goal_conceded: -0.4 },
};
const missing = {
  goals_total: 15,
  goals_without_author: 15,
  actions_without_player: 112,
  goalkeeper_unknown: ['home', 'away'] as ('home' | 'away')[],
  without_on_court: 0,
  partial_categories: ['shots', 'passes'],
  goals_by_side: { home: { total: 12, without_author: 12 }, away: { total: 3, without_author: 3 } },
  unlabelled_sides: [] as ('home' | 'away')[],
};
const view = (extra: Partial<MatchPoints> = {}): MatchPoints => ({
  model_version: 'match-points-v1',
  ready: false,
  ready_sides: [],
  complete: false,
  best_player_id: null,
  items: [],
  missing,
  on_court_source: 'video',
  policy,
  ...extra,
});
const team = (side: 'home' | 'away') => (side === 'home' ? 'РЕХАБ' : 'ВШЭ Ю');

describe('match rating texts', () => {
  it('formats points with a comma and a real minus', () => {
    expect([decimal(1), decimal(0.15), decimal(0.4), decimal(10)]).toEqual(['1,0', '0,15', '0,4', '10,0']);
    expect([signed(1), signed(-0.4), signed(0.02)]).toEqual(['+1,0', '−0,4', '+0,02']);
  });
  it('lists the parts of a player rating', () => {
    const item = {
      player_id: 'p',
      side: 'home' as const,
      display_name: 'Игрок',
      goalkeeper: false,
      rating: 7.4,
      parts: [
        { key: 'goal', count: 1, points: 1 },
        { key: 'pass', count: 50, points: 0.4 },
      ],
    };
    expect(breakdown(item)).toEqual(['Гол ×1 +1,0', 'Передачи ×50 +0,4']);
  });
  it('shows completed passes, zone adjustments and missing context for v2', () => {
    const result = view({
      model_version: 'match-points-v2',
      policy: { ...policy, points: { ...policy.points, loss_own: -0.12 } },
      missing: { ...missing, context: { chance_link: 2 } },
    });
    expect(
      breakdown({
        player_id: 'p',
        side: 'home',
        display_name: 'Игрок',
        goalkeeper: false,
        rating: 5.9,
        completed_passes: 2,
        parts: [
          { key: 'pass', count: 3, points: 0.01 },
          { key: 'loss_own', count: 1, points: -0.12 },
        ],
      }),
    ).toEqual(['Точные передачи 2/3 +0,01', 'Потеря в своей трети ×1 −0,12']);
    expect(method(result)).toContain('квадрат доли точных передач');
    expect(method(result)).toContain('потеря в своей трети −0,12');
    expect(missingNotes(result, team)).toContain(
      'Часть поправок не учтена — не подтверждена связь передачи с ударом (2).',
    );
  });
  it('explains the method from the policy', () => {
    expect(method(view())).toBe(
      '6,0 + очки за действия: гол +1,0, ассист +0,6, передача +0,01 (не больше +0,4), пропущенный гол −0,4; итог от 3,0 до 10,0.',
    );
  });
  it('says what is missing before the rating can be shown', () => {
    expect(missingNotes(view(), team)).toEqual([
      'Для рейтинга матча нужны авторы минимум 12 из 15 голов. Сейчас указаны у 0 из 15.',
      'У 112 отметок разметки не выбран игрок — они в рейтинг не вошли.',
      'Не указан вратарь: РЕХАБ, ВШЭ Ю. Сейвы и пропущенные голы без вратаря не учтены.',
      'Время на площадке — по фрагментам видео: на трансляции это время в кадре.',
      'Размечено не всё: удары, передачи — рейтинг неполный.',
    ]);
    const done = view({
      ready: true,
      ready_sides: ['home', 'away'],
      complete: true,
      on_court_source: 'manual',
      missing: {
        ...missing,
        goals_without_author: 0,
        goals_by_side: { home: { total: 12, without_author: 0 }, away: { total: 3, without_author: 0 } },
        actions_without_player: 0,
        goalkeeper_unknown: [],
        partial_categories: [],
      },
    });
    expect(missingNotes(done, team)).toEqual([]);
  });
  it('names the kinds of actions left without a player and video shots apart', () => {
    const notes = missingNotes(
      view({
        missing: {
          ...missing,
          actions_without_player: 78,
          without_player: { tackle: 25, interception: 18, shot_block: 12, save: 0 },
          cv_shots_without_player: 23,
        },
      }),
      team,
    );
    expect(notes).toContain(
      'Не вошли в оценки — не выбран игрок: отборы 25, перехваты 18, блоки 12. Игрока выбирают у отметки в разметке ударов и защиты.',
    );
    expect(notes).toContain('Удары, найденные видео без игрока (23), в оценки не входят.');
    expect(notes.some((n) => n.startsWith('У 78'))).toBe(false);
  });
  it('rounds the required number of registered goal authors up', () => {
    expect(missingNotes(view({ missing: { ...missing, goals_total: 9, goals_without_author: 3 } }), team)[0]).toBe(
      'Для рейтинга матча нужны авторы минимум 8 из 9 голов. Сейчас указаны у 6 из 9.',
    );
  });
  it('names the team left without ratings when the other team is rated', () => {
    const half = view({
      ready: true,
      ready_sides: ['away'],
      missing: {
        ...missing,
        goals_total: 14,
        goals_without_author: 5,
        goals_by_side: { home: { total: 5, without_author: 5 }, away: { total: 9, without_author: 0 } },
        unlabelled_sides: ['home'],
      },
    });
    expect(missingNotes(half, team).slice(0, 2)).toEqual([
      'Без автора голов: 5 из 14.',
      'Оценки «РЕХАБ» не показаны: игроки команды не размечены по видео; авторы указаны у 0 из 5 голов команды, нужно не меньше 4. Оценки соперника посчитаны без них.',
    ]);
  });
});
