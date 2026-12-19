import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import type { PublicAnalysis, PublicProtocol, TeamActionStats } from '../../api/domain';
import { mergeRoster } from './adapters';
import { ActivityRadar, activityAxes, PlayerMap, RoleRadar } from './PlayerVisuals';
import { matchPlayers } from './playerStats';

const cv = {
  pitch: { length_m: 40, width_m: 20, orientation: 'camera' },
  players: ['a', 'b', 'c'].map((player_id, i) => ({
    player_id,
    side: i ? 'away' : 'home',
    shirt_number: '7',
    display_name: 'Однофамилец',
    metrics: {
      distance_m: 100 + i * 50,
      vmax_ms: 4 + i,
      sprints: i,
      hsr_m: null,
      heatmap_s: [
        [1, 0],
        [0, 3],
      ],
    },
    period_metrics: {
      '1': {
        distance_m: 30 + i,
        heatmap_s: [
          [1, 0],
          [0, 0],
        ],
        heatmap_partial: true,
      },
    },
  })),
} as unknown as PublicAnalysis;
const protocol = {
  lineup: [{ player_id: 'a', display_name: 'Игрок', side: 'home', shirt_number: '7' }],
  protocol: {
    completeness: { goals: 'partial', assists: 'unknown', time: 'complete' },
    events: [{ kind: 'goal', period: 1, player_id: 'a' }],
  },
} as unknown as PublicProtocol;
const roster = mergeRoster({ protocol, cv, ratings: null, teams: { home: 'h', away: 'a' } });
const data = {
  period: 'all',
  positions: [{ player_id: 'a', x: 18, y: 3, observed_s: 40 }],
  positions_orientation: 'attack',
  pitch: cv.pitch,
  pass_players: [
    { player_id: 'b', total: 5, accurate: 3, known: 4 },
    { player_id: null, total: 17, known: 17, accurate: 17 },
  ],
  player_actions: [
    { player_id: 'a', shots_total: 3, shots_on_target: null, interceptions: 4 },
    { player_id: 'b', saves: 2 },
  ],
  shots: [{ player_id: 'a', on_target: false, outcome: 'off_target' }],
} as unknown as TeamActionStats;
const players = (period = 'all', actions = data) => matchPlayers(roster, period, protocol, actions, null);

describe('individual statistics', () => {
  it('joins by UUID without an edition and counts actions without coordinates without inventing target outcomes', () => {
    const [a, b, c] = players();
    expect(a.values).toMatchObject({ goals: 1, assists: null, shots: 3, target: null, interceptions: 4 });
    expect(b.values).toMatchObject({ goals: null, saves: 2, passes: 5, accuracy: null });
    expect(c.values.passes).toBeUndefined();
    expect(c.values.shots).toBeNull();
  });
  it('keeps replay and reviewed rows separate in older static exports', () => {
    const stats = {
      ...data,
      video_players: [
        {
          player_id: 'a',
          side: 'home',
          shot: 2,
          on_target: 1,
          tackle: 1,
          pickup: 2,
          interception: 0,
          turnover: 3,
          shot_block: 2,
        },
      ],
    };
    const [a, b] = players('all', stats);
    expect(a.values).toMatchObject({
      shots: 2,
      target: 1,
      tackles: 1,
      pickups: 2,
      interceptions: 0,
      blocks: 2,
      losses: 3,
    });
    expect(b.values.saves).toBeNull();
  });
  it('filters official events by half, ignores stale actions and does not divide full-match totals', () => {
    expect(players('1')[0].values).toMatchObject({ goals: 1, distance_m: 30, shots: null });
    expect(players('2')[0].values).toMatchObject({ goals: null, distance_m: undefined });
    expect(players('2')[0].metrics).toBeUndefined();
  });
  it('does not turn a team goal without an author into a zero for every player', () => {
    const game = {
      ...protocol,
      protocol: {
        completeness: { goals: 'complete', assists: 'complete', time: 'complete' },
        events: [{ kind: 'goal', side: 'home', period: 1, player_id: null, assist_known: false }],
      },
    } as unknown as PublicProtocol;
    expect(matchPlayers(roster, 'all', game, null, null)[0].values).toMatchObject({ goals: null, assists: null });
    expect(matchPlayers(roster, '2', game, null, null)[0].values).toMatchObject({ goals: 0, assists: 0 });
  });
  it('shows the observed centre in camera coordinates and the tactical position separately', async () => {
    const user = userEvent.setup();
    const { rerender } = render(<PlayerMap player={players()[0]} cv={cv} actions={data} />);
    expect(screen.getByRole('img')).toHaveAccessibleName(/25 × 12,5 м/);
    await user.click(screen.getByRole('button', { name: 'Средняя позиция' }));
    expect(screen.getByRole('img')).toHaveAccessibleName(/18 × 3 м/);
    expect(screen.getByText(/Хозяева атакуют вправо/)).toBeInTheDocument();
    rerender(<PlayerMap player={players('1')[0]} cv={cv} actions={{ ...data, period: '1' }} />);
    expect(screen.getByText(/В карте есть пропуски/)).toBeInTheDocument();
    expect(screen.getByRole('img')).toHaveAccessibleName(/10 × 5 м/);
    rerender(<PlayerMap player={players('2')[0]} cv={cv} actions={null} />);
    expect(screen.queryByRole('img')).toBeNull();
  });
  it('excludes missing components and displays real zeroes, medians and comparison counts', async () => {
    const group = players();
    const axes = activityAxes(group[0], group);
    expect(axes).toContainEqual(expect.objectContaining({ label: 'Спринты', value: 0, median: 1, max: 2, count: 3 }));
    expect(axes).toHaveLength(3);
    const { rerender } = render(<ActivityRadar player={group[0]} peers={group} />);
    expect(screen.getByRole('img')).toHaveAccessibleName(/Профиль активности/);
    await userEvent.setup().click(screen.getByText('Числа для сравнения'));
    expect(within(screen.getByRole('table')).getByText('Медиана')).toBeInTheDocument();
    rerender(<ActivityRadar player={group[0]} peers={[group[0]]} />);
    expect(screen.queryByRole('img')).toBeNull();
    rerender(<RoleRadar values={{ Finishing: 20, Defence: 65, Security: 43, Creation: null }} />);
    expect(screen.getByRole('img')).toHaveAccessibleName(/Защита 65 из 100/);
    expect(screen.queryByText('Создание')).toBeNull();
  });
});
