import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { assert, describe, expect, it } from 'vitest';
import type { MatchPoints, PublicAnalysis, PublicProtocol, TeamActionStats } from '../../api/domain';
import { mergeRoster } from './adapters';
import { PlayerTable } from './PlayerTable';
import { ActivityRadar, activityAxes, PlayerMap, PlayerProgression, RoleRadar } from './PlayerVisuals';
import { finishSource, isPreliminary, matchPlayers, playerMarks } from './playerStats';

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
const noAuthors = {
  ...protocol,
  protocol: {
    completeness: { goals: 'unknown', assists: 'unknown', time: 'unknown' },
    events: [{ kind: 'goal', side: 'home', player_id: null, assist_known: false }],
  },
} as unknown as PublicProtocol;
const video = {
  ...data,
  source: { ...data.source, kind: 'cv_auto' as const },
  rows: [],
  video_players: [
    { player_id: 'a', side: 'home', goals: 2, assists: null },
    { player_id: 'b', side: 'away', goals: 0, assists: 1 },
  ],
};

describe('individual statistics', () => {
  it('shows the same attacks for a temporary ID in the sortable table and the card, only for the selected half', async () => {
    const user = userEvent.setup();
    const alias = {
      player_id: 'abcdef00-0000-5000-8888-000000000000',
      display_name: 'Игрок ID-ABCDEF',
      side: 'away',
    };
    const points = { items: [], video_preview: true, video_aliases: [alias] } as unknown as MatchPoints;
    const lineup = mergeRoster({ protocol, cv, ratings: null, points });
    const pass: TeamActionStats['passes'][number] = {
      id: 'entry',
      period: '2',
      start_ms: 42_000,
      side: 'away',
      player_id: alias.player_id,
      recipient_id: 'b',
      start_xy: [21, 10],
      end_xy: [5, 10],
      length_m: 16,
      success: true,
      attacking_direction: 'left',
      source: 'cv_auto',
      verified: false,
    };
    const second = {
      ...video,
      period: '2',
      passes: [
        pass,
        { ...pass, id: 'miss', recipient_id: null, success: false },
        {
          ...pass,
          id: 'back',
          player_id: 'a',
          recipient_id: null,
          side: 'home' as const,
          attacking_direction: 'right' as const,
        },
      ],
    };
    const resolve = (period: string) => matchPlayers(lineup, period, protocol, second, points);
    const all = resolve('2');
    const id = all.find((p) => p.row.videoAlias);
    assert.isDefined(id);
    expect(id.values).toMatchObject({ progressive: 1, third: 1, thirdAttempts: 2, danger: 1, received: null });
    expect(all.find((p) => p.row.playerId === 'b')?.values).toMatchObject({ received: 1, third: null });
    expect(all.find((p) => p.row.playerId === 'a')?.values).toMatchObject({ third: 0, danger: 0 });
    const table = (period: string) => (
      <PlayerTable
        players={resolve(period)}
        requested="progression"
        ratings={null}
        actions={period === '2' ? second : null}
        teamName={(r) => (r.side === 'away' ? 'Гости' : 'Хозяева')}
        selectedId={null}
        onSelect={() => {}}
        onGroup={() => {}}
        period={period}
        showAll={false}
        preliminary={false}
        pinned={false}
      />
    );
    const { rerender } = render(table('2'));
    const grid = within(screen.getByRole('table', { name: 'Показатели игроков' }));
    expect(screen.getByRole('button', { name: 'Продвижение' })).toHaveAttribute('aria-pressed', 'true');
    expect(grid.getAllByRole('row')[1]).toHaveTextContent(alias.display_name);
    const row = grid.getByRole('row', { name: /ID-ABCDEF/ });
    expect(
      within(row)
        .getAllByRole('cell')
        .map((cell) => cell.textContent),
    ).toEqual(['1', '1 из 2', '1', '—']);
    await user.click(grid.getByRole('button', { name: 'Приёмы в трети' }));
    expect(grid.getAllByRole('row')[1]).toHaveTextContent('Однофамилец');
    await user.click(screen.getByRole('button', { name: 'Хозяева' }));
    expect(grid.queryByText(alias.display_name)).toBeNull();
    rerender(table('1'));
    expect(screen.queryByRole('button', { name: 'Продвижение' })).toBeNull();
    rerender(<PlayerProgression player={id} />);
    const card = within(screen.getByRole('region', { name: 'Продвижение мяча' }));
    expect(card.getByText('1 из 2')).toBeVisible();
    expect(card.queryByText('Приёмы в трети')).toBeNull();
    await user.click(card.getByText('Как считаем по игрокам'));
    expect(card.getByText(/25%/)).toBeVisible();
    const first = resolve('1').find((p) => p.row.videoAlias);
    assert.isDefined(first);
    rerender(<PlayerProgression player={first} />);
    expect(screen.queryByRole('region', { name: 'Продвижение мяча' })).toBeNull();
    const opposite = { ...second, passes: [{ ...pass, side: 'home' as const }] };
    const mismatched = matchPlayers(lineup, '2', protocol, opposite, points);
    expect(mismatched.find((p) => p.row.videoAlias)?.values.progressive).toBeUndefined();
    expect(mismatched.find((p) => p.row.playerId === 'b')?.values.received).toBeUndefined();
  });
  it('uses only the selected half of the same video player and preserves unknowns and explicit zeros', () => {
    const resolve = (period: string, actions: TeamActionStats) =>
      matchPlayers(roster, period, noAuthors, actions, null);
    const [a, b, c] = resolve('all', video);
    expect(a.values).toMatchObject({ goals: 2, assists: null });
    expect(b.values).toMatchObject({ goals: 0, assists: 1 });
    expect(c.values).toMatchObject({ goals: null, assists: null });
    expect(playerMarks(noAuthors)).toEqual({});
    expect(resolve('1', video)[0].values).toMatchObject({ goals: null, assists: null });
    const first = {
      ...video,
      period: '1',
      video_players: [{ player_id: 'a', side: 'home', goals: 1, assists: 0 }],
    };
    expect(resolve('1', first)[0].values).toMatchObject({ goals: 1, assists: 0 });
    expect(resolve('2', first)[0].values).toMatchObject({ goals: null, assists: null });
    expect(resolve('all', first)[0].values).toMatchObject({ goals: null, assists: null });
  });
  it('preserves official goals, assists and confirmed zeros when video totals disagree', () => {
    const official = {
      ...protocol,
      protocol: {
        completeness: { goals: 'complete', assists: 'complete', time: 'complete' },
        events: [{ kind: 'goal', side: 'home', period: 1, player_id: 'd', assist_known: true, assist_id: 'a' }],
      },
    } as unknown as PublicProtocol;
    const player = matchPlayers(roster, 'all', official, video, null)[0];
    expect(player.values).toMatchObject({ goals: 0, assists: 1 });
    expect(finishSource([player])).toBe('Голы и ассисты из протокола');
    expect(players('all', video)[0].values.goals).toBe(1);
  });
  it('rejects recovered counts from a different side, invalid totals and non-video versions', () => {
    const invalid = {
      ...video,
      video_players: [
        { player_id: 'a', side: 'away', goals: 2, assists: 1 },
        { player_id: 'b', side: 'away', goals: -1, assists: 1.5 },
      ],
    };
    const manual = { ...video, source: { ...video.source, kind: 'manual' as const } };
    for (const actions of [invalid, manual]) {
      const rows = matchPlayers(roster, 'all', noAuthors, actions, null);
      expect(finishSource(rows)).toBeNull();
      for (const player of rows) expect(player.values).toMatchObject({ goals: null, assists: null });
    }
  });
  it('labels recovered totals and marks preview ratings even if the score payload is complete', () => {
    const complete = { complete: true, items: [{ player_id: 'a', rating: 7 }] } as MatchPoints;
    const points = { ...complete, video_preview: true };
    expect(isPreliminary(complete)).toBe(false);
    render(
      <PlayerTable
        players={matchPlayers(roster, 'all', noAuthors, video, points)}
        requested="summary"
        ratings={null}
        actions={video}
        teamName={() => 'Команда'}
        selectedId={null}
        onSelect={() => {}}
        onGroup={() => {}}
        period="all"
        showAll={false}
        preliminary={isPreliminary(points)}
        pinned={false}
      />,
    );
    const row = screen.getByRole('row', { name: /Игрок №/ });
    expect(
      within(row)
        .getAllByRole('cell')
        .slice(0, 3)
        .map((cell) => cell.textContent),
    ).toEqual(['7,0', '2', '—']);
    expect(screen.getByText(/Голы и ассисты по видео · Оценка предварительная/)).toBeInTheDocument();
    expect(screen.queryByText(/из протокола/)).toBeNull();
  });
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
  it('keeps ID movement local to the source, team and period with observations', () => {
    const alias = {
      player_id: 'abcdef00-0000-5000-8888-000000000000',
      display_name: 'Игрок ID-ABCDEF',
      side: 'away',
      period_metrics: { '2': { ...cv.players[0].metrics, distance_m: 0, observed_s: 2 } },
    };
    const points = { items: [], video_preview: true, video_aliases: [alias] } as unknown as MatchPoints;
    const lineup = mergeRoster({ protocol: null, cv: null, ratings: null, points });
    const pos = { player_id: alias.player_id, side: 'away' as const, x: 10, y: 7, observed_s: 2 };
    const second = {
      ...video,
      period: '2',
      positions: [{ ...pos, side: 'home' as const, x: 7 }, { ...pos, observed_s: 0 }, pos],
    };
    const player = (period: string) => matchPlayers(lineup, period, null, second, points)[0];
    expect(player('2').position).toEqual(pos);
    expect(player('2').values).toMatchObject({ distance_m: 0, observed_s: 2 });
    for (const period of ['1', 'all']) {
      expect(player(period).position).toBeUndefined();
      expect(player(period).metrics).toBeUndefined();
    }
    const reviewed = mergeRoster({
      protocol: null,
      cv: null,
      ratings: null,
      points: { ...points, video_preview: false } as MatchPoints,
    });
    expect(reviewed).toHaveLength(0);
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
