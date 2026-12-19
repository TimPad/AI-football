import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import type { TeamActionStats } from '../../api/domain';
import { AttackComparison } from './AttackComparison';
import { attackMetrics } from './attack';
import type { PassPoint } from './passes';
import { passStatsFixture } from './passFixtures';

function pass(id: string, changes: Partial<PassPoint> = {}): PassPoint {
  return {
    id,
    side: 'home',
    player_id: 'p',
    recipient_id: 'r',
    period: '1',
    start_ms: 7500,
    start_xy: [20, 10],
    end_xy: [32, 10],
    attacking_direction: 'right',
    length_m: 12,
    success: true,
    source: 'cv_auto',
    verified: false,
    ...changes,
  };
}

function stats(passes: PassPoint[], period = 'all'): TeamActionStats {
  const result = passStatsFixture(passes, { period });
  result.rows[0].home.value = 5;
  result.rows[0].away.value = 1;
  return result;
}

describe('attackMetrics', () => {
  it('uses the direction of each event even when teams change ends and a pass fits multiple groups', () => {
    const first = pass('a');
    const second = pass('b', { period: '2', attacking_direction: 'left', start_xy: [20, 10], end_xy: [8, 10] });
    const result = attackMetrics(stats([first, second]));
    expect(result.teams.home).toMatchObject({
      progressive: 2,
      third: 2,
      thirdAttempts: 2,
      danger: 2,
      circulation: 0,
      tilt: null,
    });
    expect(result.passIds.danger).toEqual(new Set(['a', 'b']));
    expect(result.players.get('p')).toMatchObject({ progressive: 2, third: 2, danger: 2, received: null });
    expect(result.players.get('r')).toMatchObject({ progressive: null, third: null, received: 2 });
    expect(attackMetrics(stats([first, second], '2')).passIds.progressive).toEqual(new Set(['b']));
  });

  it('uses distance to goal centre and an inclusive 25% threshold in the attacking two thirds', () => {
    const six = pass('threshold', { start_xy: [16, 10], end_xy: [22, 10] });
    const wide = pass('wide', { start_xy: [16, 10], end_xy: [22, 20] });
    const deep = pass('own third', { start_xy: [10, 10] });
    const goalLine = pass('goal line', { start_xy: [40, 10], end_xy: [40, 10] });
    const { passIds } = attackMetrics(stats([six, wide, deep, goalLine]));
    expect(passIds.progressive).toEqual(new Set(['threshold']));
    expect(passIds.third).toEqual(new Set(['own third']));
  });

  it('distinguishes entries from circulation, counts misses as attempts and never assigns an unknown passer', () => {
    const atLine = (40 * 2) / 3;
    const { teams, players, passIds } = attackMetrics(
      stats([
        pass('in', { player_id: null, end_xy: [atLine, 10] }),
        pass('inside', { start_xy: [atLine, 10] }),
        pass('wide', { end_xy: [32, 19] }),
        pass('miss', { success: false }),
        pass('back', { start_xy: [32, 10], end_xy: [22, 10] }),
        pass('near', { start_xy: [32, 10], end_xy: [34, 10] }),
      ]),
    );
    expect(teams.home).toMatchObject({ third: 2, thirdAttempts: 3, circulation: 2, danger: 1 });
    expect(teams.away.observed).toBe(0);
    expect(teams.home.tilt).toBeNull();
    expect(passIds.danger).toEqual(new Set(['inside']));
    expect(players.get('p')).toMatchObject({ third: 1, thirdAttempts: 2 });
    expect(players.get('r')?.received).toBe(2);
  });

  it('scales the radius with the pitch and avoids fabricated zeroes when geometry or outcome is missing', () => {
    const s = stats([
      pass('fine', { end_xy: [40, 10] }),
      pass('unknown', { attacking_direction: 'unknown' }),
      pass('out', { start_xy: [-1, 10] }),
      pass('unresolved', { success: null }),
      pass('nan', { end_xy: [1, NaN] }),
    ]);
    s.pitch = { length_m: 50, width_m: 20 };
    const m = attackMetrics(s);
    expect(m.teams.home).toMatchObject({ observed: 1, danger: 1 });
    expect(m.teams.away.third).toBeNull();
    expect(attackMetrics({ ...s, pitch: null }).players.size).toBe(0);
    expect(attackMetrics({ ...s, pitch: { length_m: 0, width_m: 20 } }).teams.home.danger).toBeNull();
  });

  it('compares only completed passes inside each attacking third, excluding ambiguous identities', () => {
    const { teams, players } = attackMetrics(
      stats([
        pass('left', { side: 'away', attacking_direction: 'left', start_xy: [10, 10], end_xy: [7, 10] }),
        pass('one', { start_xy: [29, 10] }),
        pass('two', { start_xy: [28, 10] }),
        pass('entry'),
        pass('miss', { start_xy: [27, 10], success: false }),
      ]),
    );
    expect(teams.home.tilt).toBeCloseTo(2 / 3);
    expect(teams.away.tilt).toBeCloseTo(1 / 3);
    expect(players.size).toBe(0);
  });

  it('shows coverage and share denominators and hides the comparison with no usable observations', () => {
    const s = stats([
      pass('inside', { start_xy: [28, 10] }),
      pass('in'),
      pass('miss', { success: false }),
      pass('away', { side: 'away', player_id: null, recipient_id: null }),
    ]);
    const view = (data: TeamActionStats) => (
      <AttackComparison stats={data} homeName="Хозяева" awayName="Гости" wide={false} />
    );
    const { rerender } = render(view(s));
    expect(screen.getByText('Доля передач внутри финальной трети')).toBeVisible();
    expect(screen.getByText('100 %')).toBeVisible();
    expect(screen.getByText('0 из 1')).toBeVisible();
    expect(screen.getByText('из 2')).toBeVisible();
    expect(screen.getByText(/4 из 6/)).toBeVisible();
    rerender(view(stats([pass('unknown', { attacking_direction: 'unknown' })])));
    expect(screen.queryByText('Продвижение мяча')).toBeNull();
  });
});
