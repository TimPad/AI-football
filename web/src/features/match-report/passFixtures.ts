import type { TeamActionStats } from '../../api/domain';
import type { PassPoint } from './passes';

export function passStatsFixture(passes: PassPoint[], over: Partial<TeamActionStats> = {}): TeamActionStats {
  return {
    source: {
      kind: 'cv_auto',
      action_version_id: null,
      run_id: null,
      run_published: true,
      revision: 1,
      status: 'confirmed',
      published: true,
      clock_basis: 'video',
      analysis_scope: 'full_match',
    },
    periods: [{ key: 'all', label: 'Весь матч' }],
    period: 'all',
    untimed: 0,
    coverage: { passes: 'partial' },
    rows: [
      {
        key: 'passes_total',
        label: 'Передачи',
        group: 'passes',
        category: 'passes',
        unit: 'count',
        coverage: 'partial',
        source: 'cv_auto',
        home: { value: 0, numerator: null, denominator: null, unknown: 0 },
        away: { value: 0, numerator: null, denominator: null, unknown: 0 },
      },
    ],
    shots: [],
    passes,
    pass_players: [],
    positions: [],
    positions_orientation: null,
    pitch: { length_m: 40, width_m: 20 },
    ...over,
  };
}
