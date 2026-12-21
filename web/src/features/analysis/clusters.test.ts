import { describe, expect, it } from 'vitest';
import type { AnalysisAssignment, AnalysisRun } from '../../api/domain';
import {
  type Cluster,
  clusterProgress,
  clusterStatus,
  clustersOf,
  finishCluster,
  hasClusters,
  nextPlaceholder,
  placeholders,
  strictClusters,
} from './clusters';
import { base, clusterRun as run, smallRun } from './identityFixtures';
import { lookIndex } from './similar';

const index = lookIndex(run);
const ids = (cluster: Cluster, key: 'fragments' | 'typical') => cluster[key].map((c) => c.trackIds[0]);
const groupOf = (id: number) => clustersOf(run, 'A').filter((c) => c.id === id)[0];
const decisionOf = (next: AnalysisAssignment[], trackId: number) => next.filter((a) => a.track_id === trackId)[0];

describe('groups of similar fragments', () => {
  it('does not transitively join dissimilar endpoints through a middle fragment', () => {
    const byId = new Map([
      [1, [1, 0]],
      [2, [0.8, 0.6]],
      [8, [0, 1]],
      [3, [-1, 0]],
      [4, [-0.8, -0.6]],
      [5, [0, -1]],
    ]);
    const sample = { ...index, embeds: new Map([...byId].map(([id, v]) => [id, new Float64Array(v)])) };
    const split = strictClusters([groupOf(0)], sample, 'A');
    expect(split.map((c) => ids(c, 'fragments').sort())).toEqual([[1, 2], [8]]);
    expect(split.map((c) => c.seconds)).toEqual([80, 40]);
    expect(new Set(split.map((c) => c.id)).size).toBe(2);
    expect(groupOf(0).fragments).toHaveLength(3);
    expect(strictClusters([groupOf(0)], index, 'A')).toEqual([groupOf(0)]);
  });
  it('shows groups only for runs that have them', () => {
    expect(hasClusters(run)).toBe(true);
    expect(hasClusters(smallRun)).toBe(false);
  });

  it('lists groups of a team from 20 s by time, doubtful fragments first', () => {
    const groups = clustersOf(run, 'A');
    expect(groups.map((c) => [c.id, c.seconds])).toEqual([
      [0, 120],
      [1, 90],
      [3, 30],
    ]);
    expect(ids(groups[0], 'fragments')).toEqual([2, 8, 1]);
    expect(ids(groups[0], 'typical')).toEqual([1, 8, 2]);
    expect(clustersOf(run, 'B').map((c) => c.id)).toEqual([4]);
  });

  it('names the status of a group from its decided fragments', () => {
    const group = groupOf(0);
    expect(clusterStatus([], group)).toEqual({ kind: 'none' });
    expect(clusterStatus([{ track_id: 1, player_id: 'p1' }], group)).toEqual({ kind: 'player', playerId: 'p1' });
    expect(clusterStatus([{ track_id: 1, excluded_reason: 'Не игрок матча' }], group)).toEqual({ kind: 'excluded' });
    expect(
      clusterStatus(
        [
          { track_id: 1, player_id: 'p1' },
          { track_id: 2, player_id: 'p2' },
        ],
        group,
      ).kind,
    ).toBe('mixed');
  });

  it('counts only complete groups and keeps short singletons in the workload', () => {
    const progress = clusterProgress(run, 'A', clustersOf(run, 'A'), base);
    expect([progress.decided, progress.total]).toEqual([0, 3]);
    expect(progress.pending.get(0)).toBe(2);
    expect(progress.remaining).toBe(5);
    expect(progress.cards).toBe(4);
    expect(progress.tracks).toHaveLength(7);
    const complete = clusterProgress(run, 'A', clustersOf(run, 'A'), [
      ...base,
      { track_id: 5, excluded_reason: 'Судья' },
      { track_id: 3, excluded_reason: '  ' },
    ]);
    expect(complete.decided).toBe(1);
    expect(complete.remaining).toBe(4);
    // Время команды A: 40 + 40 + 30 + 60 + 30 + 5 + 40 = 245 с, назначено 1 и 4 — 100 с.
    expect(progress.share).toBeCloseTo(100 / 245);
  });
});

describe('group ready', () => {
  const group = groupOf(0);

  it('gives the choice to open fragments and leaves marked ones', () => {
    const { next, skipped } = finishCluster(index, [], group, new Set([2]), 'p3');
    expect(skipped).toEqual([]);
    expect(decisionOf(next, 1)).toEqual({ track_id: 1, player_id: 'p3' });
    expect(decisionOf(next, 8)).toEqual({ track_id: 8, player_id: 'p3' });
    expect(decisionOf(next, 2)).toBeUndefined();
  });

  it('moves a group named before, except marked fragments', () => {
    const named = [1, 2, 8].map((track_id) => ({ track_id, player_id: 'p1' }));
    const all = finishCluster(index, named, group, new Set(), 'p2').next;
    expect([1, 2, 8].map((id) => decisionOf(all, id)?.player_id)).toEqual(['p2', 'p2', 'p2']);
    const kept = finishCluster(index, named, group, new Set([8]), 'p2').next;
    expect([1, 2, 8].map((id) => decisionOf(kept, id)?.player_id)).toEqual(['p2', 'p2', 'p1']);
  });

  it('keeps the decisions of a mixed group', () => {
    const mixed = [
      { track_id: 1, player_id: 'p1' },
      { track_id: 2, player_id: 'p3' },
    ];
    const { next } = finishCluster(index, mixed, group, new Set(), 'p2');
    expect([1, 2, 8].map((id) => decisionOf(next, id)?.player_id)).toEqual(['p1', 'p3', 'p2']);
  });

  it('excludes a group as not a match player', () => {
    const { next } = finishCluster(index, [], group, new Set(), 'exclude');
    expect(next.map((a) => a.excluded_reason)).toEqual(['Не игрок матча', 'Не игрок матча', 'Не игрок матча']);
  });

  it('skips a fragment seen together with the chosen player and names the blocker', () => {
    const result = finishCluster(index, base, groupOf(3), new Set(), 'p1');
    expect(result.skipped).toEqual([3]);
    expect(result.blockedBy).toEqual({ 3: 1 });
    expect(result.next).toEqual(base);
  });
});

describe('new player from a roster placeholder', () => {
  it('lists placeholders of a side by number', () => {
    expect(placeholders(run, 'home').map((p) => [p.id, p.number])).toEqual([
      ['p1', 1],
      ['p2', 2],
      ['p3', 3],
    ]);
    expect(placeholders(run, 'away').map((p) => p.id)).toEqual(['p9']);
    const named = {
      ...run,
      context: { ...run.context, rosters: run.context.rosters.map((p) => ({ ...p, display_name: 'Иван Петров' })) },
    } as AnalysisRun;
    expect(placeholders(named, 'home')).toEqual([]);
  });

  it('takes the first free placeholder: no decisions and not marked absent', () => {
    expect(nextPlaceholder(run, 'home', [], [])).toBe('p1');
    expect(nextPlaceholder(run, 'home', base, [])).toBe('p3');
    expect(nextPlaceholder(run, 'home', base, ['p3'])).toBeNull();
  });
});
