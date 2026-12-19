"""Opt-in public projection of match-local, anonymous opponent IDs.

The private report is never a source of public names, scores or coordinates.
Rebuild them from verified windows and the same action ledger before exporting.
"""

import hashlib
import json
from collections import defaultdict
from itertools import pairwise
from types import SimpleNamespace

import polars as pl

from aifootball.analytics.kit_identity import make_identities
from aifootball.analytics.opponent_movement import movement_report
from aifootball.analytics.opponent_stats import opponent_stats
from aifootball.service.ratings.schemas import MatchPointsView
from aifootball.service.ratings.team_stats import positions_from_maps


def _aliases(evidence, snapshot, run, side):
    if evidence.get('run_id') != run or evidence.get('roster_candidates') != []:
        raise ValueError('Anonymous video export requires a matching run without named candidates')
    windows = evidence['bindings']
    frozen = {
        t.get('split_from', t['track_id']) for t in snapshot['tracks'] if str(t['track_id']) in snapshot['assigned']
    }
    by_id, by_track = defaultdict(list), defaultdict(list)
    for w in windows:
        if w['track_id'] in frozen or any(type(w[k]) is not int for k in ('track_id', 'start_ms', 'end_ms')):
            raise ValueError('Conflicting or invalid opponent observation')
        by_id[w['player_id']].append(w)
        by_track[w['track_id']].append(w)
    for groups in (by_id, by_track):
        for observations in groups.values():
            if any(a['end_ms'] > b['start_ms'] for a, b in pairwise(sorted(observations, key=lambda x: x['start_ms']))):
                raise ValueError('Overlapping opponent observations')

    # Regenerate IDs using the first accepted observation, never trust an arbitrary private UUID or label.
    intervals = [dict(w, mode=w['player_id']) for w in windows]
    expected = make_identities(snapshot['match_id'], run, side, intervals, [])
    if expected['bindings'] != sorted(windows, key=lambda w: (w['player_id'], w['track_id'], w['start_ms'])):
        raise ValueError('Invalid match-local opponent ID or intervals')
    aliases = [{k: p[k] for k in ('player_id', 'display_name', 'side')} for p in expected['aliases']]
    private = evidence['aliases']
    if (
        not aliases
        or len(aliases) != len(private)
        or len({p['display_name'] for p in aliases}) != len(aliases)
        or {p['player_id'] for p in private if p['side'] == side} != by_id.keys()
    ):
        raise ValueError('Missing, duplicate or wrong-side opponent ID')
    # Preserve the processor's ordering for rating tie-breaks, but never copy private fields.
    generated = {p['player_id']: p for p in aliases}
    return [generated[p['player_id']] for p in private]


def _replay_movement(package, analysis, data, artifacts):
    """Use published halves, even when the automatic ledger covers a longer recording."""
    periods = {p['key']: p['spans'] for p in analysis['periods']}
    spans = periods[analysis['primary_period_key']]
    meta = json.loads((artifacts / 'meta.json').read_bytes())
    if (
        len(spans) != 2
        or periods.get('h1') != spans[:1]
        or periods.get('h2') != spans[1:]
        or analysis['pitch'] != package.report['pitch']
        or meta.get('source_sha256') != package.manifest['source_video']['sha256']
        or meta.get('camera_profile_id') != package.manifest['camera_profile_id']
    ):
        raise ValueError('Incompatible opponent movement source or periods')
    state = pl.read_parquet(artifacts / 'state.parquet')
    replay = movement_report(state, artifacts, meta, package, data['evidence']['bindings'], spans)
    if replay != data.get('movement'):
        raise ValueError('Opponent movement does not match the reviewed observations')
    return replay['players']


def add_opponent_positions(stats, analysis, aliases):
    """Rotate both teams by the same rule, using the published team heatmaps."""
    run = SimpleNamespace(report=analysis, manifest=analysis, side_map=analysis['side_map'])
    teams = {side: team for team, side in run.side_map.items()}

    def maps(period):
        for alias in aliases:
            values = alias.get('period_metrics', {}).get(period['key'][1:])
            if values:
                yield teams[alias['side']], alias['player_id'], values['heatmap_s']

    positions, orientation = positions_from_maps(run, stats['period'], maps)
    if positions:
        if stats['positions_orientation'] not in (None, orientation):
            raise ValueError('Inconsistent pitch orientation for opponent positions')
        stats['positions_orientation'] = orientation
        stats['positions'].extend(positions)


def replay_opponents(
    package, snapshot, frozen_bytes, players_on_pitch, side, data, *, artifacts=None, analysis=None, pass_decisions=()
):
    run = package.manifest['run_id']
    if (
        side not in ('home', 'away')
        or data.get('side') != side
        or data.get('match_id') != snapshot['match_id']
        or data.get('run_id') != run
        or data.get('content_hash') != package.content_hash
        or data.get('snapshot_sha256') != hashlib.sha256(frozen_bytes).hexdigest()
        or data.get('players_on_pitch') != players_on_pitch
        or data['diagnostics'].get('source_sha256') != snapshot['video']['sha256']
    ):
        raise ValueError('Opponent report does not match approved side, package and frozen snapshot')
    evidence = data['evidence']
    aliases = _aliases(evidence, snapshot, run, side)
    current = opponent_stats(
        package, snapshot, evidence['bindings'], side=side, players_on_pitch=players_on_pitch, aliases=aliases
    )
    if current != data['view']:
        raise ValueError('Opponent report is stale or differs from replay')
    active = {p['player_id']: p for p in aliases if p['player_id'] in current['players']}
    if not active:
        raise ValueError('No anonymous players with recorded actions')
    if artifacts is not None:
        movement = _replay_movement(package, analysis, data, artifacts)
        for pid, alias in active.items():
            alias.update(movement.get(pid, {}))
    if pass_decisions:
        # Keep the original public cohort even if its only action was rejected.
        current = opponent_stats(
            package,
            snapshot,
            evidence['bindings'],
            side=side,
            players_on_pitch=players_on_pitch,
            aliases=aliases,
            pass_decisions=pass_decisions,
        )
        for row in current['rows']:
            if row['identity'] == 'reviewed_pass' and row['side'] == side and row['player_id'] not in active:
                raise ValueError('Pass review cannot introduce an unpublished opponent')
    return current, active


def extend_rating(original, current, active, side):
    """The pre-existing cohort must survive the replay unchanged, including the breakdown."""
    scoring = MatchPointsView.model_validate(current['rating']).model_dump(mode='json')
    before = {p['player_id']: p for p in original['items']}
    rows = {p['player_id']: p for p in scoring['items']}
    if (
        side in original['ready_sides']
        or set(scoring['ready_sides']) - {side} != set(original['ready_sides'])
        or scoring['model_version'] != original['model_version']
        or scoring['policy'] != original['policy']
        or len(rows) != len(scoring['items'])
        or not before.keys() <= rows.keys()
        or before.keys() & active.keys()
    ):
        raise ValueError('Conflicting rating cohort or policy')
    for pid, row in before.items():
        if rows[pid] | {'display_name': row['display_name']} != row:
            raise ValueError('Opponent replay would change an existing rating')

    goals = scoring['missing']['goals_by_side'][side]
    if side in scoring['ready_sides'] and (
        goals['total'] - goals['without_author'] < scoring['policy']['goal_authors_min'] * goals['total']
        or not active.keys() <= rows.keys()
    ):
        raise ValueError('Insufficient goal coverage or missing opponent ratings')
    items = list(original['items'])
    for pid, row in rows.items():
        if pid in active:
            if row['side'] != side or side not in scoring['ready_sides']:
                raise ValueError('Unexpected opponent rating')
            items.append(row | {'display_name': active[pid]['display_name']})
        elif pid not in before and (row['side'] != side or pid in current['players'] or row['parts']):
            raise ValueError('Unexpected rated participant')
    # A legacy placeholder can have a base score from a brief observation with no actions.
    if scoring['best_player_id'] not in {p['player_id'] for p in items}:
        scoring['best_player_id'] = None
    scoring.update(items=items, video_aliases=list(active.values()), video_preview=True, complete=False)
    return scoring
