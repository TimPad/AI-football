"""Re-score the same frozen video windows against the preceding version."""

from pathlib import Path

from scripts.camera_edges import compare_windows
from scripts.tactical_review import write_csv


def report(baseline: Path, cache: Path, dest: Path, *, v11: bool = False):
    versions = ('v10', 'v11') if v11 else ('v9', 'v10')
    rows, summary = compare_windows(baseline, cache, dest, versions)
    complete = sum(r['complete'] for r in rows if r['kind'] == 'kick_in')
    if complete != 25:
        raise ValueError(f'Expected 25 complete {versions[0]} kick-ins, got {complete}')
    write_csv(dest / 'edges.csv', rows)
    write_csv(dest / 'edge_summary.csv', summary)
    return summary
