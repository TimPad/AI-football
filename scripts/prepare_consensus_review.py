"""Build one immutable, private review from two V30 trial exports and an unfiltered organizer snapshot."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from uuid import UUID

from scripts.eval_chain_preview import team_tracks
from sqlalchemy.orm import Session

from aifootball.service.analysis.consensus_review import ConsensusReport, ConsensusRow, assignments, folder, source
from aifootball.service.analysis.hybrid import clashes
from aifootball.service.analysis.routes import scoped_run
from aifootball.service.config import Settings
from aifootball.service.db import make_engine


def label(person):
    number = person.get('shirt_number')
    return (f'№{number} · ' if number else '') + person['display_name']


def side_rows(tracks, owners, players, profiles, trials):
    # Count only trials where the fragment was not shown as a reference.
    votes = defaultdict(Counter)
    examples = defaultdict(Counter)
    shown = Counter()
    for trial in trials:
        predicted = trial['v30']
        visible = set()
        for owner, refs in predicted['examples'].items():
            if len(refs) != 3 or len(set(refs)) != 3 or visible.intersection(refs) or not set(refs) <= tracks.keys():
                raise ValueError('Invalid reference tracks')
            if owner not in profiles and (owner not in players or any(owners.get(t) != owner for t in refs)):
                raise ValueError('References do not match the saved roster')
            if any(t in owners and owners[t] is None for t in refs):
                raise ValueError('Excluded example')
            visible.update(refs)
        shown.update(visible)
        for key, owner in predicted['predictions'].items():
            i = int(key)
            if i not in tracks or i in visible or owner not in predicted['examples']:
                raise ValueError('Invalid held-out track or profile')
            if i in owners and (owners[i] is None or owner in profiles):
                continue
            votes[i][owner] += 1
            examples[i, owner][tuple(predicted['examples'][owner])] += 1

    rows = []
    occupied = defaultdict(list)
    for i, owner in owners.items():
        if i in tracks and owner:
            occupied[owner].append(i)
    for i, hist in sorted(votes.items()):
        current = owners.get(i)
        # A rare disagreement is evidence for review, not a majority decision.
        other = [o for o in hist if o != current]
        owner = min(other or hist, key=lambda o: (-hist[o], o))
        if not current:
            occupied[owner].append(i)
        rows.append((i, current, owner, hist))
    for i, current, owner, hist in rows:
        refs = min(examples[i, owner], key=lambda ids: (-examples[i, owner][ids], ids))
        yield ConsensusRow(
            track_id=i,
            team=tracks[i]['team'],
            kind='free' if current is None else 'same' if current == owner else 'different',
            player_id=None if owner in profiles else UUID(owner),
            label=profiles[owner] if owner in profiles else players[owner],
            current=players[current] if current else None,
            examples=refs,
            votes=hist[owner],
            tested=len(trials) - shown[i],
            alternatives=sum(hist.values()) - hist[owner],
            overlap=any(i != j and clashes(tracks[i], tracks[j]) for j in occupied[owner]),
        )


def prepare(snapshot, sides, profiles):
    run = snapshot['run']
    owners = {int(i): a['player_id'] for i, a in snapshot['ass'].items()}
    roster = snapshot['context']['rosters'] + run['tracks'].get('manual_roster', [])
    rows = []
    count = len(sides['A']['trials'])
    if not count or not run['side_map_verified'] or run['identity_workflow'] == 'team':
        raise ValueError('Need a mapped organizer run and nonempty V30 trials')
    for team in 'AB':
        data = sides[team]
        if (data['source'], data['revision'], data['team'], len(data['trials'])) != (
            run['id'],
            run['revision'],
            team,
            count,
        ):
            raise ValueError('Stale or mismatched trial export')
        players = {p['player_id']: label(p) for p in roster if p['side'] == run['side_map'][team]}
        visual = profiles.get(team, {})
        if set(visual).intersection(p['player_id'] for p in roster):
            raise ValueError('Visual labels must be separate from roster players')
        tracks = team_tracks(run, team)
        rows.extend(side_rows(tracks, owners, players, visual, data['trials']))
    return ConsensusReport(source=source(SimpleNamespace(**run), owners), trials=count, rows=rows)


def install(root, db, mid, rid, report):
    run = scoped_run(db, mid, rid, lock=True)
    if source(run, assignments(db, rid)) != report.source:
        raise ValueError('Organizer state changed')
    dest = folder(root, mid, rid)
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = dest / 'report.json'
    payload = report.model_dump_json().encode()
    if target.exists() and target.read_bytes() == payload:
        return
    if target.exists() or (dest / 'verdicts.json').exists():
        raise FileExistsError('Refusing to overwrite an existing V30 review')
    with NamedTemporaryFile(dir=dest) as tmp:
        tmp.write(payload)
        tmp.flush()
        target.hardlink_to(tmp.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['snapshot', 'a', 'b']:
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--profiles', type=Path)
    parser.add_argument('--install', action='store_true', help='Install only if the saved organizer run still matches')
    args = parser.parse_args()

    def read(path):
        with gzip.open(path, 'rt') as f:
            return json.load(f)

    snapshot = read(args.snapshot)
    report = prepare(
        snapshot,
        {'A': read(args.a), 'B': read(args.b)},
        json.loads(args.profiles.read_bytes()) if args.profiles else {},
    )
    print(Counter((r.team, r.kind) for r in report.rows))
    if args.install:
        cfg = Settings()
        run = snapshot['run']
        with Session(make_engine(cfg.database_url)) as db:
            install(cfg.attachment_root, db, UUID(run['match_id']), UUID(run['id']), report)


if __name__ == '__main__':
    main()
