"""V54. Propose changes on frozen V53 paths and publish disjoint, complete solutions."""

from copy import copy

import numpy as np

from aifootball.perception.contact_gaps import contact_gaps
from aifootball.perception.keeper_crossings import _publish, _validate
from aifootball.perception.keeper_repair import _Court
from aifootball.perception.multi_contact import multi_contacts
from aifootball.perception.occluded_exchange import occluded_exchanges


def _unchanged_prefix(v, plan, motion, protected):
    """Allow a later contact only beyond all previously repaired motion edges and feet."""
    allowed = set()
    for event in motion:
        k = event['root']
        if k not in plan.routes or k in protected or event['reason'] != 'accepted':
            continue
        if not event['edges'] or k not in v.seq:
            continue
        end = max(max(e['frames']) for e in event['edges'])
        end = max([end] + [e['frame'] for e in event.get('feet', [])])
        z = v.seq[k]
        head = z[v.frame[z] <= end]
        team, role, q = plan.routes[k]
        if (
            len(head)
            and v.frame[head[-1]] == end
            and len(q) > len(head)
            and np.array_equal(head, q[: len(head)])
            and np.all(v.team[head] == team)
            and np.all(v.role[head] == role)
            and not set(plan.estimates).intersection(head)
        ):
            allowed.add(k)
    return allowed


def _check(v, plan, motion, protected):
    mode = plan.event['mode']
    split_owner = None
    if mode == 'multi_split':
        fresh = set(plan.routes).difference(v.seq)
        if len(fresh) != 1:
            return 'invalid_split'
        split_owner = fresh.pop()
    elif mode == 'occluded_double':
        allowed = _unchanged_prefix(v, plan, motion, protected)
        if allowed:
            v = copy(v)
            v.reserved = v.reserved - allowed
            plan.event['preserved_motion'] = sorted(allowed)
    return _validate(v, plan, allow_sideline=mode == 'occluded_sideline', split_owner=split_owner)


def recover_contacts(rows, venue, features, kit, registration, motion, contacts):
    if (
        rows.is_empty()
        or features is None
        or kit is None
        or registration is None
        or venue.H is None
        or not venue.frame_width
        or not venue.frame_height
    ):
        return rows, []
    ordered = rows.with_row_index('_position').sort('ts', 'frame_id', 'track_id')
    v = _Court(ordered, venue, features, kit, registration, motion)
    protected = set()
    for event in contacts:
        if event['reason'] == 'accepted':
            protected.update(event.get('tracks', []))
            protected.update(i for i, _ in event.get('ignored', []))
            for move in event.get('moves', []):
                protected.update((move['owner'], move['source']))
    v.reserved.update(protected)
    journal, plans = [], []
    for propose in (contact_gaps, multi_contacts, occluded_exchanges):
        for plan, reason in propose(v):
            event = plan.event
            journal.append(event)
            reason = reason or _check(v, plan, motion, protected)
            if reason:
                event['reason'] = reason
                continue
            event['routes'] = [
                dict(owner=k, team=team, role=role, frames=v.frame[q[[0, -1]]].tolist(), count=len(q))
                for k, (team, role, q) in plan.routes.items()
            ]
            plans.append(plan)
    return _publish(v, plans).sort('_position').drop('_position'), journal
