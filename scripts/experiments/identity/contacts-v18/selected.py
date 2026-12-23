"""Directional handoff policy for an unseen window. Pure read-only scoring.

Input: one candidate feature dict from features18.gen, one window summary from
signals18.marks, a context record without annotations and explicit protection.
The caller owns all state. No roster or evaluation identifiers are used.
"""


def route(x, window, context, *, protected, previous, allow_review=False, forest_score=None):
    if protected or 'referee' in (context['srole'], context['drole']):
        return None
    if previous:
        return 'previous'
    if context['srole'] != context['drole']:
        return None
    same = context['steam'] is not None and context['steam'] == context['dteam']
    pre = x['past'] >= 0.5 and x['seed'] >= 0.5
    if x['matches'] < 3:
        return None
    if not x['leader']:
        if (
            allow_review
            and pre
            and window['lost40'] >= 2
            and x['sam'] >= 0.5
            and x['sam_gap'] >= -0.18
            and x['conflicts'] > 0
            and forest_score is not None
            and forest_score >= 0.45
        ):
            return 'alternative'
        return None
    if (
        window['duo'] >= 0.75
        and x['sam'] >= 0.65
        and x['sam_gap'] >= (0.10 if allow_review else 0.15)
        and window['lost40'] >= 1
    ):
        return 'joint'
    if (
        pre
        and x['ret'] >= 0.5
        and x['rev'] >= 0.55
        and x['sam_gap'] >= 0.18
        and x['sam'] >= 0.70
        and window['lost40'] >= 2
        and (same or x['pre_alt'] == 0)
    ):
        return 'fragment'
    independent = (
        (x['flow'] >= 0.5 and x['flow_gap'] > 0.1)
        or (x['raw_old_duration'] <= 0.6 and x['after'] >= 6)
        or (x['rev'] > 0 and x['pre_alt'] <= 1)
    )
    if pre and x['sam'] >= 0.90 and x['sam_gap'] >= 0.5 and window['lost40'] >= 2 and independent:
        return 'strong'
    if (
        x['seed'] >= 1.0
        and window['preoverlap'] <= 0.25
        and window['lost40'] >= 3
        and x['sam'] >= 0.60
        and x['sam_gap'] >= 0.35
    ):
        return 'early'
    return None


def choose(candidates, window, *, allow_review=False):
    # Decline ambiguous or blocked winners rather than silently taking a runner-up.
    if any(c['previous'] and c['protected'] for c in candidates):
        return None
    stages = ('previous', 'joint', 'fragment', 'strong', 'early', 'alternative')
    votes = []
    for c in candidates:
        if c['previous'] and 'referee' in (c['context']['srole'], c['context']['drole']):
            return None
        branch = route(
            c['features'],
            window,
            c['context'],
            protected=c['protected'],
            previous=c['previous'],
            allow_review=allow_review,
            forest_score=c.get('forest_score'),
        )
        if branch:
            votes.append((stages.index(branch), c['features']['j'], branch))
    if not votes:
        return None
    top = min(k for k, _, _ in votes)
    lead = [(v, y) for k, v, y in votes if k == top]
    return lead[0] if len(lead) == 1 else None
