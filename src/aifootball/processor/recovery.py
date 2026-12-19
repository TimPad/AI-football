"""Private event candidates. Independent of the roster, protocol and publication."""

import polars as pl

from aifootball.analytics.finishes import ball_points, detect_finishes
from aifootball.analytics.keeper_rebound import rebound_saves
from aifootball.analytics.keeper_zone import locate_saves, zone_evidence
from aifootball.perception.scoring_video import live_windows, measure
from aifootball.processor.job import file_hash


def build_recovery(
    *,
    ledger,
    state,
    tracks,
    index,
    spans,
    venue,
    replays,
    board=None,
    registration=None,
    video=None,
    weights=None,
    raw=None,
):
    length, width = venue.length_m, venue.width_m
    if registration is not None and raw is not None:
        ledger = rebound_saves(
            ledger=ledger,
            state=state,
            tracks=tracks,
            index=index,
            spans=spans,
            venue=venue,
            replays=replays,
            registration=registration,
            raw=raw,
        )
    zones = zone_evidence(state, spans, index, length, width, replays)
    saves = locate_saves(ledger, state, zones, index, length, width)
    result = dict(zones=zones, saves=saves, goals=[], model_sha256=None)
    if not board or not board['goals'] or registration is None:
        return ledger, result

    if weights:
        result['model_sha256'] = file_hash(weights)
        samples = measure(video, weights, registration, live_windows(board, replays, spans), replays)
    else:
        samples = (
            raw.filter(pl.col('cls') == 'ball')
            .select('frame_id', 'ts', (pl.col('x1') + pl.col('x2')) / 2, (pl.col('y1') + pl.col('y2')) / 2, 'conf')
            .iter_rows()
        )
    points = ball_points(samples, registration, venue, replays)
    result['goals'] = detect_finishes(board, points, state, tracks, index, spans, replays, ledger, length, width)
    return ledger, result
