"""Fresh calculations select V54. Inputs are synthetic, no weights or annotations required."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from aifootball import schemas
from aifootball.cli import build_parser, main
from aifootball.perception import sports_appearance as sports
from aifootball.perception.association import associate_people
from aifootball.perception.camera_motion import BOX
from aifootball.perception.identity_track import track_people
from aifootball.perception.kit_samples import KEYS, SHAPE
from conftest import write_video
from test_cli import _runner_detections

KEEPER_VERSIONS = tuple(f'v{generation}' for generation in range(43, 55))


@pytest.mark.parametrize('command', ['track', 'run', 'process-job'])
def test_fresh_commands_default_to_v54(command):
    args = (
        ['--job', 'job.zip', '--output', 'result.zip'] if command == 'process-job' else ['--match', 'x', '--venue', 'v']
    )
    parser = build_parser()
    argv = [command, *args, '--video', 'source.mp4']
    defaults = parser.parse_args(argv)
    assert (defaults.tracker, defaults.identity_version) == ('identity', 'v54')
    for tracker in ('auto', 'bytetrack', 'arc-gta'):
        assert parser.parse_args([*argv, '--tracker', tracker]).tracker == tracker
    with pytest.raises(SystemExit) as conflict:
        parser.parse_args([*argv, '--tracker', 'arc-gta', '--identity-version', 'v54'])
    assert conflict.value.code == 2
    assert parser.parse_args([*argv, '--identity-version', 'v42']).identity_version == 'v42'
    for version in KEEPER_VERSIONS:
        assert parser.parse_args([*argv, '--identity-version', version]).identity_version == version


def test_service_default_and_explicit_tracker(monkeypatch):
    from aifootball.service.config import Settings

    monkeypatch.delenv('ANALYSIS_VIDEO_TRACKER', raising=False)
    assert Settings(database_url='test', _env_file=None).analysis_video_tracker == 'identity'
    monkeypatch.setenv('ANALYSIS_VIDEO_TRACKER', 'bytetrack')
    assert Settings(database_url='test', _env_file=None).analysis_video_tracker == 'bytetrack'


def _feature_banks(tmp_path, detections):
    reid = tmp_path / 'reid.npz'
    kit = tmp_path / 'kit.npz'
    np.savez(
        reid,
        frame_id=detections['frame_id'].to_numpy(),
        boxes=detections.select(BOX).to_numpy(),
        vectors=np.ones((len(detections), 5)),
    )
    np.savez(
        kit, samples=np.zeros((len(detections), *SHAPE), np.float32), **{k: detections[k].to_numpy() for k in KEYS}
    )
    return ['--reid-features', str(reid), '--kit-features', str(kit)]


def test_default_track_matches_explicit_v54_and_preserves_versioned_journals(venue, tmp_path, monkeypatch):
    from aifootball.perception import motion_repair

    detections = _runner_detections()
    raw = track_people(detections, venue)
    with pytest.raises(ValueError, match='V54'):
        associate_people(raw, venue)
    banks = _feature_banks(tmp_path, detections)
    seen = []
    original = motion_repair.repair_motion

    def observe(rows, venue, events, registration):
        assert (venue.frame_width, venue.frame_height) == (400, 200)
        assert registration['frame_id'].n_unique() == 30
        seen.append(len(rows))
        return original(rows, venue, events, registration)

    monkeypatch.setattr(motion_repair, 'repair_motion', observe)
    results = []
    for mode, flags in [
        ('default', []),
        ('explicit', ['--identity-version', 'v54']),
        *((version, ['--identity-version', version]) for version in KEEPER_VERSIONS),
    ]:
        folder = tmp_path / mode
        schemas.write(detections, folder / 'detections.parquet', 'detections')
        (folder / 'meta.json').write_text(json.dumps({'frame_width': 400, 'frame_height': 200}))
        assert main(['track', '--match', str(folder), '--venue', str(venue.root), *banks, *flags]) == 0
        journal = json.loads((folder / 'track-decisions.json').read_text())
        version = mode if mode.startswith('v') else 'v54'
        assert journal['identity_version'] == version and journal['witness_passes'] == ['rev_local']
        assert journal['kit_source'] == journal['reid_source'] == 'bank'
        sources = json.loads((folder / 'track-sources.json').read_text())
        assert sources['identity_version'] == version
        assert 'interpolated_feet' in sources and 'visual_ids' in sources
        generation = int(version[1:])
        for introduced, event_key, count_key in (
            (44, 'keeper_repairs', 'keeper_reasons'),
            (45, 'keeper_contacts', 'keeper_contact_reasons'),
            (45, 'keeper_roles', 'keeper_role_reasons'),
            (46, 'keeper_recovery', 'keeper_recovery_reasons'),
            (47, 'keeper_intervals', 'keeper_interval_reasons'),
            (48, 'keeper_edges', 'keeper_edge_reasons'),
            (49, 'keeper_context', 'keeper_context_reasons'),
            (50, 'keeper_paths', 'keeper_path_reasons'),
            (51, 'keeper_crossings', 'keeper_crossing_reasons'),
            (52, 'keeper_sequences', 'keeper_sequence_reasons'),
            (53, 'field_exchanges', 'field_exchange_reasons'),
            (54, 'contact_recoveries', 'contact_recovery_reasons'),
        ):
            if generation >= introduced:
                assert journal[event_key] == [] and journal[count_key] == {}
            else:
                assert event_key not in journal and count_key not in journal
        results.append((schemas.read(folder / 'tracks.parquet', 'tracks'), journal))
    assert seen == [len(raw)] * len(results)
    assert results[0][0].equals(results[1][0]) and results[0][1] == results[1][1]
    assert all(results[0][0].equals(x[0]) for x in results[2:])


def test_v52_only_accepted_sequence_repairs_change_provenance(venue, tmp_path, monkeypatch):
    from aifootball.perception import keeper_sequences

    detections = _runner_detections()
    schemas.write(detections, tmp_path / 'detections.parquet', 'detections')
    (tmp_path / 'meta.json').write_text(json.dumps({'frame_width': 400, 'frame_height': 200}))
    banks = _feature_banks(tmp_path, detections)
    events = [
        {'reason': 'accepted', 'ignored': [[3, 5]], 'feet': [{'owner': 1, 'frame': 5, 'after': [12, 14]}]},
        {'reason': 'ambiguous', 'ignored': [[4, 6]], 'feet': [{'owner': 2, 'frame': 6, 'after': [23, 24]}]},
    ]

    def repair(rows, venue, features, kit, registration, motion, contacts):
        assert '_sample' in rows.columns
        return rows, events

    monkeypatch.setattr(keeper_sequences, 'repair_keeper_sequences', repair)
    args = ['track', '--match', str(tmp_path), '--venue', str(venue.root), *banks, '--identity-version', 'v52']
    assert main(args) == 0
    journal = json.loads((tmp_path / 'track-decisions.json').read_text())
    assert journal['keeper_sequences'] == events
    assert journal['keeper_sequence_reasons'] == {'accepted': 1, 'ambiguous': 1}
    sources = json.loads((tmp_path / 'track-sources.json').read_text())
    assert sources['duplicate_observations'] == [[3, 5]]
    assert sources['interpolated_feet'] == [[1, 5, 12, 14]]


@pytest.mark.parametrize(
    'flags',
    [[], *[['--identity-version', version] for version in KEEPER_VERSIONS]],
)
def test_no_silent_fallback_or_overwrite_when_inputs_missing(tmp_path, venue, flags):
    args = ['track', '--venue', str(venue.root), '--match', str(tmp_path), '--models', str(tmp_path)]
    args.extend(flags)
    target = tmp_path / 'tracks.parquet'
    target.write_bytes(b'old')
    with pytest.raises(ValueError, match='--video'):
        main(args)
    video = write_video(tmp_path / 'clip.mp4', size=(400, 200))
    (tmp_path / 'meta.json').write_text(json.dumps({'video': str(video)}))
    with pytest.raises(ValueError, match='sports_model'):
        main(args)
    (tmp_path / sports.MODEL_NAME).write_bytes(b'untrusted')
    with pytest.raises(ValueError, match='контрольная сумма'):
        main(args)
    assert target.read_bytes() == b'old'


def test_thinning_never_copies_evidence_or_skips_contact(venue):
    # Seven stable observations at 25 fps, followed by two competing boxes.
    d = (
        _runner_detections()
        .filter(pl.col('x1') < 100)
        .head(8)
        .with_columns(ts=pl.col('frame_id') / 25, x1=pl.lit(10.0, dtype=pl.Float32), x2=pl.lit(30.0, dtype=pl.Float32))
    )
    d = pl.concat([d, d.tail(1).with_columns(x1=pl.col('x1') + 6, x2=pl.col('x2') + 6)])
    mask = sports.independent_samples(d, d, replace(venue, target_fps=25), None)
    assert np.flatnonzero(mask).tolist() == [0, 6, 7, 8]
    assert np.array_equal(sports.independent_samples(d, d.reverse(), venue, None), mask[::-1])
