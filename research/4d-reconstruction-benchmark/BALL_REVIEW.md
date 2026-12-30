# Offline second pass for the ball

Run in this directory with the local goal-replay environment. Set `ROOT` to the replay output directory with source timings and flight-impacts data. `PREVIOUS` is the frozen first-pass directory containing data, base and report. The two local weights used for this experiment were the Hall2 and HSE ball detectors. Keep all videos, weights, measurements and scene exports under ignored local paths.

## Recompute from the saved evidence

```sh
python ball_review.py "$ROOT" private/ball57 private/shadow57
python -m pytest -q test_ball_review.py test_ball_flight.py
```

The first command replaces the computed data and reports in the last directory. It does not rebuild videos. The tests use generated trajectories and patches.

## Rebuild the evidence

Use an empty output directory for a fresh run. The index contains the number of frames, FPS and SHA-256 of each **previous output** scene. When evaluating the same frozen revision, reuse its index.

```sh
PREVIOUS=private/ball57
OUT=private/ball-rescan-new
mkdir "$OUT"
cp private/shadow57/index.json "$OUT/"
python ball_rescan.py "$ROOT" "$PREVIOUS/data" "$OUT/index.json" "$HALL2_WEIGHTS" "$OUT" --device mps
python ball_shadows.py "$ROOT" "$PREVIOUS/data" "$OUT" "$OUT/index.json"
python ball_verify_crops.py "$ROOT" "$PREVIOUS" "$OUT" "$HSE_WEIGHTS" --device mps
python ball_review.py "$ROOT" "$PREVIOUS" "$OUT"
```

- The first detector searches broadcast crops at source frame times around missing, elevated and suspect measurements. Candidate matches in gaps need local temporal support. A second detector checks the center at two scales. Its wider search also tests for missed lobs that disagree with the original track.
- Dark elliptical regions below the ball provide possible shadow tracks. Height uses a local scale calibrated from an adjacent arc or jointly estimated through a bounce. Mirrored images use the projection of a virtual ball below the floor. These estimates depend on the assumed contact times, ball radius, light and camera calibration.
- The regularizer limits lateral jitter during free motion. Turn boundaries, near-player frames and flight spans restrict edits. Gaps without coordinates retain their original status. The only modified scene field is the ball position.
- Both versions use the first pass’s original free-play mask and flight exclusions. Adjacent opposite turns above 5 degrees count as a short zigzag. A turn above 20 degrees can also be a real impact. Error against the old detector includes erroneous marks on other objects. Agreement with measurements used in the fit is an internal diagnostic. Neither score measures absolute 3D accuracy.

## Prediction and paired ball / Man Base adjustment

Use the archived detections, camera calibration and confirmed secondary observations from the previous passes. Run from this directory. The frozen pose directory holds one float32 rig file and one ball override JSON per scene. Keep these inputs and the approved appearances unchanged. Use a fresh output directory for each comparison.

```sh
set -e
B=private/look57
G="$HOME/AI-football/output/goal-replay"
W="$B/duet-new"
mkdir "$W"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q test_ball_duet.py test_ball_review.py test_ball_flight.py
python ball_modes_eval.py private "$G" "$W/forecast.csv"
python ball_holes_eval.py private "$G" "$W/masked.csv"
python ball_duet.py private "$G" "$B/pivotfix/poses" "$B/pivotfix/mesh/surface.bin" "$W/poses" --workers 4
python ball_duet_audit.py private "$G" "$B/pivotfix/poses" "$B/pivotfix/mesh/surface.bin" "$W/poses" "$W/audit"
python kit_pack.py private "$G/back-names57/confirmed" "$B/facial/approved.json" "$W/pack" --motion "$W/poses"
```

- The forward test cuts both input buffers at the prediction time and requires four consecutive observations. It scores the selected path against the same future detector mark as a constant-velocity fit over the last four ground intersections. The destination camera is used for scoring. Calibration, eligibility flags and marks come from offline processing. Windows overlap and the development games are reused. The test measures projected pixel error, without independent depth or live-tracker ground truth.
- The separate offline test hides disjoint blocks per duration. It gives the estimator both outside histories, compares against a ground-plane line, and scores only hidden observations. The linear fallback stays active for gaps through 200 ms. In the actual scene fit only supported proposals are used as soft constraints. Existing detections and unknown frames keep their visibility flags.
- The joint pass uses the existing 3D track, image observations, competing motion states, sparse offsets for near-ball boots and leg IK. Motion inconsistent with an overlapping kick can veto a contact. Track IDs are local diagnostic references. Contact errors on selected constraints measure fit, not correct player attribution. For an isolated smoke test append `--keys d713 f77` to the solver command. Audit and packaging require the complete scene set.
- The audit reloads saved floats and JSON. It compares distances to boot vertices on the same broad-phase candidates and checks a linear relative chord for each vertex between consecutive frames of the same leg. Signed distances below −5 mm count as penetrations. Chords indicate risks, not resolved subframe trajectories. The audit uses the original free-play mask and flight exclusions for both turn counts. The per-scene solver report uses a tighter local mask for internal diagnostics. No publication or edits to confirmed records are performed.

## Continuous boot contact and knee smoothing

The input called `duet` below is the saved, unpacked output of the paired pass, including its per-scene report. Use that same run’s parent for the corner comparison and the original broad-phase selection. Work in a new directory under the ignored local tree.

```sh
set -e
B=private/look57
G="$HOME/AI-football/output/goal-replay"
W="$B/arcstep-new"
mkdir "$W"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q test_ball_arcstep.py test_ball_duet.py test_ball_review.py test_ball_flight.py
python ball_arcstep.py private "$G" "$B/pivotfix/poses" "$B/duet/poses" "$B/duet/mesh/surface.bin" "$W/poses" --workers 4
python ball_duet_audit.py private "$G" "$B/duet/poses" "$B/duet/mesh/surface.bin" "$W/poses" "$W/audit" --selection "$B/pivotfix/poses"
python kit_trace_eval.py private "$B/duet/poses" "$B/duet/mesh/surface.bin" "$W/poses" "$W/run.csv"
python kit_field_eval.py private "$B/duet/poses" "$B/duet/mesh/surface.bin" "$G/flight-impacts/inputs.json" "$B/duet" "$W/poses" "$W/field.csv"
python kit_pack.py private "$G/back-names57/confirmed" "$B/facial/approved.json" "$W/pack" --motion "$W/poses"
python ball_pack_check.py private "$B/duet/mesh/surface.bin" "$B/duet/pack" "$W/pack" "$W/packed-check"
```

- The knee pass solves for bend direction and free-leg flex per contiguous track. It tests the resulting skinned soles for changed support, and rejects a leg sequence if it creates a rapid rotation or loss of support. Knee statistics use the world-space second difference in metres multiplied by squared FPS.
- The contact pass targets the minimum along each relative linear chord. It penalizes new heading changes against the previous fit in open play and can include a lifted foot when ball-only adjustments fail. Selected contacts are retained by track, side and time. A small normal offset protects against matrix rounding. No clip names or manually selected frame numbers enter the solver.
- Compare the original cohort with `--selection`. The independent packed check reconstructs the viewer matrices in slot order and tests each consecutive visible pair of the same track and side, without an ankle-distance cutoff. Compare the signed millimetre gaps in the detail CSV. The model samples boot vertices below 14 cm in the rest mesh and assumes a ball radius of 10.5 cm. It does not certify triangle intersections or the physical trajectory between exposures.

## Low contacts, knee dynamics and boot faces

Use the previous Arcstep poses and reports as the fixed baseline. The parent supplies the trajectory before boot corrections. Keep the matching surface.bin and faces.bin together. The geometry stage requires both.

```sh
set -e
B=private/look57
G="$HOME/AI-football/output/goal-replay"
W="$B/strike-new"
mkdir "$W"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q test_ball_strike.py test_ball_arcstep.py test_ball_duet.py test_ball_review.py test_ball_flight.py
python ball_arcstep.py --strike private "$G" "$B/pivotfix/poses" "$B/arcstep/poses" "$B/arcstep/mesh/surface.bin" "$W/poses" --workers 4
python ball_duet_audit.py private "$G" "$B/arcstep/poses" "$B/arcstep/mesh/surface.bin" "$W/poses" "$W/audit" --selection "$B/pivotfix/poses"
python kit_trace_eval.py private "$B/arcstep/poses" "$B/arcstep/mesh/surface.bin" "$W/poses" "$W/run.csv"
python kit_field_eval.py private "$B/arcstep/poses" "$B/arcstep/mesh/surface.bin" "$G/flight-impacts/inputs.json" "$B/arcstep" "$W/poses" "$W/field.csv"
python kit_pack.py private "$G/back-names57/confirmed" "$B/facial/approved.json" "$W/pack" --motion "$W/poses"
python ball_pack_check.py private "$B/arcstep/mesh/surface.bin" "$B/arcstep/pack" "$W/pack" "$W/packed-check" --events "$B/arcstep/poses" --triangles
```

- A soft height constraint applies to short gaps between observations. It requires a low parent trajectory consistent with both visible endpoints, a nearby boot and a peak introduced in a later pass. A monocular gap has no independent height measurement.
- Frame, track and foot are fixed for the contact comparison. Exclude ambiguous contacts. Keep all adjacent pairs with known ball positions and matching player track and foot in the packed check, including pairs outside the original candidate selection.
- The knee pass evaluates acceleration and jerk per uninterrupted track. It selects a filter using the pooled scene statistics. Check both the 95th percentile and the median on the paired scenes, along with holdout reprojection, sole support and sliding. These are engineering diagnostics on the same scenes used for tuning.
- The vertex and surface metrics differ. The surface check includes faces whose three rest vertices are on the same side below 14 cm. It bounds squared distances under linear interpolation of all vertices and the ball centre, subdividing candidate intervals to a distance tolerance of 2 micrometres. It runs on fitted and rounded matrices during refinement. Independently decode the saved output and rerun the check. In packed-check/surfaces.csv, moving=0 marks a frame and moving=1 marks the interval starting at that frame. Only minima within 21 mm are logged. Join static minima to contacts.csv by scene, frame, track and side. Negative gaps indicate overlap. The bound applies to the model's linear trajectories and the selected boot geometry.
- All outputs remain local. These commands do not update confirmed scenes or publish anything.

## Keep the timing and narrow the gap on the boot mesh

Run the contact pass on the previous Strike output. Pass its Arcstep parent to identify scenes with worse knee medians. Use the same complete cohort to compute the baseline acceleration thresholds even when rendering only a subset. Keep faces.bin beside surface.bin.

```sh
set -e
B=private/look57
G="$HOME/AI-football/output/goal-replay"
W="$B/touch-new"
mkdir "$W"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q test_ball_touch.py test_ball_strike.py test_ball_arcstep.py test_ball_duet.py test_ball_review.py test_ball_flight.py
python ball_arcstep.py private "$G" "$B/arcstep/poses" "$B/strike/poses" "$B/strike/mesh/surface.bin" "$W/poses" --touch --workers 4
python ball_duet_audit.py private "$G" "$B/strike/poses" "$B/strike/mesh/surface.bin" "$W/poses" "$W/audit" --selection "$B/pivotfix/poses"
python kit_trace_eval.py private "$B/strike/poses" "$B/strike/mesh/surface.bin" "$W/poses" "$W/run.csv"
python kit_field_eval.py private "$B/strike/poses" "$B/strike/mesh/surface.bin" "$G/flight-impacts/inputs.json" "$B/strike" "$W/poses" "$W/field.csv"
python kit_pack.py private "$G/back-names57/confirmed" "$B/facial/approved.json" "$W/pack" --motion "$W/poses"
python ball_pack_check.py private "$B/strike/mesh/surface.bin" "$B/strike/pack" "$W/pack" "$W/packed-check" --events "$B/strike/poses" --triangles
```

- A scene is eligible for additional knee filtering when its acceleration median rose relative to the parent. Select one profile per leg and uninterrupted track. Check the median, upper percentiles and RMS of acceleration and jerk and the number of acceleration samples above pooled reference thresholds. The holdout reprojection points are only used in evaluation.
- Preserve the original contact identity and time. Optimise a short window of ball positions with a small positive triangle gap target, floor bounds and penalties on positional, velocity and acceleration changes. For each unsafe interval, add a separating constraint weighted by the two endpoint contributions and repeat the surface check. Test both uncompressed and viewer-quantised matrices. Avoid the protected height samples and preserve missing detections.
- For contact gaps, join the moving=0 rows from packed-check/surfaces.csv with the fixed scene, frame, track and side in packed-check/contacts.csv. Validate all adjacent intervals separately with moving=1. The resolution and linear interpolation assumptions from the preceding section still apply. The selected events and the model's distances are internal diagnostics. Footage from one camera cannot verify submillimetre distances.
