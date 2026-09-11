# Radio skill export — stage 1

This module is independent of model inference and serving. It reads HDF5 metadata
and source skill annotations without launching Isaac Sim or modifying source data.

Run with a Python environment containing h5py and the installed BDDL package:

```bash
python src/openpi/skill_data/export_radio.py \
  --raw-root /data/behavior_1k/2026-challenge-rawdata \
  --original-bddl ../behavior1k/bddl3/bddl/activity_definitions/turning_on_radio/problem0.bddl \
  --output radio-review-v1 --limit 1
```

Existing destinations are rejected. Omit `--limit` to export all 200 episode
bundles to a new destination. Each bundle contains a byte-for-byte parent BDDL
copy and a manifest with explicit scene object bindings, original annotation
intervals, primitive groupings, source hashes, and simulator version metadata.
The task and object bindings are checked against the BDDL parser; the parent goal
is checked structurally after export. Subtask goals never replace benchmark goals.

## Deliberately pending

- Annotation frame endpoints and alignment to the state/action timeline need replay validation.
- Skill success labels are `not_evaluated`, not inferred from the demonstration's task success.
- Atomic BDDL generation is pending monitor definitions. Navigation is not equated
  with BDDL `nextto`; declaring `grasped` in a domain is not proof of a usable backend binding.
- A radio press should establish `toggled_on`, but its segment-level interpretation
  still needs validation against replay state.
- Replay must restore each segment's actual entry state. The original parent's
  initial conditions must not be reused as the entry conditions for every skill.
- Rollback branches are retained as provenance only; they are not automatically failures.

Next stage: validate one episode's timeline and object state replay, implement
navigation completion with explicitly reviewed tolerances and temporal stability,
then export separate atomic goals and monitor metadata. Generated bundles remain
marked `draft_not_replay_validated` until those checks are implemented.

## Sample navigation monitor replay

`replay_navigation.py` restores recorded states 0–330 of episode 00000010 in
OmniGibson on slurm02 (Isaac Sim 5.1 environment `behavior_challenge`). This is
state playback, not action re-simulation or an OpenPI policy evaluation. The
wrapper's scene loading supports the recorded format; direct state restoration
avoids depending on `init_metadata` required by its full-episode playback method.
The current pilot files contain that metadata; the earlier sample inspection did not.
Episodes containing object transitions are explicitly refused for now.

`navigation.py` provides simulator-independent geometry and a resettable monitor.
Reset it for each planner command. Success requires distance, heading, planar
speed, and yaw rate to pass together for consecutive frames. Invalid measurements
return `unknown`; other non-success states return `running`. Timeout/failure and
planner integration remain future work. The monitor does not latch success.

Run the analysis from the openpi directory:

```bash
python src/openpi/skill_data/analyze_navigation.py \
  --measurements skill_exports/radio-navigation-replay-v1/measurements.json \
  --boundary 265 --output radio-navigation-analysis-new
```

The provisional criteria are 1.1 m to the radio center in XY, heading error at
most 15 degrees, speed at most 0.03 m/s, yaw rate at most 0.05 rad/s, and 15
consecutive samples. At 30 Hz those samples span 14/30 seconds. These thresholds
are exploratory; object-center proximity does not prove manipulation reachability.

The sample first passes at frame 268, whereas the annotation boundary is 265
(only 12 consecutive passing samples there). This 0.1-second discrepancy is
reported, not used to relabel the navigation segment. Endpoint conventions and
cross-episode tolerance calibration remain unresolved. Original BDDL and bundle
labels are unchanged. Inspect `radio-navigation-analysis-v1/report.json` and
`monitor.csv` for the measurements and distance sensitivity results.

## Multi-episode calibration and actuator diagnostics

`calibrate_radio.py OUTPUT STAGED_ANNOTATIONS` replays six selected episodes in
separate simulator processes. Selection spans sorted inventory positions
0, 39, 79, 119, 159, 199. Each replay covers frame zero through the supplied
navigation boundary plus 90 frames. This is a pilot, not a held-out validation set.
Run on slurm02 with the existing `behavior_challenge` environment and headless
flags used for the sample replay. Annotations are staged as copies because the
slurm02 node-local raw-data tree lacks the annotation directory.

`replay_navigation.py` now records all ordered joint positions/velocities, base
linear/angular velocity vectors, and the original action vector at each state.
The telemetry schema preserves joint names, base joint/action indices and source
controller settings. RGB snapshots are optional via `--snapshots`.

The pilot robot uses a holonomic base with X/Y/yaw virtual control joints.
Individual wheel joint, motor-current, torque, stepper, or IMU recordings are not
available in these raw demo datasets. Do not interpret simulator effort readings
or replay motor targets as original actuator telemetry. Source action commands
follow the same-index state, and are distinct from measured joint velocities.

`fingerprint_pilot.py STAGED_ANNOTATIONS OUTPUT_JSON` compares relevant source
arrays and scene metadata across nodes. Both nodes' pilot fingerprints match.
`summarize_calibration.py OUTPUT` exports the per-episode threshold sensitivity,
joint-motion correlations, and a boundary plot including source base commands.
All new joint/command signals remain diagnostic-only: they do not change the
navigation success predicate, original BDDL, or episode labels.

Artifacts: `skill_exports/radio-calibration-v2/`. The timeline audit covers all
200 annotations; 9 durations equal the raw action count, with the remainder
shorter. This does not establish an offset or justify rescaling annotations.
Episode 10's independent processed replay exactly matches the raw action array.
Semantic endpoint validation still requires reviewing the transition itself.

## Visual review and frozen candidate experiment

`review_navigation_events.py OUTPUT PLAN_JSON` renders selected ambiguous pilot
frames and collects four separate episodes. The plan and frozen experimental
criteria are in `skill_exports/navigation-review-inputs-v1/`. Job 2022 runs the
plan on slurm02. `navigation-event-review-v1/VISUAL_REVIEW.md` records the views
actually inspected and their limitations.

The new replay metadata lists all joint velocity units (`rad/s` or `m/s`) in DOF
order. All 28 movable simulation DOFs are recorded at the dataset's 30 Hz rate.
These are simulated joint velocities, not hardware servo/stepper feedback.
`plot_joint_speeds.py MEASUREMENTS --boundary FRAME --output FIGURE` shows every
joint with its units. Geometry and joint velocities are checked against the
prior camera-free replays to detect rendering-induced changes.

`evaluate_arrival_experiment.py` compares frozen criteria on the original six
pilot episodes and four separate episodes. It supports `--pilot`, `--review`,
`--recipe`, `--annotations`, and `--output` directory/file arguments. The baseline
is unchanged; experimental variants require 31 samples (one second at 30 Hz),
optionally with exploratory 1 cm / 1 degree geometry margins. All outputs are
arrival candidates, not atomic success labels. Actuator and action signals are
still diagnostic-only. The monitor resets at the annotation's actual entry;
for held-out episode 220 this is frame 24, not zero. The evaluator rejects other
sampling frequencies rather than silently changing the stability duration.

## Motion plots with policy-side navigation state

`plot_navigation_state.py` runs the actual `StageTracker` implementation on saved
measurements and adds a fifth state panel to the motion/command plots. It does not
launch the simulator or call a model. From the openpi directory:

```bash
PYTHONPATH=src python -m openpi.skill_data.plot_navigation_state \
  --root skill_exports/radio-calibration-v2 \
  --annotations .output/inputs/radio-calibration-inputs-v1 \
  --output radio-policy-state-new
```

Use an existing environment with numpy/matplotlib. `--config config.json` accepts
`NavigationSuccessConfig` overrides; defaults match the policy monitor (distance
1.1 m, speed 0.03 m/s, yaw rate 0.05 rad/s, strictly more than one second, no heading gate).
`--seconds-before 5` sets the preferred zoom. Earlier success markers automatically
expand it so premature detections are not hidden. Outputs include PNG/PDF figures,
per-frame policy-state CSVs, configuration, summaries and source SHA256 hashes.
Existing output directories are rejected. Original calibration plots are retained.

The stage and target come from the navigation annotation at its entry frame;
only completion is monitored. The annotation end is a comparison marker, not an
input to the success rule. The trace continues through the available post-boundary
frames and keeps terminal success latched, just like the policy. It does not infer
the next skill. The fifth panel separates running/outside-limits (Navigating),
running/confirming-stability (Confirming), and terminal Succeeded. Unknown/Failed
are displayed when present. The gray yaw threshold is diagnostic when disabled;
yellow distance/speed/yaw thresholds belong to the active rule.

## Synchronized rollout review videos and grasp alignment

`replay_video.py` is a read-only recorded-state renderer for slurm02's existing
`behavior_challenge` environment. It restores every source state, evaluates the
policy monitor every source frame, and renders synchronized head/left-wrist/
right-wrist RGB views. Default `--stride 2` produces a real-time 15 fps video from
30 Hz states, with frame/time, annotation, policy status and motion overlays.
It renders the full main rollout by default; rollback branches are not played.
No simulator library or original dataset is modified.

Example from the openpi directory, inside a suitable slurm02 GPU allocation:

```bash
OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=src \
python -m openpi.skill_data.replay_video \
  --episode /data/behavior_1k/2026-challenge-rawdata/task-0000/episode_00000830.hdf5 \
  --annotation .output/inputs/radio-grasp-video-inputs-v1/episode_00000830.json \
  --output radio-video-0830-new
```

Use the clean Isaac runtime environment described above. Output includes
`rollout.mp4`, encoder log and every-frame base, target and gripper poses.
`--end-frame` limits a review; `--side` controls camera size. Existing output
directories are refused. Annotation labels display [start,end) solely for review;
that convention does not independently validate the source semantic endpoints.

`analyze_grasp_alignment.py MEASUREMENTS --output REPORT_JSON` compares base
travel/yaw and gripper motion relative to the base between first policy success
and the supplied navigation boundary. It identifies object-height changes as
review landmarks, not as automatic grasp labels. The checked legacy episodes
0630/0830 lack the current AG serialization sentinel: replay `is_grasping` flags
cannot establish their original grasp status. Gripper proximity also does not
prove a grasp or a unique target grasp pose.

## Pilot experiments with video enabled

The pilot runner now generates three-camera videos as part of every replay,
logs all joint positions/velocities and source commands, records the monitor
configuration, and generates a policy-state plot after all six replays succeed.
Run inside the existing slurm02 GPU environment, from openpi:

    OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=src python -m openpi.skill_data.calibrate_radio radio-yaw-video-experiment-new .output/inputs/radio-calibration-inputs-v1

Each episode includes rollout.mp4 and measurements.json; inventory.json records
video paths and subprocess outcomes. policy-state/ contains the matching plot,
CSV traces and provenance. Pilot windows end 90 frames after the annotation
boundary; use replay_video directly without --end-frame for a full episode.
Video rendering samples every second state, while monitoring evaluates every
state at the original recording frequency. These are recorded-state replays,
not new policy-generated trajectories. Historical video folders retain their
original monitor overlays and are not retroactively relabeled.

## Output location and smoke rollout

All experiment CLI output names resolve under openpi/.output, independent of the
working directory. Absolute output paths must also be inside that directory.
The directory is Git-ignored. Old skill_exports artifacts are historical inputs;
new results are not written there. Staged annotation inputs were copied into
.output/inputs so old result folders can be removed independently.

Use scripts/submit_navigation_experiment.sh EPISODE ANNOTATION RUN_NAME to submit
a recorded-state navigation rollout on slurm02. The wrapper stores Slurm output
in .output/slurm-logs. The experiment runner stores replay.log, plot.log, run.json,
inventory.json, copied annotations, MP4, encoder.log, measurements.json,
and policy-state PNG/PDF/CSV/summary under .output/RUN_NAME. Existing runs are never
overwritten. By default it includes the annotation boundary plus 90 frames.
This smoke test restores recorded states; it does not run checkpoint inference.

The underlying runner is openpi.skill_data.run_navigation_experiment; it accepts
--episode, --annotation, --output RUN_NAME, and optional --end-frame. The standalone
replay and analysis commands use the same output resolver. summarize_calibration.py
now accepts --output (default calibration-summary) instead of writing beside inputs.

Kit logs and runtime cache/data use the supported OMNIGIBSON_APPDATA_PATH setting
under .output/runtime. Runtime data is shared between runs to avoid cold caches.
The per-run replay.log records the exact Kit log path. No simulator source edits
or monkey patches are needed.

## Whole-task navigation completion statistics

`navigation_statistics.py` audits **all navigation annotations** in each selected
episode. It uses the policy's actual StageTracker with the frozen monitor config.
The default rule is distance <=1.1 m, speed <=0.03 m/s, absolute yaw rate <=0.05
rad/s continuously for more than one second. Heading is not gated.

The inspected raw radio episode stores action, packed state/state_size, reward,
terminated/truncated, and rollback branches. Named per-frame target distance and
base motion fields are not provided. Scene metadata supplies initialization, not
a ready-made per-frame telemetry table. The state contains the information used
by our existing replay monitor. This script restores it with OmniGibson's supported
loader and queries geometry/velocity; it never advances physics or runs a policy.
A direct packed-array decoder would require separate source-version validation.
GPU/Isaac is required for extraction; aggregation and preparation are CPU-only.
Video rendering is optional: add --video during preparation or to the submission
wrapper to save synchronized navigation-window clips alongside the CSVs.

Run the following yourself from a host with the annotation directory mounted:

```bash
cd /shared/projects/RoboResearch/openpi
bash scripts/submit_navigation_statistics.sh \
  /data/behavior_1k/2026-challenge-rawdata/task-0000 \
  /data/behavior_1k/2026-challenge-rawdata/annotations/task-0000 \
  radio-navigation-statistics-v1 200
```

The wrapper **submits work** when invoked. It first copies the 200 annotations and
freezes settings under `.output/radio-navigation-statistics-v1`, then submits to
slurm02. Raw HDF5 files must exist at the supplied path on slurm02. It reads the
main `demo_0` trajectory; rollback attempts are excluded and listed per episode.
Change both task directories and the expected episode count for another task.
It uses the recorded action frequency, each segment's target name and start frame,
and resets the monitor for each command. Mixed navigation/manipulation annotations,
ambiguous multi-object targets, multiple robots and dynamic object transitions are
explicitly rejected for adapter work, not silently assigned a guessed target.

To resume after interruption or a time limit, run the same command with the same
run name. It uses the already frozen settings and skips episodes with results;
failed episodes are retried. Use a new run name for changed inputs/configuration.
Default Slurm limit is 24 hours; override with `WALL_TIME=...` as permitted by the
cluster. Each episode uses an isolated simulator process. No batch was launched
as part of implementing this tool.

For custom settings, first prepare on the annotation host using the existing CPU
environment, then use the wrapper with the same run name to submit/resume:

```bash
PYTHONPATH=src /home/hamidreza/miniconda3/envs/behavior_copy_01/bin/python \
  -m openpi.skill_data.navigation_statistics \
  --raw-dir /data/behavior_1k/2026-challenge-rawdata/task-0000 \
  --annotations /data/behavior_1k/2026-challenge-rawdata/annotations/task-0000 \
  --expected-episodes 200 --output radio-navigation-statistics-custom \
  --grace-seconds 3 --tolerance-seconds 1 --prepare-only
```

`--config` accepts NavigationSuccessConfig JSON overrides during preparation.
Resume uses frozen settings and rejects new configuration flags. Annotation hashes
are verified; input annotations and organizer success criteria remain unchanged.

Outputs inside the run directory:

- `settings.json` and `annotations/`: frozen settings and annotation hashes/copies.
- Per-episode `worker.log`, `process.json`, `result.json`, and per-segment telemetry
  CSVs with frame/time, distance, heading, speed, yaw rate, status, reason and dwell.
- `segments.csv`, `summary.json`, `statistics.png`: aggregate timing distributions,
  detected/early/within-tolerance/late/non-detected counts and processing failures.
- Slurm logs use `.output/slurm-logs`; internal Kit logs use `.output/runtime`.

The default observation window ends three seconds after the annotation boundary,
capped by valid recorded data and the next navigation command. A non-detection
means no completion in that window, not a failed benchmark task. First-success
offset is monitor time minus annotation boundary time: negative means early.
Within-tolerance means +/-1 second by default; this reporting tolerance does not
change monitor thresholds. Offset statistics condition on detections. Failed
episodes are listed and excluded from segment denominators, never counted as
successes. All segment rates are segment-weighted, not episode-weighted.

These are **navigation-completion agreement statistics**, not precision/recall of
semantic stage recognition: the annotations supply the stage, target and entry.
The tool does not independently infer the active stage or prove manipulation
readiness. Geometry uses target-center XY distance, as in the existing monitor.

### Optional videos alongside statistics

Append `--video` to the whole-task submission command:

```bash
bash scripts/submit_navigation_statistics.sh \
  /data/behavior_1k/2026-challenge-rawdata/task-0000 \
  /data/behavior_1k/2026-challenge-rawdata/annotations/task-0000 \
  radio-navigation-statistics-video-v1 200 --video
```

For direct CLI preparation, pass `--video` to navigation_statistics as well.
It is frozen in settings.json and reused automatically on resume. An existing run
prepared without videos cannot be upgraded with this flag: choose a new run name.
Without the flag, new runs retain the faster measurement-only behavior.

Each episode saves `segment-NNN.mp4` and `segment-NNN.encoder.log` beside the
matching `segment-NNN.csv`. Each clip spans that navigation segment's measurement
window (entry through the boundary plus capped grace), not the full task episode.
The video uses the existing head/left-wrist/right-wrist overlay with source frame,
time, annotation, navigation status, distance, speed, and yaw rate. Cameras must
match the supported robot sensor names; missing cameras fail explicitly.

Measurements are captured at every recorded frame before rendering. Videos sample
every second frame starting at segment entry (15 fps for a 30 Hz recording), with
no physics stepping. `result.json` records each video's path, frame count, frame
rate, stride and source interval. Encoder failure marks the episode unsuccessful
for processing and prevents it from being silently skipped on resume. Rendering
increases batch runtime and storage. CSV-based statistics recalculation remains
deferred. Validation used synthetic video encoding; no dataset replay was launched.
