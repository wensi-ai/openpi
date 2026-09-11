# Policy-side stage tracking

This module tracks the stage selected by the high-level planner. It does not infer
semantic stages from action chunks. It imports no simulator or BDDL code and
changes no organizer task, observation schema, or simulator package.

`B1KPolicyWrapper` exposes `start_stage`, `query_stage`, `observe_stage`, and
`finish_stage`. Starting a stage clears its cached action chunks and temporal
ensemble, and sets the model prompt to the supplied instruction (or a simple
stage/target instruction). Reset restores the original task prompt and clears
stage state/history. Without a started stage, the action path is unchanged.

For other inference callers, `StageAwarePolicy(policy)` offers the same API around
an object implementing `infer`. It preserves the inference result and forwards
inference keyword arguments. It is an inference-interface wrapper, not a proxy
for private model attributes such as `_rng` or `_sample_kwargs`.

## Navigation rule

Defaults: XY distance to the target center <=1.1 m and planar base speed <=0.03 m/s,
with absolute base yaw rate <=0.05 rad/s (about 2.9 degrees/s),
continuously for **more than 1.0 seconds** of supplied observation time. At 30 Hz,
32 consecutive samples span 31/30 seconds; exactly 31 samples spanning one second
are not yet sufficient. This follows the requested “more than one second” rule.
There is no implicit distance tolerance. The heading constraint remains disabled by default. The yaw gate can be
explicitly disabled with max_yaw_rate_rad_s=None. Joint and actuator signals are not used.

`NavigationSuccessConfig` makes all limits configurable. A gap over 0.1 seconds
(default, configurable), a missing observation, an invalid measurement, or an
out-of-limit sample breaks the stability interval. Repeated/out-of-order timestamps
cannot accumulate dwell time. A new command resets the interval. Target and
command identity must match; IDs must be unique within an episode.

This is our navigation criterion, not benchmark success or proof of manipulation
reachability. Calibration previously found intermediate pauses and spatial
threshold limitations. No experimental margin has been silently adopted here.

## Observation contract

The policy must receive actual/estimated current distance, speed, and yaw-rate magnitude. The existing
RGB/proprioception input does not itself provide target distance. The module does
not invent missing values or access privileged simulator state. A policy-side
estimator or caller can provide the values available through its authorized
observation interface. This data source remains an integration requirement.

`stage_observation` is an optional policy input, not a new simulator observation:

```python
wrapper.start_stage(
    "navigate_to", "radio_89", command_id="nav-001", started_at_s=0.0,
    timeout_s=60.0, prompt="Navigate to the radio on the table.",
)

# For each executed environment observation, before executing the next action:
policy_input = dict(observation)
policy_input["stage_observation"] = {
    "command_id": "nav-001", "target": "radio_89", "time_s": frame / 30.0,
    "distance_m": distance_estimate, "speed_m_s": planar_speed_estimate,
    "yaw_rate_rad_s": abs(base_yaw_rate_estimate),
}
action = wrapper.act(policy_input)
status = wrapper.query_stage()
# Execute action only if the stage is still active. On succeeded/failed, the
# host ends this stage or asks the planner for the next stage instead.
```

Alternatively, supply `stage_observation_fn(observation, stage_status)` at wrapper
construction. It returns that telemetry dictionary or None if unavailable. The
helper `navigation_observation_from_state` computes planar distance/speed from
supplied metric positions and linear velocity in a common world coordinate frame;
it performs no simulator access. Optional heading/yaw observations are magnitudes.

For manual telemetry updates, construct either wrapper with
`automatic_stage_observation=False` so inference calls do not also expect a
`stage_observation` input. Call `observe_stage(telemetry)` on **every
executed observation**, not just when generating a chunk. `B1KPolicyWrapper.act`
already monitors each call, including queued actions. A host with its own external
queue must clear that queue when changing commands. The wrapper never executes
or replaces actions with an assumed safe zero vector.

## Status and lifecycle

`query_stage()` is read-only and returns a detached dictionary with active stage,
target, command ID, status/reason, and timestamps. `success` is True only when
succeeded, False only when failed, and None for running/unknown/idle. Unknown means
insufficient evidence, not failure. Other stage names are tracked, but have no
automatic success monitor yet.

Success/failure latches until the next explicit stage start or episode reset.
Current stability resets while an active stage is running; terminal execution
results are historical and do not revert when the robot starts its next task.
The planner must explicitly finish/cancel an active stage before replacing it:

```python
wrapper.finish_stage(
    command_id="nav-001", success=False, reason="planner_cancelled", time_s=now_s,
)
wrapper.start_stage("pick_up", "radio_89", command_id="pick-002", started_at_s=now_s)
# Later, a separate authorized monitor may report an observed grasp result:
wrapper.finish_stage(
    command_id="pick-002", success=True, reason="grasp_verified", time_s=later_s,
)
```

Timeouts use the supplied monotonic episode clock, not inference/wall-clock time.
They are evaluated when receiving observations or explicit completion results.
If measurements are missing but time is known, supply identity/time without
measurements to advance the timeout and report unknown. Querying status alone does
not advance time. `wrapper.stages.history()` returns up to 1000 completed records;
the host can persist these with rollout actions for later finetuning.
