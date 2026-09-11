"""Planner stage tracking and observation-driven success; no simulator dependencies."""
from collections import deque
from dataclasses import asdict, dataclass
import math
from numbers import Real


def _finite(value, *, nonnegative=False):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) and (
        not nonnegative or value >= 0
    )


@dataclass(frozen=True)
class NavigationSuccessConfig:
    max_distance_m: float = 1.1
    max_speed_m_s: float = 0.03
    hold_seconds: float = 1.0
    max_observation_gap_s: float = 0.1
    max_yaw_rate_rad_s: float | None = 0.05
    max_heading_error_rad: float | None = None

    def __post_init__(self):
        for name, value in asdict(self).items():
            if value is None and name in ('max_yaw_rate_rad_s', 'max_heading_error_rad'):
                continue
            if not _finite(value, nonnegative=True):
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.max_observation_gap_s == 0:
            raise ValueError('max_observation_gap_s must be positive')


class StageTracker:
    """Track a planner-selected stage, never infer the stage from actions.

    Timestamps use one caller-supplied monotonic episode clock in seconds.
    A navigation observation has command_id, target, time_s, distance_m,
    speed_m_s and (by default) yaw_rate_rad_s. An enabled heading constraint
    additionally requires heading_error_rad. Values describe the current executed state, not predicted
    actions. Terminal results latch until the next explicit start/reset.
    """

    def __init__(self, navigation_config=None):
        self.navigation_config = navigation_config or NavigationSuccessConfig()
        self._history = deque(maxlen=1000)
        self.reset()

    def reset(self):
        self._active = None
        self._stable_since = None
        self._last_time = None
        self._history.clear()
        self._command_ids = set()

    def start_stage(self, stage, target, *, command_id, started_at_s, timeout_s=None):
        if not all(isinstance(value, str) and value.strip() for value in (stage, target, command_id)):
            raise ValueError('stage, target and command_id must be nonempty strings')
        if not _finite(started_at_s, nonnegative=True):
            raise ValueError('started_at_s must be finite and nonnegative')
        if timeout_s is not None and (not _finite(timeout_s) or timeout_s <= 0):
            raise ValueError('timeout_s must be positive or None')
        if self._active and self._active['status'] not in ('succeeded', 'failed'):
            raise RuntimeError('Finish or cancel the active stage before starting another')
        if command_id in self._command_ids:
            raise ValueError('Use a new command_id for each stage execution')
        self._command_ids.add(command_id)
        self._active = dict(stage=stage, target=target, command_id=command_id,
                            status='unknown', success=None, reason='awaiting_observation',
                            started_at_s=float(started_at_s), observed_at_s=None, completed_at_s=None,
                            timeout_s=timeout_s, stable_seconds=0.0)
        self._stable_since = None
        self._last_time = None
        return self.query_stage()

    def query_stage(self):
        return dict(self._active) if self._active else dict(stage=None, target=None, command_id=None,
                                                          status='idle', success=None, reason='no_active_stage')

    def history(self):
        return [dict(item) for item in self._history]

    def finish_stage(self, *, command_id, success, reason, time_s):
        self._require_command(command_id)
        if not isinstance(success, bool) or not isinstance(reason, str) or not reason.strip():
            raise ValueError('An explicit boolean success and nonempty reason are required')
        if not _finite(time_s) or time_s < max(self._active['started_at_s'], self._last_time or 0):
            raise ValueError('Completion time must not precede the stage or its observations')
        if self._active['status'] in ('succeeded', 'failed'):
            return self.query_stage()
        timeout = self._active['timeout_s']
        if timeout is not None and time_s-self._active['started_at_s'] >= timeout:
            success, reason = False, 'timeout'
        self._active.update(status='succeeded' if success else 'failed', success=success,
                            reason=reason, completed_at_s=float(time_s))
        self._history.append(dict(self._active))
        return self.query_stage()

    def _require_command(self, command_id, target=None):
        if self._active is None:
            raise RuntimeError('Start a stage before supplying observations/results')
        if command_id != self._active['command_id'] or (target is not None and target != self._active['target']):
            raise ValueError('Observation/result does not match the active command and target')

    def _pending(self, status, reason):
        self._stable_since = None
        self._active.update(status=status, success=None, reason=reason, stable_seconds=0.0)
        return self.query_stage()

    def observe_stage(self, observation):
        self._require_command(observation.get('command_id'), observation.get('target'))
        if observation.get('target') != self._active['target']:
            raise ValueError('Observation must identify the active target')
        if self._active['status'] in ('succeeded', 'failed'):
            return self.query_stage()
        time_s = observation.get('time_s')
        if not _finite(time_s) or time_s < self._active['started_at_s']:
            return self._pending('unknown', 'invalid_observation_time')
        if self._last_time is not None and time_s <= self._last_time:
            # Duplicate or delayed messages cannot accumulate dwell time or rewind the clock.
            return self.query_stage()
        gap = self._last_time is not None and time_s-self._last_time > self.navigation_config.max_observation_gap_s+1e-9
        self._last_time = float(time_s)
        self._active['observed_at_s'] = float(time_s)
        timeout = self._active['timeout_s']
        if timeout is not None and time_s-self._active['started_at_s'] >= timeout:
            return self.finish_stage(command_id=self._active['command_id'], success=False,
                                     reason='timeout', time_s=time_s)
        if self._active['stage'] != 'navigate_to':
            return self._pending('unknown', 'no_automatic_monitor_for_stage')
        return self._observe_navigation(observation, gap)

    def _observe_navigation(self, observation, gap):
        config = self.navigation_config
        limits = {'distance_m': config.max_distance_m, 'speed_m_s': config.max_speed_m_s}
        if config.max_heading_error_rad is not None:
            limits['heading_error_rad'] = config.max_heading_error_rad
        if config.max_yaw_rate_rad_s is not None:
            limits['yaw_rate_rad_s'] = config.max_yaw_rate_rad_s
        if any(not _finite(observation.get(key), nonnegative=True) for key in limits):
            return self._pending('unknown', 'missing_or_invalid_navigation_measurements')
        if any(observation[key] > limit for key, limit in limits.items()):
            return self._pending('running', 'outside_navigation_limits')
        if gap or self._stable_since is None:
            self._stable_since = self._last_time
        stable = self._last_time-self._stable_since
        self._active.update(status='running', success=None, reason='confirming_stability', stable_seconds=stable)
        # Strictly more than the configured duration; do not count FP roundoff as extra time.
        if stable > config.hold_seconds+1e-9:
            return self.finish_stage(command_id=self._active['command_id'], success=True,
                                     reason='navigation_distance_and_motion_satisfied', time_s=self._last_time)
        return self.query_stage()


class StageTrackingMixin:
    """Small integration surface for action wrappers and inference policies."""

    def _init_stage_tracking(self, navigation_config=None, stage_observation_fn=None, automatic_stage_observation=True):
        self.stages = StageTracker(navigation_config)
        self._stage_observation_fn = stage_observation_fn
        self._automatic_stage_observation = automatic_stage_observation

    def start_stage(self, stage, target, *, command_id, started_at_s, timeout_s=None, prompt=None):
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
            raise ValueError('prompt must be nonempty text or None')
        status = self.stages.start_stage(stage, target, command_id=command_id,
                                         started_at_s=started_at_s, timeout_s=timeout_s)
        self._on_stage_started(prompt or f'{stage.replace("_", " ").capitalize()} {target}.')
        return status

    def query_stage(self):
        return self.stages.query_stage()

    def observe_stage(self, observation):
        """Call once per executed observation, including steps served from action chunks."""
        return self.stages.observe_stage(observation)

    def finish_stage(self, **result):
        return self.stages.finish_stage(**result)

    def _observe_stage_input(self, observation):
        if not self._automatic_stage_observation:
            return
        status = self.query_stage()
        if status['status'] in ('idle', 'succeeded', 'failed'):
            return
        telemetry = (self._stage_observation_fn(observation, status) if self._stage_observation_fn
                     else observation.get('stage_observation'))
        if telemetry is None:
            self.stages._pending('unknown', 'missing_navigation_telemetry')
        else:
            self.observe_stage(telemetry)


class StageAwarePolicy(StageTrackingMixin):
    """Optional composition wrapper for any policy exposing infer().

    Inference results pass through unchanged. The host must query status and
    stop/route on terminal results; zeroing a joint-position action is not a stop.
    For chunk execution, call observe_stage() at each executed observation, not
    just on model inference calls. The wrapper never claims a predicted action
    has been executed.
    """

    def __init__(self, policy, *, navigation_config=None, stage_observation_fn=None, automatic_stage_observation=True):
        self.policy = policy
        self._stage_prompt = None
        self._init_stage_tracking(navigation_config, stage_observation_fn, automatic_stage_observation)

    def _on_stage_started(self, prompt):
        self._stage_prompt = prompt
        reset = getattr(self.policy, 'reset', None)
        if reset is not None:
            reset()

    def reset(self):
        self.stages.reset()
        self._stage_prompt = None
        reset = getattr(self.policy, 'reset', None)
        if reset is not None:
            reset()

    @property
    def metadata(self):
        return self.policy.metadata

    def infer(self, observation, **kwargs):
        self._observe_stage_input(observation)
        inputs = {key: value for key, value in observation.items() if key != 'stage_observation'}
        if self._stage_prompt is not None:
            inputs['prompt'] = self._stage_prompt
        return self.policy.infer(inputs, **kwargs)


def navigation_observation_from_state(*, command_id, target, time_s, base_position,
                                      target_position, base_linear_velocity,
                                      yaw_rate_rad_s=None, heading_error_rad=None):
    """Build telemetry from supplied metric positions/velocity in a common world frame.

    No simulator access is performed. Target position may come from an available
    observation, a policy-side estimator, or other caller-owned source. This does
    not make privileged simulator state available to a challenge policy.
    """
    observation = dict(command_id=command_id, target=target, time_s=float(time_s),
                       distance_m=math.hypot(float(target_position[0])-float(base_position[0]),
                                             float(target_position[1])-float(base_position[1])),
                       speed_m_s=math.hypot(float(base_linear_velocity[0]), float(base_linear_velocity[1])))
    if yaw_rate_rad_s is not None:
        observation['yaw_rate_rad_s'] = abs(float(yaw_rate_rad_s))
    if heading_error_rad is not None:
        observation['heading_error_rad'] = abs(float(heading_error_rad))
    return observation
