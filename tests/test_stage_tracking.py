import math

import numpy as np
import pytest

from openpi.policies.stage_tracking import NavigationSuccessConfig, StageAwarePolicy, StageTracker
from openpi.policies.stage_tracking import navigation_observation_from_state


def started(**kwargs):
    tracker = StageTracker(kwargs.pop('config', None))
    tracker.start_stage('navigate_to', 'radio', command_id='nav-1', started_at_s=0, **kwargs)
    return tracker


def sample(t, **kwargs):
    return dict(command_id='nav-1', target='radio', time_s=t, distance_m=1., speed_m_s=.01, yaw_rate_rad_s=.001, **kwargs)


def test_strict_duration_and_latched_result():
    tracker = started()
    for t in np.arange(0, 1.01, .05):
        result = tracker.observe_stage(sample(float(t)))
        assert result['success'] is None
    result = tracker.observe_stage(sample(1.05))
    assert result['success'] is True
    assert tracker.observe_stage(dict(sample(2), distance_m=5)) == result
    assert len(tracker.history()) == 1
    result['target'] = 'changed'
    assert tracker.query_stage()['target'] == 'radio'


def test_gaps_missing_motion_and_nonfinite_break_stability():
    tracker = started()
    for t in np.arange(0, .81, .05):
        tracker.observe_stage(sample(float(t)))
    tracker.observe_stage(sample(1.0))  # gap, cannot assume continued stability
    assert tracker.query_stage()['stable_seconds'] == 0
    assert tracker.observe_stage(dict(sample(1.05), speed_m_s=math.nan))['status'] == 'unknown'
    tracker.observe_stage(sample(1.1))
    assert tracker.query_stage()['stable_seconds'] == 0
    assert tracker.observe_stage(dict(sample(1.15), speed_m_s=.1))['status'] == 'running'
    missing = sample(1.2)
    del missing['distance_m']
    assert tracker.observe_stage(missing)['status'] == 'unknown'


def test_target_command_isolation_and_repeated_timestamps():
    tracker = started()
    tracker.observe_stage(sample(0))
    for _ in range(40):
        tracker.observe_stage(sample(0))
    assert tracker.query_stage()['stable_seconds'] == 0
    with pytest.raises(ValueError):
        tracker.observe_stage(dict(sample(.05), target='table'))
    with pytest.raises(ValueError):
        tracker.observe_stage(dict(sample(.05), command_id='old'))
    with pytest.raises(RuntimeError):
        tracker.start_stage('navigate_to', 'table', command_id='nav-2', started_at_s=.1)


def test_timeout_unknown_stage_explicit_result_and_episode_reset():
    tracker = started(timeout_s=.5)
    assert tracker.observe_stage(sample(.5))['reason'] == 'timeout'
    assert tracker.query_stage()['success'] is False
    tracker.start_stage('pick_up', 'radio', command_id='pick-1', started_at_s=1)
    assert tracker.observe_stage(dict(sample(1), command_id='pick-1'))['status'] == 'unknown'
    tracker.finish_stage(command_id='pick-1', success=True, reason='grasp_verified', time_s=2)
    with pytest.raises(ValueError):
        tracker.start_stage('navigate_to', 'radio', command_id='nav-1', started_at_s=3)
    tracker.reset()
    assert tracker.query_stage()['status'] == 'idle'
    assert tracker.history() == []


def test_optional_rotation_constraint_and_state_conversion():
    observation = navigation_observation_from_state(command_id='nav-1', target='radio', time_s=0,
        base_position=[0,0,0], target_position=[.3,.4,3], base_linear_velocity=[.003,.004,2], yaw_rate_rad_s=-.1)
    assert observation['distance_m'] == pytest.approx(.5)
    assert observation['speed_m_s'] == pytest.approx(.005)
    tracker = started(config=NavigationSuccessConfig(max_yaw_rate_rad_s=.05))
    assert tracker.observe_stage(observation)['reason'] == 'outside_navigation_limits'
    del observation['yaw_rate_rad_s']
    observation['time_s'] = .05
    assert tracker.observe_stage(observation)['status'] == 'unknown'


class DummyPolicy:
    metadata = {'test': True}
    def __init__(self):
        self.seen = []
        self.result = {'actions': np.zeros((2,23))}
    def infer(self, observation, **kwargs):
        self.seen.append((observation,kwargs))
        return self.result


def test_inference_wrapper_preserves_actions_and_routes_prompt():
    inner = DummyPolicy()
    policy = StageAwarePolicy(inner)
    assert policy.infer({'prompt':'original'}, noise=3) is inner.result
    policy.start_stage('navigate_to', 'radio', command_id='nav-1', started_at_s=0, prompt='Go to the radio')
    assert policy.infer({'prompt':'original','stage_observation':sample(0)}) is inner.result
    assert inner.seen[-1][0] == {'prompt':'Go to the radio'}
    policy.infer({'prompt':'original'})
    assert policy.query_stage()['status'] == 'unknown'
    policy.reset()
    policy.infer({'prompt':'original'})
    assert inner.seen[-1][0]['prompt'] == 'original'


def test_b1k_wrapper_tracks_every_cached_action_and_clears_on_stage_change():
    from openpi.shared.eval_b1k_wrapper import B1KPolicyWrapper
    wrapper = B1KPolicyWrapper(DummyPolicy(), control_mode='receeding_horizon', action_horizon=2)
    wrapper.process_obs = lambda obs: {'observation':np.zeros((1,3,2,2,3)), 'proprio':np.zeros((1,23))}
    wrapper.start_stage('navigate_to','radio',command_id='nav-1',started_at_s=0)
    assert tuple(wrapper.act({'stage_observation': sample(0)}).shape) == (1,23)
    assert len(wrapper.action_queue) == 1
    wrapper.act({'stage_observation':sample(.05)})
    assert wrapper.query_stage()['stable_seconds'] == pytest.approx(.05)
    wrapper.finish_stage(command_id='nav-1',success=False,reason='cancelled',time_s=.1)
    wrapper.action_queue.append(np.ones(23))
    wrapper.start_stage('pick_up','radio',command_id='pick-1',started_at_s=.1)
    assert not wrapper.action_queue
    assert np.count_nonzero(wrapper.last_action['actions']) == 0
    wrapper.reset()
    assert wrapper.query_stage()['status'] == 'idle'
    assert wrapper.text_prompt == wrapper._task_prompt


def test_manual_observation_mode_with_less_frequent_inference():
    policy = StageAwarePolicy(DummyPolicy(), automatic_stage_observation=False)
    policy.start_stage('navigate_to','radio',command_id='nav-1',started_at_s=0)
    for i in range(22):
        policy.observe_stage(sample(i*.05))
        if i % 5 == 0:
            policy.infer({'prompt':'original'})
    assert policy.query_stage()['success'] is True


def test_default_yaw_gate_rejects_turning_and_requires_fresh_hold():
    tracker = started()
    for t in np.arange(0, 1.51, .05):
        result = tracker.observe_stage(dict(sample(float(t)), yaw_rate_rad_s=.2))
        assert result['success'] is None
        assert result['stable_seconds'] == 0
    for t in np.arange(1.55, 2.56, .05):
        assert tracker.observe_stage(sample(float(t)))['success'] is None
    assert tracker.observe_stage(sample(2.60))['success'] is True

    tracker = started()
    missing = sample(0)
    del missing['yaw_rate_rad_s']
    assert tracker.observe_stage(missing)['status'] == 'unknown'
