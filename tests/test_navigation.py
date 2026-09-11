import importlib.util
import math
from pathlib import Path
import sys

import pytest

spec = importlib.util.spec_from_file_location('navigation', Path(__file__).parents[1] / 'src/openpi/skill_data/navigation.py')
navigation = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = navigation
spec.loader.exec_module(navigation)


def test_heading_wrap_and_distance():
    result = navigation.geometry([0, 0, 0], [0, 0, 1, 0], [-1, 0, 0])
    assert result['distance_m'] == 1
    assert result['heading_error_rad'] == pytest.approx(0)


def test_monitor_requires_consecutive_valid_frames():
    monitor = navigation.NavigationMonitor(navigation.NavigationCriteria(1, 0.5, 0.1, 0.1, 2))
    sample = dict(distance_m=0.7, heading_error_rad=0.2, speed_m_s=0.01, yaw_rate_rad_s=0.01)
    assert monitor.update(dict(sample, frame=0))['status'] == 'running'
    assert monitor.update(dict(sample, frame=2))['status'] == 'running'
    assert monitor.update(dict(sample, frame=3))['status'] == 'success'
    assert monitor.update(dict(sample, frame=4, speed_m_s=math.nan))['status'] == 'unknown'
    assert monitor.update(dict(sample, frame=5))['status'] == 'running'
    monitor.reset()
    assert monitor.update(dict(sample, frame=6))['status'] == 'running'


def test_motion_or_distance_prevents_completion():
    monitor = navigation.NavigationMonitor(navigation.NavigationCriteria(1, 0.5, 0.1, 0.1, 1))
    sample = dict(frame=0, distance_m=0.7, heading_error_rad=0.2, speed_m_s=0.01, yaw_rate_rad_s=0.01)
    for key, value in [('distance_m', 2), ('heading_error_rad', 1), ('speed_m_s', 1), ('yaw_rate_rad_s', 1)]:
        monitor.reset()
        assert monitor.update(dict(sample, **{key: value}))['status'] == 'running'


def test_invalid_criteria():
    with pytest.raises(ValueError):
        navigation.NavigationCriteria(1, math.nan, 1, 1, 1)
