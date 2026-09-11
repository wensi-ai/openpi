"""Regression: post-boundary confirmation must not label an earlier segment successful."""
import importlib.util
from pathlib import Path
import sys

SOURCE = Path(__file__).parents[1] / 'src/openpi/skill_data'
for name in ('navigation', 'analyze_navigation'):
    spec = importlib.util.spec_from_file_location(name, SOURCE / (name+'.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def test_confirmation_beyond_boundary_remains_running_at_boundary():
    data = {'episode': 'synthetic', 'fps': 30, 'mode': 'test', 'rows': [
        {'frame': frame, 'time_s': frame/30, 'base_position': [0,0,0],
         'distance_m': 1.05, 'heading_error_rad': 0.1, 'speed_m_s': 0.01, 'yaw_rate_rad_s': 0.01}
        for frame in range(21)
    ]}
    report, trace = sys.modules['analyze_navigation'].analyze(data, boundary=10)
    assert report['boundary_status'] == 'running'
    assert report['first_success_frame'] == 14
    assert trace[10]['consecutive_frames'] == 11
    assert report['distance_sensitivity_first_success']['1.0'] is None
