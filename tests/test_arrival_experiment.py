"""An intermediate pause must not become a persistent arrival candidate."""
import importlib.util
import math
from pathlib import Path
import sys

import pytest

SOURCE = Path(__file__).parents[1] / 'src/openpi/skill_data'
for name in ('navigation', 'analyze_navigation', 'evaluate_arrival_experiment'):
    spec = importlib.util.spec_from_file_location(name, SOURCE/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def test_short_pause_is_rejected_without_relabeling_boundary():
    rows = [dict(frame=frame, distance_m=.8, heading_error_rad=.1,
                 speed_m_s=.2 if frame == 28 else .001, yaw_rate_rad_s=.001) for frame in range(60)]
    base = dict(max_distance_m=1.1, max_heading_error_rad=math.radians(15),
                max_speed_m_s=.03, max_yaw_rate_rad_s=.05, hold_frames=15)
    recipe = dict(fps_required=30, variants={'baseline': base, 'stable': dict(base, hold_frames=31)})
    reports, traces = sys.modules['evaluate_arrival_experiment'].evaluate_episode(
        dict(fps=30, rows=rows), boundary=45, recipe=recipe)
    assert reports['baseline']['first_candidate_frame'] == 14
    assert reports['stable']['first_candidate_frame'] == 59
    assert not reports['stable']['candidate_at_annotation_boundary']
    assert reports['baseline']['candidate_reversions'] == [28]


def test_frozen_sample_window_rejects_different_frequency():
    with pytest.raises(ValueError, match='30 Hz'):
        sys.modules['evaluate_arrival_experiment'].evaluate_episode(
            dict(fps=60, rows=[]), 0, dict(fps_required=30))


def test_monitor_resets_at_annotation_entry_not_episode_start():
    rows = [dict(frame=frame, distance_m=.8, heading_error_rad=.1,
                 speed_m_s=.001, yaw_rate_rad_s=.001) for frame in range(60)]
    config = dict(max_distance_m=1.1, max_heading_error_rad=.3,
                  max_speed_m_s=.03, max_yaw_rate_rad_s=.05, hold_frames=15)
    reports, _ = sys.modules['evaluate_arrival_experiment'].evaluate_episode(
        dict(fps=30, rows=rows), boundary=50,
        recipe=dict(fps_required=30, variants={'baseline': config}), start_frame=24)
    assert reports['baseline']['first_candidate_frame'] == 38
