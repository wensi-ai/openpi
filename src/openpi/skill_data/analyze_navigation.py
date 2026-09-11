"""Evaluate a provisional approach monitor without changing demonstration labels."""
import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path

try:
    from openpi.skill_data.output_paths import output_path
except ModuleNotFoundError:
    from output_paths import output_path

from navigation import NavigationCriteria, NavigationMonitor


def evaluate(rows, criteria):
    monitor = NavigationMonitor(criteria)
    return [dict(row, **monitor.update(row)) for row in rows]


def first_success(trace):
    return next((row['frame'] for row in trace if row['status'] == 'success'), None)


def analyze(measurements, boundary):
    rows = measurements['rows']
    criteria = NavigationCriteria(1.1, math.radians(15), 0.03, 0.05, 15)
    trace = evaluate(rows, criteria)
    boundary_row = next(row for row in trace if row['frame'] == boundary)
    success = first_success(trace)
    sensitivity = {}
    for distance in (1.0, 1.025, 1.05, 1.1):
        candidate = NavigationCriteria(**dict(asdict(criteria), max_distance_m=distance))
        sensitivity[str(distance)] = first_success(evaluate(rows, candidate))
    errors = []
    for previous, current in zip(rows, rows[1:]):
        dt = current['time_s'] - previous['time_s']
        speed = math.dist(previous['base_position'][:2], current['base_position'][:2]) / dt
        errors.append(abs(speed - current['speed_m_s']))
    report = {
        'status': 'provisional_single_episode_validation',
        'episode': measurements['episode'], 'frames': [rows[0]['frame'], rows[-1]['frame']],
        'replay_mode': measurements['mode'], 'criteria': asdict(criteria),
        'annotation_boundary_frame': boundary, 'boundary_status': boundary_row['status'],
        'boundary_consecutive_frames': boundary_row['consecutive_frames'],
        'first_success_frame': success,
        'confirmation_after_boundary_s': None if success is None else (success-boundary)/measurements['fps'],
        'start_distance_m': rows[0]['distance_m'], 'boundary_distance_m': boundary_row['distance_m'],
        'boundary_heading_error_deg': math.degrees(boundary_row['heading_error_rad']),
        'velocity_vs_pose_difference_mae_m_s': sum(errors)/len(errors),
        'distance_sensitivity_first_success': sensitivity,
        'limitations': [
            'Recorded states restored; actions were not re-simulated and no policy was executed.',
            'Object-center approach geometry assumes robot +X forward; this is not a reachability or collision test.',
            'Thresholds are exploratory and require validation across other episodes.',
            'Annotation endpoint convention is not established; report shows the supplied boundary explicitly.',
            'Confirmation uses frames beyond navigation boundary; do not mark the original segment successful.',
            '15 consecutive samples at 30 Hz span 14/30 seconds between first and last sample.',
        ],
    }
    return report, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurements', type=Path, required=True)
    parser.add_argument('--boundary', type=int, required=True)
    parser.add_argument('--output', type=output_path, required=True)
    args = parser.parse_args()
    report, trace = analyze(json.loads(args.measurements.read_text()), args.boundary)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    keys = ['frame', 'time_s', 'distance_m', 'heading_error_rad', 'speed_m_s', 'yaw_rate_rad_s',
            'within_thresholds', 'consecutive_frames', 'status']
    with (args.output/'monitor.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(trace)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
