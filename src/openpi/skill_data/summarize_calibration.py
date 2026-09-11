"""Summarize pilot telemetry without fitting or promoting success thresholds."""
import argparse
import json
import math
from pathlib import Path

try:
    from openpi.skill_data.output_paths import output_path
except ModuleNotFoundError:
    from output_paths import output_path

import numpy as np

from analyze_navigation import analyze, evaluate, first_success
from navigation import NavigationCriteria


def correlation(a, b):
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def summarize_episode(measurements, boundary):
    report, trace = analyze(measurements, boundary)
    rows = measurements['rows']
    schema = measurements['telemetry_schema']
    qvel = np.asarray([row['joint_velocities'] for row in rows])
    names = schema['joint_names']
    speed = np.asarray([row['speed_m_s'] for row in rows])
    yaw = np.asarray([row['yaw_rate_rad_s'] for row in rows])
    joints = []
    for index, name in enumerate(names):
        velocities = qvel[:, index]
        joints.append(dict(name=name, index=index,
                           is_base_control_joint=index in schema['base_joint_indices'],
                           max_abs_velocity=float(np.max(np.abs(velocities))),
                           boundary_velocity=float(velocities[boundary]),
                           correlation_abs_velocity_base_speed=correlation(np.abs(velocities), speed),
                           correlation_abs_velocity_base_yaw_rate=correlation(np.abs(velocities), yaw)))
    base_indices = schema['base_joint_indices']
    if schema['is_holonomic_base'] and len(base_indices) == 3:
        joint_speed = np.linalg.norm(qvel[:, base_indices[:2]], axis=1)
        joint_yaw = np.abs(qvel[:, base_indices[2]])
        report['base_joint_speed_vs_body_speed_correlation'] = correlation(joint_speed, speed)
        report['base_joint_speed_vs_body_speed_mae_m_s'] = float(np.mean(np.abs(joint_speed-speed)))
        report['base_joint_yaw_vs_body_yaw_correlation'] = correlation(joint_yaw, yaw)
    report['hold_sample_sensitivity'] = {}
    for hold in (1, 5, 10, 15, 30):
        candidate = NavigationCriteria(**dict(report['criteria'], hold_frames=hold))
        candidate_trace = evaluate(rows, candidate)
        report['hold_sample_sensitivity'][str(hold)] = {
            'first_success_frame': first_success(candidate_trace),
            'boundary_status': candidate_trace[boundary]['status'],
            'success_frames_before_boundary_minus_60': sum(
                row['status'] == 'success' and row['frame'] < boundary-60 for row in candidate_trace),
        }
    report['heading_degree_sensitivity'] = {}
    for angle in (5, 10, 15, 20, 30):
        candidate = NavigationCriteria(**dict(report['criteria'], max_heading_error_rad=math.radians(angle)))
        candidate_trace = evaluate(rows, candidate)
        report['heading_degree_sensitivity'][str(angle)] = {
            'first_success_frame': first_success(candidate_trace),
            'boundary_status': candidate_trace[boundary]['status'],
        }
    report['success_to_running_transitions'] = [
        current['frame'] for previous, current in zip(trace, trace[1:])
        if previous['status'] == 'success' and current['status'] != 'success'
    ]
    report['joint_diagnostics'] = joints
    report['base_joint_names'] = [names[index] for index in schema['base_joint_indices']]
    report['base_action_at_boundary'] = [rows[boundary]['source_action'][i] for i in schema['base_action_indices']]
    report['base_speed_at_boundary_m_s'] = float(speed[boundary])
    report['base_yaw_rate_at_boundary_rad_s'] = float(yaw[boundary])
    report['early_success_frames_before_boundary_minus_60'] = sum(
        row['status'] == 'success' and row['frame'] < boundary-60 for row in trace)
    report['telemetry_schema'] = schema
    return report


def plot_reports(root, inventory, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(inventory), 4, figsize=(16, 2.4*len(inventory)), squeeze=False)
    for axes_row, item in zip(axes, inventory):
        data = json.loads((root/item['episode']/'measurements.json').read_text())
        rows = data['rows']
        times = [(row['frame']-item['boundary'])/data['fps'] for row in rows]
        for ax, key, threshold, title in zip(axes_row[:3], ['distance_m','speed_m_s','yaw_rate_rad_s'],
                                           [1.1,.03,.05], ['Distance (m)','Base speed (m/s)','Yaw rate (rad/s)']):
            ax.plot(times, [row[key] for row in rows], linewidth=1)
            ax.axhline(threshold, color='orange', linestyle='--')
            ax.axvline(0, color='black', linestyle=':')
            ax.set_xlim(max(min(times), -5), 3)
            ax.set_title(item['episode']+' — '+title, fontsize=9)
            ax.set_xlabel('Seconds relative to supplied annotation boundary')
        command_indices = data['telemetry_schema']['base_action_indices']
        commands = [np.linalg.norm([row['source_action'][i] for i in command_indices]) for row in rows]
        axes_row[3].plot(times, commands, linewidth=1)
        axes_row[3].axvline(0, color='black', linestyle=':')
        axes_row[3].set_xlim(max(min(times), -5), 3)
        axes_row[3].set_title(item['episode']+' — Base command (raw norm)', fontsize=9)
        axes_row[3].set_xlabel('Seconds relative to supplied annotation boundary')
    fig.tight_layout()
    fig.savefig(destination, dpi=140)
    plt.close(fig)


def write_review(root, reports):
    lines = [
        '# Radio navigation calibration pilot', '',
        'Six deterministic sample episodes replayed on slurm02 (job 2021), from frame zero through the supplied navigation boundary plus 90 frames. This is recorded-state playback, not policy evaluation.', '',
        'Fixed provisional criteria: distance <=1.1 m, heading <=15 degrees, base speed <=0.03 m/s, yaw rate <=0.05 rad/s, 15 consecutive samples. No thresholds or training labels were changed.', '',
        '| Episode | Boundary | First success | Status at boundary | Distance (m) | Heading (deg) |',
        '|---|---:|---:|---|---:|---:|',
    ]
    for report in reports:
        lines.append(f"| {Path(report['episode']).stem} | {report['annotation_boundary_frame']} | "
                     f"{report['first_success_frame']} | {report['boundary_status']} | "
                     f"{report['boundary_distance_m']:.6f} | {report['boundary_heading_error_deg']:.2f} |")
    lines += ['',
        '## Telemetry findings', '',
        'All joint positions and velocities, source actions, and base linear/angular velocities are saved per frame. The robot uses virtual holonomic X/Y/yaw joints; the recorded joint inventory has no individual wheel joints. No recorded IMU, current, torque, or stepper signals were found. Effort and motor targets are not reconstructed as telemetry.', '',
        'Base-joint motion largely duplicates body motion in this pilot. Keep these signals diagnostic-only; source actions can help distinguish commanded motion from residual settling, but are not themselves evidence of successful arrival.', '',
        '## Interpretation', '',
        'First success and status at the supplied boundary are different measurements: the monitor is not latched. Post-boundary confirmation must not label the earlier segment successful. A boundary status of running is not a demonstrated task failure.', '',
        'Review the per-episode hold-window and heading sensitivity before deciding whether to add hysteresis or latch terminal success at the command executor. Do not weaken thresholds solely to fit annotation boundaries.', '',
        'The timeline audit covers all 200 episodes. Shorter annotation duration does not imply a rescaling or offset. Episode 10 processed actions match raw actions exactly; precise semantic endpoint convention remains unverified. Pilot arrays and scene fingerprints match across the two nodes.', '',
        'Next validation should inspect candidate stop events visually and test on additional held-out episodes before generating atomic BDDL success labels. Original parent BDDL and terminal goal remain unchanged.', '',
        'See [motion plots](boundary-motion.png), [full diagnostics](calibration-report.json), [source comparison](source-comparison.json), and [timeline audit](timeline-audit.json).',
    ]
    (root/'REVIEW.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=output_path, default='calibration-summary')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    inventory = json.loads((args.root/'inventory.json').read_text())
    if len(inventory) != 6 or any(item['returncode'] for item in inventory):
        raise ValueError('Expected six successful pilot replays')
    reports = []
    for item in inventory:
        data = json.loads((args.root/item['episode']/'measurements.json').read_text())
        report = summarize_episode(data, item['boundary'])
        reports.append(report)
    result = {'status': 'exploratory_not_label_validated', 'episodes': reports,
              'policy_changed': False, 'monitor_thresholds_changed': False,
              'selection': 'Sorted annotation inventory positions 0,39,79,119,159,199; not a random or held-out validation set',
              'sensor_caveat': 'Joint kinematics and base motion are restored simulator state. No recorded IMU, motor current, torque, or stepper telemetry was found in the raw demo datasets.'}
    (args.output/'calibration-report.json').write_text(json.dumps(result, indent=2)+'\n')
    plot_reports(args.root, inventory, args.output/'boundary-motion.png')
    write_review(args.output, reports)
    for report in reports:
        print(Path(report['episode']).stem, report['boundary_status'],
              report['first_success_frame'], round(report['boundary_distance_m'],3),
              round(report['boundary_heading_error_deg'],2), report['base_joint_names'])


if __name__ == '__main__':
    main()
