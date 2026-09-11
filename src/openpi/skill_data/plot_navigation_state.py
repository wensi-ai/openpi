"""Plot recorded motion alongside the actual policy-side navigate_to monitor."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

try:
    from openpi.skill_data.output_paths import output_path
except ModuleNotFoundError:
    from output_paths import output_path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from openpi.policies.stage_tracking import NavigationSuccessConfig, StageTracker


STATE_LEVELS = {'unknown': -1, 'navigating': 0, 'confirming': 1, 'succeeded': 2, 'failed': 3}
STATE_COLORS = {'unknown': '#999999', 'navigating': '#4477aa', 'confirming': '#e6a23c',
                'succeeded': '#16866b', 'failed': '#bc4749'}


def display_state(status):
    if status['status'] == 'running':
        return 'confirming' if status['reason'] == 'confirming_stability' else 'navigating'
    return status['status']


def evaluate_rollout(data, skill, command_id, config):
    """Initialize at annotation entry, then monitor the entire available continuation.

    The annotation end is used only for comparison, never to trigger completion.
    The stage/target are supplied from the annotation; no semantic classifier or
    next-skill prediction is implied by this diagnostic plot.
    """
    if skill['skill_type'] != ['navigation']:
        raise ValueError('Expected a navigation skill annotation')
    start, boundary = skill['frame_duration']
    target = skill['object_id'][0][0]
    rows = [row for row in data['rows'] if row['frame'] >= start]
    if not rows or rows[0]['frame'] != start or not any(row['frame'] == boundary for row in rows):
        raise ValueError('Replay must contain the annotation entry and boundary')
    tracker = StageTracker(config)
    tracker.start_stage('navigate_to', target, command_id=command_id, started_at_s=rows[0]['time_s'])
    trace = []
    for row in rows:
        observation = dict(row, command_id=command_id, target=target)
        status = tracker.observe_stage(observation)
        trace.append(dict(frame=row['frame'], time_s=row['time_s'],
                          relative_time_s=row['time_s']-boundary/data['fps'],
                          display_state=display_state(status), **status))
    first = next((row for row in trace if row['success'] is True), None)
    summary = dict(episode=command_id, target=target, start_frame=start, annotation_boundary=boundary,
                   first_success_frame=None if first is None else first['frame'],
                   success_offset_s=None if first is None else first['relative_time_s'],
                   final_status=tracker.query_stage(), available_end_frame=rows[-1]['frame'])
    return summary, trace


def plot_window(trace, seconds_before=5):
    """Keep early completion visible, even when it precedes the default zoom."""
    first = next((row['relative_time_s'] for row in trace if row['success'] is True), None)
    left = min(-seconds_before, first-1 if first is not None else -seconds_before)
    return max(trace[0]['relative_time_s'], left), trace[-1]['relative_time_s']


def draw_status(ax, trace, left, right):
    times = np.asarray([row['relative_time_s'] for row in trace])
    levels = np.asarray([STATE_LEVELS[row['display_state']] for row in trace])
    ax.step(times, levels, where='post', color='#333333', linewidth=1)
    for name, level in STATE_LEVELS.items():
        selected = (levels == level) & (times >= left) & (times <= right)
        ax.scatter(times[selected], levels[selected], color=STATE_COLORS[name], s=7, zorder=3)
    present = sorted(set(levels[(times >= left) & (times <= right)]) | {0, 1, 2})
    labels = {value: key.capitalize() for key, value in STATE_LEVELS.items()}
    ax.set_yticks(present, [labels[level] for level in present], fontsize=8)
    ax.set_ylim(min(present)-.35, max(present)+.35)
    ax.set_title('Policy status (success latched)', fontsize=9)


def draw_motion(ax, times, values, title, limits, threshold=None, diagnostic=False):
    visible = (times >= limits[0]) & (times <= limits[1])
    ax.plot(times[visible], np.asarray(values)[visible], linewidth=1, color='#3288bd')
    if threshold is not None:
        ax.axhline(threshold, color='#999999' if diagnostic else '#ee9900', linestyle='--', linewidth=1)
    ax.set_title(title, fontsize=9)


def plot_episodes(episodes, config, output, seconds_before=5):
    fig, axes = plt.subplots(len(episodes), 5, figsize=(19, 2.55*len(episodes)), squeeze=False)
    for axes_row, (data, summary, trace) in zip(axes, episodes):
        rows = data['rows']
        times = np.asarray([row['time_s']-summary['annotation_boundary']/data['fps'] for row in rows])
        left, right = plot_window(trace, seconds_before)
        motion = [
            ('distance_m', 'Distance (m)', config.max_distance_m, False),
            ('speed_m_s', 'Base speed (m/s)', config.max_speed_m_s, False),
            ('yaw_rate_rad_s', 'Yaw rate (rad/s)' if config.max_yaw_rate_rad_s is not None else 'Yaw rate (diagnostic)',
             config.max_yaw_rate_rad_s if config.max_yaw_rate_rad_s is not None else .05,
             config.max_yaw_rate_rad_s is None),
        ]
        for ax, (key, title, threshold, diagnostic) in zip(axes_row[:3], motion):
            draw_motion(ax, times, [row[key] for row in rows], title, (left,right), threshold, diagnostic)
        indices = data['telemetry_schema']['base_action_indices']
        commands = [np.linalg.norm([row['source_action'][i] for i in indices])
                    if row.get('source_action') is not None else np.nan for row in rows]
        draw_motion(axes_row[3], times, commands, 'Base command (diagnostic, raw norm)', (left,right))
        draw_status(axes_row[4], trace, left, right)
        first = summary['success_offset_s']
        for ax in axes_row:
            ax.axvline(0, color='black', linestyle=':', linewidth=1.2)
            if first is not None:
                ax.axvline(first, color=STATE_COLORS['succeeded'], linestyle='--', linewidth=1.2)
            ax.set_xlim(left, right)
            ax.set_xlabel('Seconds relative to annotation boundary', fontsize=8)
            ax.tick_params(axis='both', labelsize=8)
        label = summary['episode'].replace('episode_', 'Episode ')
        when = 'no success in replay window' if first is None else f'success at {first:+.2f} s (frame {summary["first_success_frame"]})'
        axes_row[0].set_title(label+'\nDistance (m)', fontsize=9)
        axes_row[4].set_title('Policy status (latched)\n'+when, fontsize=9)
    legend = [Line2D([0],[0], color='black', linestyle=':', label='Supplied annotation boundary'),
              Line2D([0],[0], color=STATE_COLORS['succeeded'], linestyle='--', label='First policy-monitor success'),
              Line2D([0],[0], color='#ee9900', linestyle='--', label='Active distance/speed/yaw thresholds'),
              ]
    if config.max_yaw_rate_rad_s is None:
        legend.append(Line2D([0],[0], color='#999999', linestyle='--', label='Yaw reference (disabled gate)'))
    fig.suptitle('navigate_to policy monitor over recorded rollout', fontsize=15, y=.999)
    fig.text(.5,.976, 'Stage supplied at annotation entry; monitor runs through the boundary. '
             'Success is the custom criterion, not a predicted next skill or benchmark success.', ha='center', fontsize=10)
    fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.5,.968), ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(output/'boundary-motion-with-policy-state.png', dpi=150, bbox_inches='tight', pad_inches=.15)
    fig.savefig(output/'boundary-motion-with-policy-state.pdf', bbox_inches='tight', pad_inches=.15)
    plt.close(fig)


def export_trace(output, name, trace):
    with (output/(name+'-policy-state.csv')).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
        writer.writeheader()
        writer.writerows(trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Replay directory with inventory.json')
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=output_path, required=True, help='New output directory')
    parser.add_argument('--config', type=Path, help='Optional JSON NavigationSuccessConfig overrides')
    parser.add_argument('--seconds-before', type=float, default=5)
    args = parser.parse_args()
    if not np.isfinite(args.seconds_before) or args.seconds_before <= 0:
        parser.error('--seconds-before must be positive and finite')
    config = NavigationSuccessConfig(**(json.loads(args.config.read_text()) if args.config else {}))
    inventory = json.loads((args.root/'inventory.json').read_text())
    if not inventory or any(item['returncode'] for item in inventory):
        raise ValueError('Expected a nonempty successful replay inventory')
    episodes, sources = [], []
    for item in inventory:
        measurements = args.root/item['episode']/'measurements.json'
        annotation = args.annotations/(item['episode']+'.json')
        data = json.loads(measurements.read_text())
        skill = json.loads(annotation.read_text())['skill_annotation'][0]
        if skill['frame_duration'][1] != item['boundary']:
            raise ValueError('Inventory and annotation boundary disagree')
        summary, trace = evaluate_rollout(data, skill, item['episode'], config)
        episodes.append((data, summary, trace))
        sources.append({str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (measurements, annotation)})
    args.output.mkdir(parents=True, exist_ok=False)
    for _, summary, trace in episodes:
        export_trace(args.output, summary['episode'], trace)
    plot_episodes(episodes, config, args.output, args.seconds_before)
    (args.output/'summary.json').write_text(json.dumps(dict(config=asdict(config),
        semantics='planner-supplied navigate_to stage; actual StageTracker; success latched; no next-stage inference',
        sources=sources, episodes=[item[1] for item in episodes]), indent=2)+'\n')
    for _, summary, _ in episodes:
        print(summary['episode'], summary['first_success_frame'], summary['success_offset_s'])


if __name__ == '__main__':
    main()
