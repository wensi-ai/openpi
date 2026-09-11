"""Reusable navigation completion audit over annotated recorded-state episodes.

CPU preparation/aggregation; isolated GPU state restoration per episode. No physics
stepping, checkpoint inference, or modification of source annotations / BDDL.
"""
import argparse
import csv
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from openpi.policies.stage_tracking import NavigationSuccessConfig, StageTracker
from .navigation import geometry
from .output_paths import configure_runtime_logs, output_path


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def navigation_segments(annotation, fps, last_frame, grace_seconds):
    """Each annotated navigation command gets an independent monitor window."""
    valid_start, valid_end = annotation['meta_data'].get('valid_duration', [0, last_frame])
    skills = annotation['skill_annotation']
    result = []
    for index, skill in enumerate(skills):
        if 'navigation' not in skill['skill_type']:
            continue
        if skill['skill_type'] != ['navigation']:
            raise ValueError(f'Mixed skill types require an explicit adapter: segment {index}')
        start, boundary = skill['frame_duration']
        targets = skill['object_id']
        if len(targets) != 1 or len(targets[0]) != 1 or not isinstance(targets[0][0], str):
            raise ValueError(f'Ambiguous navigation target in segment {index}: {targets}')
        if not 0 <= valid_start <= start < boundary <= min(valid_end, last_frame):
            raise ValueError(f'Invalid or unavailable annotation interval: {start}, {boundary}')
        following = [s['frame_duration'][0] for s in skills[index+1:] if 'navigation' in s['skill_type']]
        end = min(last_frame, valid_end, boundary+math.ceil(grace_seconds*fps),
                  min(following)-1 if following else last_frame)
        if end < boundary:
            raise ValueError('Overlapping navigation intervals are not supported')
        result.append(dict(segment_index=index, target=targets[0][0], start_frame=start,
                           boundary_frame=boundary, end_frame=end))
    return result


def segment_result(segment, first, fps, tolerance, unknown_frames, observed_frames):
    offset = None if first is None else (first-segment['boundary_frame'])/fps
    category = ('not_detected' if offset is None else 'early' if offset < -tolerance
                else 'late' if offset > tolerance else 'within_tolerance')
    return dict(segment, first_success_frame=first, offset_s=offset, category=category,
                unknown_frames=unknown_frames, observed_frames=observed_frames)


def aggregate(records, expected, failures, tolerance):
    offsets = [x['offset_s'] for x in records if x['offset_s'] is not None]
    counts = {key: sum(x['category']==key for x in records)
              for key in ('early', 'within_tolerance', 'late', 'not_detected')}
    return dict(expected_episodes=expected, failed_episodes=len(failures), failures=failures,
        evaluated_navigation_segments=len(records), counts=counts, tolerance_s=tolerance,
        detected_fraction=None if not records else len(offsets)/len(records),
        within_tolerance_fraction=None if not records else counts['within_tolerance']/len(records),
        detected_offset_median_s=None if not offsets else float(np.median(offsets)),
        detected_absolute_offset_p90_s=None if not offsets else float(np.percentile(np.abs(offsets),90)),
        semantics='Annotation supplies stage/target/start. Completion is measured through boundary plus grace, capped by valid data and next navigation entry. Non-detection is censored, not task failure. Timing summaries condition on detections; failed episodes are excluded and listed. Not skill-classification accuracy or benchmark success.')


def restore_episode(annotation_path, raw_path, destination, settings):
    """Read packed states with the supported runtime; no render/physics step."""
    import h5py
    configure_runtime_logs()
    import omnigibson as og
    import torch
    from omnigibson.envs.data_wrapper import DataPlaybackWrapper
    from omnigibson.macros import gm

    class Playback(DataPlaybackWrapper):
        def create_dataset(self, *args, **kwargs):
            pass
        def close_dataset(self):
            pass

    annotation = json.loads(annotation_path.read_text())
    config = NavigationSuccessConfig(**settings['monitor'])
    gm.ENABLE_TRANSITION_RULES = False
    gm.RENDER_VIEWER_CAMERA = False
    try:
        with h5py.File(raw_path, 'r') as source:
            demo = source['data/demo_0']
            if json.loads(demo.attrs.get('transitions', '{}')):
                raise ValueError('Dynamic object transitions require a replay adapter; refusing unsupported states')
            fps = json.loads(source['data'].attrs['config'])['env']['action_frequency']
            segments = navigation_segments(annotation, fps, len(demo['state'])-1, settings['grace_seconds'])
            if not segments:
                result = dict(episode=raw_path.stem, segments=[], fps=fps, note='No navigation annotations')
                write_json(destination/'result.json', result)
                return result
            video_enabled = settings.get('video', False)
            camera_options = {}
            if video_enabled:
                from .replay_video import CAMERAS
                camera_options = dict(include_sensor_names=[key for key, _ in CAMERAS],
                    robot_sensor_config={'VisionSensor': {'sensor_kwargs': {'image_height':320, 'image_width':320}}})
            wrapper = Playback.create_from_hdf5(input_path=str(raw_path), output_path=str(destination/'unused.hdf5'),
                include_task=False, include_task_obs=False, include_robot_control=False,
                include_contacts=True, robot_obs_modalities=['rgb'] if video_enabled else [],
                external_sensors_config=[], **camera_options)
            if len(wrapper.env.robots) != 1:
                raise ValueError('Multi-robot recordings require an explicit robot selection adapter')
            robot = wrapper.env.robots[0]
            results, videos = [], []
            for segment in segments:
                target = wrapper.env.scene.object_registry('name', segment['target'])
                if target is None:
                    raise ValueError(f"Target absent from scene: {segment['target']}")
                tracker = StageTracker(config)
                command = f"{raw_path.stem}:{segment['segment_index']}"
                tracker.start_stage('navigate_to', segment['target'], command_id=command,
                                    started_at_s=segment['start_frame']/fps)
                first, unknown, count = None, 0, 0
                if video_enabled:
                    from .segment_video import SegmentVideo
                    video_context = SegmentVideo(destination, segment, fps)
                else:
                    video_context = nullcontext(None)
                with video_context as video, (destination/f"segment-{segment['segment_index']:03d}.csv").open('w') as stream:
                    writer = None
                    for frame in range(segment['start_frame'], segment['end_frame']+1):
                        state = torch.as_tensor(demo['state'][frame,:int(demo['state_size'][frame])], device=og.sim.device)
                        og.sim.load_state(state, serialized=True)
                        pos, quat = robot.get_position_orientation()
                        target_pos, _ = target.get_position_orientation()
                        row = dict(frame=frame, time_s=frame/fps,
                            **geometry(pos.cpu().tolist(), quat.cpu().tolist(), target_pos.cpu().tolist()),
                            speed_m_s=float(torch.linalg.vector_norm(robot.get_linear_velocity()[:2])),
                            yaw_rate_rad_s=abs(float(robot.get_angular_velocity()[2])))
                        status = tracker.observe_stage(dict(row, command_id=command, target=segment['target']))
                        unknown += status['status']=='unknown'
                        count += 1
                        if first is None and status['success'] is True:
                            first = frame
                        row.update(status=status['status'], reason=status['reason'], stable_seconds=status['stable_seconds'])
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row)); writer.writeheader()
                        writer.writerow(row)
                        if video is not None:
                            video.write(og.sim, robot, row, annotation)
                if video is not None:
                    videos.append(video.metadata())
                results.append(segment_result(segment, first, fps, settings['tolerance_seconds'], unknown, count))
            scene = json.loads(source['data'].attrs['scene_file'])
            result = dict(episode=raw_path.stem, fps=fps, segments=results,
                source_versions=scene.get('versions', {}), runtime_omnigibson=og.__version__,
                raw_path=str(raw_path), raw_size=raw_path.stat().st_size,
                rollback_branches_excluded=list(demo.get('rollbacks', {})),
                mode='recorded_state_restore_no_physics_step', videos=videos, video_enabled=video_enabled)
            write_json(destination/'result.json', result)
            return result
    finally:
        if og.app is not None:
            og.shutdown()
        else:
            og.cleanup()


def save_summary(output, settings):
    records, failures, completed = [], [], 0
    for name in settings['episodes']:
        result = output/name/'result.json'
        if not result.exists():
            failures.append(dict(episode=name, reason='Missing result; see worker.log'))
            continue
        data = json.loads(result.read_text())
        completed += 1
        records.extend(dict(episode=name, **segment) for segment in data['segments'])
    summary = aggregate(records, len(settings['episodes']), failures, settings['tolerance_seconds'])
    summary.update(completed_episodes=completed, monitor=settings['monitor'], grace_seconds=settings['grace_seconds'])
    write_json(output/'summary.json', summary)
    with (output/'segments.csv').open('w') as stream:
        if records:
            writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    if records:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1,2,figsize=(11,4))
        offsets = [x['offset_s'] for x in records if x['offset_s'] is not None]
        axes[0].hist(offsets, bins=30); axes[0].axvline(0,color='black',linestyle=':')
        axes[0].set(xlabel='First success minus annotation boundary (s)', ylabel='Detected segments')
        axes[1].bar(summary['counts'].keys(), summary['counts'].values())
        axes[1].tick_params(axis='x',labelrotation=20)
        axes[1].set_ylabel('Evaluated segments (processing failures excluded)')
        fig.tight_layout(); fig.savefig(output/'statistics.png',dpi=150); plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=output_path, required=True)
    parser.add_argument('--raw-dir', type=Path)
    parser.add_argument('--annotations', type=Path)
    parser.add_argument('--expected-episodes', type=int)
    parser.add_argument('--grace-seconds', type=float, help='Post-boundary observation window (default 3 s)')
    parser.add_argument('--tolerance-seconds', type=float, help='Timing agreement tolerance (default +/-1 s)')
    parser.add_argument('--config', type=Path, help='JSON NavigationSuccessConfig overrides')
    parser.add_argument('--video', action='store_true', help='Render synchronized head/wrist clips for navigation windows')
    parser.add_argument('--prepare-only', action='store_true', help='Copy annotations and freeze settings; no simulator')
    parser.add_argument('--resume', action='store_true', help='Use frozen settings; skip successful episodes; retry failures')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output
    if args.worker:
        settings = json.loads((output/'settings.json').read_text())
        destination = output/args.worker
        data = restore_episode(output/'annotations'/(args.worker+'.json'),
            Path(settings['raw_dir'])/(args.worker+'.hdf5'), destination, settings)
        write_json(destination/'result.json', data)
        return
    if args.resume:
        if any(x is not None for x in (args.annotations, args.raw_dir, args.config, args.expected_episodes, args.grace_seconds, args.tolerance_seconds)):
            parser.error('--resume uses settings.json; do not supply input/config overrides')
        settings = json.loads((output/'settings.json').read_text())
        if args.video and not settings.get('video', False):
            parser.error('This run was prepared without video; use a new run name with --video')
    else:
        if args.raw_dir is None or args.annotations is None:
            parser.error('New runs require --raw-dir and --annotations')
        args.grace_seconds = 3. if args.grace_seconds is None else args.grace_seconds
        args.tolerance_seconds = 1. if args.tolerance_seconds is None else args.tolerance_seconds
        if not all(math.isfinite(x) and x>=0 for x in (args.grace_seconds,args.tolerance_seconds)):
            parser.error('Grace and tolerance must be finite and nonnegative')
        annotations = sorted(args.annotations.glob('episode_*.json'))
        if not annotations or (args.expected_episodes is not None and len(annotations)!=args.expected_episodes):
            parser.error(f'Found {len(annotations)} annotations; expected {args.expected_episodes or "nonempty input"}')
        monitor = NavigationSuccessConfig(**(json.loads(args.config.read_text()) if args.config else {}))
        output.mkdir(parents=True, exist_ok=False); (output/'annotations').mkdir()
        for path in annotations:
            shutil.copy2(path,output/'annotations'/path.name)
        settings = dict(raw_dir=str(args.raw_dir.resolve()), episodes=[p.stem for p in annotations],
            annotation_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in annotations},
            monitor=asdict(monitor), video=args.video, grace_seconds=args.grace_seconds, tolerance_seconds=args.tolerance_seconds)
        write_json(output/'settings.json',settings)
    if args.prepare_only:
        print(f'PREPARED {len(settings["episodes"])} episodes at {output}; no replay started'); return
    for name in settings['episodes']:
        annotation = output/'annotations'/(name+'.json')
        if hashlib.sha256(annotation.read_bytes()).hexdigest()!=settings['annotation_hashes'][annotation.name]:
            raise ValueError(f'Frozen annotation changed: {annotation}')
        destination = output/name
        if (destination/'result.json').exists():
            continue
        destination.mkdir(exist_ok=True)
        with (destination/'worker.log').open('w') as log:
            process = subprocess.run([sys.executable,'-m','openpi.skill_data.navigation_statistics',
                '--output',str(output),'--worker',name],stdout=log,stderr=subprocess.STDOUT)
        write_json(destination/'process.json',dict(returncode=process.returncode))
        if process.returncode != 0 and (destination/'result.json').exists():
            (destination/'result.json').unlink()
        print(name, 'complete' if process.returncode==0 else 'FAILED: see worker.log', flush=True)
    summary = save_summary(output, settings)
    print(json.dumps(summary,indent=2))
    if summary['failed_episodes']:
        raise SystemExit('Some episodes failed; inspect summary and resume after addressing errors')


if __name__ == '__main__':
    main()
