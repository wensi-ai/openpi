"""Render recorded states to a review video and log gripper/target pose evidence."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

try:
    from openpi.skill_data.output_paths import output_path, configure_runtime_logs
except ModuleNotFoundError:
    from output_paths import output_path, configure_runtime_logs
import subprocess

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from openpi.policies.stage_tracking import StageTracker
from openpi.skill_data.navigation import geometry
from openpi.skill_data.replay_navigation import joint_telemetry, telemetry_schema


CAMERAS = [('zed_link', 'Head'), ('left_realsense_link', 'Left wrist'), ('right_realsense_link', 'Right wrist')]


def as_list(value):
    return value.detach().cpu().tolist()


def measure_state(robot, target, frame, fps):
    position, quaternion = robot.get_position_orientation()
    target_position, target_quaternion = target.get_position_orientation()
    linear, angular = robot.get_linear_velocity(), robot.get_angular_velocity()
    result = dict(frame=frame, time_s=frame/fps, base_position=as_list(position),
                  base_quaternion_xyzw=as_list(quaternion), target_position=as_list(target_position),
                  target_quaternion_xyzw=as_list(target_quaternion),
                  speed_m_s=float(np.linalg.norm(as_list(linear)[:2])), yaw_rate_rad_s=abs(float(angular[2])),
                  **geometry(as_list(position), as_list(quaternion), as_list(target_position)))
    result['grippers'] = {}
    for arm in robot.arm_names:
        eef_position, eef_quaternion = robot.get_eef_position(arm), robot.get_eef_orientation(arm)
        # The source uses assisted grasping. Preserve its restored object identity;
        # do not infer an actual grasp from a near gripper or a controller command.
        held = robot._ag_obj_in_hand[arm] if robot.grasping_mode != 'physical' else None
        result['grippers'][arm] = dict(position=as_list(eef_position), quaternion_xyzw=as_list(eef_quaternion),
            distance_to_radio_center_m=float(np.linalg.norm(np.asarray(as_list(eef_position))-np.asarray(as_list(target_position)))),
            assisted_object=None if held is None else held.name,
            grasp_status=str(robot.is_grasping(arm=arm, candidate_obj=target)))
    return result


def annotated_skill(annotation, frame):
    for skill in annotation['skill_annotation']:
        start, end = skill['frame_duration']
        if start <= frame < end:
            return '/'.join(skill['skill_description'])
    return 'outside annotation range'


def render_frame(sim, robot, row, annotation, boundary, side, render_iterations):
    for _ in range(render_iterations):
        sim.render()
    canvas = Image.new('RGB', (side*3, side+96), '#151b25')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
    except OSError:
        font = ImageFont.load_default()
    lines = [f"Recorded rollout | frame {row['frame']} | t={row['time_s']:.2f}s | annotation: {annotated_skill(annotation, row['frame'])}",
             f"Nav monitor: {row['policy_nav_status']} | boundary frame {boundary} | distance={row['distance_m']:.3f}m | speed={row['speed_m_s']:.3f}m/s",
             f"Heading error={math.degrees(row['heading_error_rad']):.1f}deg | yaw rate={math.degrees(row['yaw_rate_rad_s']):.1f}deg/s | success is latched"]
    for index, line in enumerate(lines):
        draw.text((8, 4+index*22), line, font=font, fill='white')
    for index, (key, label) in enumerate(CAMERAS):
        sensor = next((sensor for name, sensor in robot.sensors.items() if key in name), None)
        if sensor is None:
            raise RuntimeError(f'Missing review camera: {key}')
        observation, _ = sensor.get_obs()
        rgb = observation['rgb'].detach().cpu().numpy()[..., :3]
        canvas.paste(Image.fromarray(rgb), (index*side, 96))
        draw.text((index*side+8, 75), label, font=font, fill='#99d8c9')
    return canvas


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    configure_runtime_logs()
    import omnigibson as og
    import torch
    from omnigibson.envs.data_wrapper import DataPlaybackWrapper
    from omnigibson.macros import gm

    class ReviewPlayback(DataPlaybackWrapper):
        def create_dataset(self, *args, **kwargs):
            pass
        def close_dataset(self):
            pass

    annotation = json.loads(args.annotation.read_text())
    start, boundary = annotation['skill_annotation'][0]['frame_duration']
    gm.ENABLE_TRANSITION_RULES = False
    gm.RENDER_VIEWER_CAMERA = False
    rows, encoder = [], None
    try:
        with h5py.File(args.episode, 'r') as source:
            demo = source['data/demo_0']
            if json.loads(demo.attrs.get('transitions', '{}')):
                raise ValueError('Object-transition replay is not supported')
            config = json.loads(source['data'].attrs['config'])
            scene = json.loads(source['data'].attrs['scene_file'])
            fps = config['env']['action_frequency']
            wrapper = ReviewPlayback.create_from_hdf5(
                input_path=str(args.episode), output_path=str(args.output/'unused.hdf5'),
                include_task=False, include_task_obs=False, include_robot_control=False, include_contacts=True,
                robot_obs_modalities=['rgb'], external_sensors_config=[],
                include_sensor_names=[key for key, _ in CAMERAS],
                robot_sensor_config={'VisionSensor':{'sensor_kwargs':{'image_height':args.side,'image_width':args.side}}})
            robot = wrapper.env.robots[0]
            target_name = scene['metadata']['task']['inst_to_name']['radio_receiver.n.01_1']
            target = wrapper.env.scene.object_registry('name', target_name)
            tracker = StageTracker()
            tracker.start_stage('navigate_to',target_name,command_id=args.episode.stem,started_at_s=start/fps)
            end = min(args.end_frame if args.end_frame is not None else len(demo['state'])-1, len(demo['state'])-1)
            with (args.output/'encoder.log').open('w') as log:
                encoder = subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','warning','-nostdin',
                    '-f','rawvideo','-pix_fmt','rgb24','-s',f'{args.side*3}x{args.side+96}',
                    '-r',str(fps/args.stride),'-i','pipe:0','-an','-c:v','libx264','-threads','2',
                    '-preset','veryfast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',
                    str(args.output/'rollout.mp4')],stdin=subprocess.PIPE,stderr=log)
                for frame in range(end+1):
                    state = torch.as_tensor(demo['state'][frame,:int(demo['state_size'][frame])],device=og.sim.device)
                    og.sim.load_state(state,serialized=True)
                    row = measure_state(robot,target,frame,fps)
                    row.update(joint_telemetry(robot, demo, frame))
                    status = tracker.observe_stage(dict(row,command_id=args.episode.stem,target=target_name)) if frame>=start else {'status':'idle'}
                    row['policy_nav_status'] = status['status']
                    rows.append(row)
                    if frame % args.stride == 0:
                        picture = render_frame(og.sim,robot,row,annotation,boundary,args.side,
                                               16 if frame==0 else args.render_iterations)
                        encoder.stdin.write(picture.tobytes())
                        if frame in (252,486,548,656):
                            picture.save(args.output/f'frame-{frame:04d}.png')
                    if frame % 100 == 0:
                        print('VIDEO_FRAME',args.episode.stem,frame,end,flush=True)
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError('ffmpeg failed; inspect encoder.log')
            (args.output/'measurements.json').write_text(json.dumps(dict(episode=str(args.episode),
                fps=fps,video_fps=fps/args.stride,video_state_stride=args.stride,annotation_boundary=boundary,
                mode='recorded_state_restore_no_physics_step',grasping_mode=robot.grasping_mode,
                grasp_status_provenance='Raw replay API result, not a validated original grasp label. Legacy state arrays may omit grasp constraints.',
                target_name=target_name,monitor_config=asdict(tracker.navigation_config),
                telemetry_schema=telemetry_schema(robot, config),rows=rows),indent=2))
            print('VIDEO_REPLAY_COMPLETE',args.episode.stem,len(rows),flush=True)
    finally:
        if encoder is not None and encoder.poll() is None:
            encoder.terminate()
            encoder.wait()
        og.shutdown()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode',type=Path,required=True)
    parser.add_argument('--annotation',type=Path,required=True)
    parser.add_argument('--output',type=output_path,required=True)
    parser.add_argument('--stride',type=int,default=2)
    parser.add_argument('--side',type=int,default=320)
    parser.add_argument('--render-iterations',type=int,default=4)
    parser.add_argument('--end-frame',type=int)
    args=parser.parse_args()
    if args.stride<1 or args.side<2 or args.side%2 or args.render_iterations<1:
        parser.error('Require positive stride/render iterations and an even positive image side')
    run(args)


if __name__ == '__main__':
    main()
