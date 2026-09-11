"""Restore raw states and measure navigation; leaves original episode untouched."""
import argparse
import json
from pathlib import Path

try:
    from openpi.skill_data.output_paths import output_path, configure_runtime_logs
except ModuleNotFoundError:
    from output_paths import output_path, configure_runtime_logs

import h5py
import numpy as np

if __package__:
    from .navigation import geometry
else:
    from navigation import geometry


def save_head_snapshot(sim, robot, output, frame):
    """Render without advancing physics and save the first configured RGB sensor."""
    from PIL import Image

    for _ in range(8):
        sim.render()
    for sensor in robot.sensors.values():
        observation, _ = sensor.get_obs()
        if "rgb" in observation:
            image = observation["rgb"].detach().cpu().numpy()[..., :3]
            Image.fromarray(image).save(output / f"head-frame-{frame:04d}.png")
            return
    raise RuntimeError("No configured RGB sensor produced a snapshot")


def joint_telemetry(robot, demo, frame):
    """Only recorded/restored kinematics and source actions, never replay effort estimates."""
    return {
        "joint_positions": robot.get_joint_positions().detach().cpu().tolist(),
        "joint_velocities": robot.get_joint_velocities().detach().cpu().tolist(),
        "linear_velocity_world": robot.get_linear_velocity().detach().cpu().tolist(),
        "angular_velocity_world": robot.get_angular_velocity().detach().cpu().tolist(),
        "source_action": demo["action"][frame].tolist() if frame < len(demo["action"]) else None,
    }


def telemetry_schema(robot, config):
    return {
        "joint_names": robot.dof_names_ordered,
        "joint_velocity_units": ["rad/s" if rotational else "m/s" for rotational in robot.get_joint_dof_types().tolist()],
        "base_joint_indices": robot.base_control_idx.detach().cpu().tolist(),
        "base_action_indices": robot.base_action_idx.detach().cpu().tolist(),
        "is_holonomic_base": robot.is_holonomic_base,
        "is_two_wheel": robot.is_two_wheel,
        "configured_robot_sensors": config["robots"][0].get("sensor_config", {}),
        "recorded_effort": "unavailable: not serialized",
        "recorded_motor_targets": "unavailable: not serialized",
        "motion_signal_origin": "simulator restored kinematics, not physical IMU or encoder measurements",
        "source_action_timing": "action[i] follows state[i]; command units depend on source controller config",
        "source_controller_config": config["robots"][0].get("controller_config", {}),
    }


def run(args):
    output = args.output
    args.output.mkdir(parents=True, exist_ok=False)
    configure_runtime_logs()
    import omnigibson as og
    import torch
    from omnigibson.envs.data_wrapper import DataPlaybackWrapper
    from omnigibson.macros import gm

    gm.ENABLE_TRANSITION_RULES = False
    gm.RENDER_VIEWER_CAMERA = False

    class MeasurementPlayback(DataPlaybackWrapper):
        def create_dataset(self, *args, **kwargs):
            pass

        def close_dataset(self):
            pass

    with h5py.File(args.episode, "r") as source:
        config = json.loads(source["data"].attrs["config"])
        recorded_scene = json.loads(source["data"].attrs["scene_file"])
        demo = source["data/demo_0"]
        if json.loads(demo.attrs.get("transitions", "{}")):
            raise ValueError("Transition replay is not implemented; refusing potentially incorrect state restoration")
        fps = config["env"]["action_frequency"]
        wrapper = MeasurementPlayback.create_from_hdf5(
            input_path=str(args.episode), output_path=str(output / "unused.hdf5"),
            include_task=False, include_task_obs=False, include_robot_control=False,
            include_contacts=True, robot_obs_modalities=["rgb"] if args.snapshots else [], external_sensors_config=[],
            include_sensor_names=["zed_link"],
            robot_sensor_config={"VisionSensor": {"sensor_kwargs": {"image_height": 256, "image_width": 256}}},
        )
        robot = wrapper.env.robots[0]
        bindings = recorded_scene["metadata"]["task"]["inst_to_name"]
        target = wrapper.env.scene.object_registry("name", bindings["radio_receiver.n.01_1"])
        rows = []
        snapshot_frames = set(args.snapshot_frames or [0, 254, 265, 268, args.end_frame])
        try:
            for frame in range(args.start_frame, min(args.end_frame + 1, len(demo["state"]))):
                state = torch.as_tensor(demo["state"][frame, :int(demo["state_size"][frame])], device=og.sim.device)
                og.sim.load_state(state, serialized=True)
                # No physics step: these measurements describe the recorded pre-action state.
                position, quaternion = robot.get_position_orientation()
                target_position, _ = target.get_position_orientation()
                position, quaternion, target_position = [v.detach().cpu().numpy() for v in (position, quaternion, target_position)]
                linear = robot.get_linear_velocity().detach().cpu().numpy()
                angular = robot.get_angular_velocity().detach().cpu().numpy()
                row = {"frame": frame, "time_s": frame / fps, "base_position": position.tolist(),
                       "base_quaternion_xyzw": quaternion.tolist(), "target_position": target_position.tolist(),
                       "speed_m_s": float(np.linalg.norm(linear[:2])), "yaw_rate_rad_s": float(abs(angular[2])),
                       **geometry(position, quaternion, target_position),
                       **joint_telemetry(robot, demo, frame)}
                rows.append(row)
                if args.snapshots and frame in snapshot_frames:
                    save_head_snapshot(og.sim, robot, output, frame)
                if frame % 50 == 0:
                    print("REPLAY_FRAME", frame, row["distance_m"], flush=True)
            (output / "measurements.json").write_text(json.dumps({"episode": str(args.episode), "fps": fps,
                "mode": "recorded_state_restore_no_physics_step",
                "source_versions": recorded_scene.get("versions", {}),
                "runtime_omnigibson": og.__version__, "robot_forward_assumption": "+X",
                "telemetry_schema": telemetry_schema(robot, config),
                "rows": rows}, indent=2))
            print("NAVIGATION_REPLAY_COMPLETE", len(rows), flush=True)
        finally:
            og.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=output_path, required=True)
    parser.add_argument("--end-frame", type=int, default=330)
    parser.add_argument("--snapshots", action="store_true")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--snapshot-frames", nargs="+", type=int)
    args = parser.parse_args()
    if args.start_frame < 0 or args.end_frame < args.start_frame:
        parser.error("Require 0 <= start-frame <= end-frame")
    run(args)


if __name__ == "__main__":
    main()
