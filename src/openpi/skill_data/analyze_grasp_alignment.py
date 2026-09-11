"""Summarize observed base and gripper repositioning, without inferring grasp intent."""
import argparse
import json
import math
from pathlib import Path

try:
    from openpi.skill_data.output_paths import output_path
except ModuleNotFoundError:
    from output_paths import output_path

import numpy as np
from scipy.spatial.transform import Rotation


def relative_gripper(row, arm):
    base = Rotation.from_quat(row['base_quaternion_xyzw'])
    gripper = row['grippers'][arm]
    position = base.inv().apply(np.asarray(gripper['position'])-np.asarray(row['base_position']))
    orientation = base.inv()*Rotation.from_quat(gripper['quaternion_xyzw'])
    return position, orientation


def summarize(data):
    rows = data['rows']
    boundary = data['annotation_boundary']
    first = next(row for row in rows if row['policy_nav_status']=='succeeded')
    end = next(row for row in rows if row['frame']==boundary)
    segment = [row for row in rows if first['frame']<=row['frame']<=boundary]
    yaw = np.unwrap([row['base_yaw_rad'] for row in segment])
    result = dict(episode=data['episode'], first_success_frame=first['frame'], boundary=boundary,
                  offset_s=(first['frame']-boundary)/data['fps'],
                  base_path_after_success_m=sum(float(np.linalg.norm(np.asarray(b['base_position'][:2])-np.asarray(a['base_position'][:2])))
                                               for a,b in zip(segment,segment[1:])),
                  net_base_yaw_change_deg=math.degrees(yaw[-1]-yaw[0]),
                  first_success_distance_m=first['distance_m'], boundary_distance_m=end['distance_m'],
                  first_success_heading_deg=math.degrees(first['heading_error_rad']),
                  boundary_heading_deg=math.degrees(end['heading_error_rad']),
                  first_success_yaw_rate_rad_s=first['yaw_rate_rad_s'],
                  target_displacement_during_repositioning_m=float(np.linalg.norm(np.asarray(first['target_position'])-np.asarray(end['target_position']))),
                  grippers={})
    for arm in first['grippers']:
        p0,q0 = relative_gripper(first,arm)
        p1,q1 = relative_gripper(end,arm)
        relative_poses = [relative_gripper(row,arm) for row in segment]
        result['grippers'][arm] = dict(
            maximum_position_excursion_relative_to_base_m=max(float(np.linalg.norm(p-p0)) for p,q in relative_poses),
            maximum_orientation_excursion_relative_to_base_deg=max(math.degrees((q0.inv()*q).magnitude()) for p,q in relative_poses),
            first_success_distance_to_target_m=first['grippers'][arm]['distance_to_radio_center_m'],
            boundary_distance_to_target_m=end['grippers'][arm]['distance_to_radio_center_m'],
            position_change_relative_to_base_m=float(np.linalg.norm(p1-p0)),
            orientation_change_relative_to_base_deg=math.degrees((q0.inv()*q1).magnitude()))
    lifted = next((row for row in rows if row['frame']>=boundary and row['target_position'][2]>end['target_position'][2]+.02),None)
    result['first_target_height_increase_over_2cm'] = None if lifted is None else dict(frame=lifted['frame'],time_s=lifted['time_s'])
    result['interpretation_limits'] = [
        'Observed poses and source actions do not declare a desired or unique grasp pose.',
        'A height increase is a review landmark, not a validated grasp-success criterion.',
        'These legacy recordings lack the installed serializer AG sentinel; replay grasp flags cannot establish original grasp state.',
    ]
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measurements',type=Path)
    parser.add_argument('--output',type=output_path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result=summarize(json.loads(args.measurements.read_text()))
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
