"""Fingerprint relevant source arrays to compare node-local raw datasets."""
import hashlib
import json
from pathlib import Path
import sys

try:
    from openpi.skill_data.output_paths import output_path
except ModuleNotFoundError:
    from output_paths import output_path

import h5py


def fingerprint(path, end_frame):
    with h5py.File(path, 'r') as source:
        demo = source['data/demo_0']
        result = {'action_count': len(demo['action']), 'state_count': len(demo['state']),
                  'init_metadata_present': 'init_metadata' in demo,
                  'rollback_names': list(demo.get('rollbacks', {}))}
        for key in ('action', 'state', 'state_size'):
            result[key+'_pilot_sha256'] = hashlib.sha256(demo[key][:end_frame+1].tobytes()).hexdigest()
        result['scene_sha256'] = hashlib.sha256(source['data'].attrs['scene_file'].encode()).hexdigest()
        return result


def main():
    annotations = Path(sys.argv[1])
    result = {}
    for path in sorted(annotations.glob('episode_*.json')):
        boundary = json.loads(path.read_text())['skill_annotation'][0]['frame_duration'][1]
        raw = Path('/data/behavior_1k/2026-challenge-rawdata/task-0000')/path.with_suffix('.hdf5').name
        result[path.stem] = fingerprint(raw, boundary+90)
    destination = output_path(sys.argv[2])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
