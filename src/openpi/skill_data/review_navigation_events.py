"""Render fixed pilot events and collect separate, previously unused episodes."""
import json
from pathlib import Path

try:
    from openpi.skill_data.output_paths import output_path
except ModuleNotFoundError:
    from output_paths import output_path
import subprocess
import sys


def main():
    output = output_path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(Path(sys.argv[2]).read_text())
    results = []
    for item in plan:
        command = [sys.executable, str(Path(__file__).with_name('replay_navigation.py')),
                   '--episode', '/data/behavior_1k/2026-challenge-rawdata/task-0000/'+item['episode']+'.hdf5',
                   '--output', str(output/item['episode']), '--end-frame', str(item['end_frame'])]
        if item.get('snapshot_frames'):
            command += ['--snapshots', '--snapshot-frames', *map(str, item['snapshot_frames'])]
        with (output/(item['episode']+'.log')).open('w') as log:
            result = subprocess.run(command, check=False, stdout=log, stderr=subprocess.STDOUT)
        results.append(dict(item, returncode=result.returncode))
        (output/'inventory.json').write_text(json.dumps(results, indent=2))
    if any(item['returncode'] for item in results):
        raise SystemExit('Replay failure: inspect inventory and Slurm log')


if __name__ == '__main__':
    main()
