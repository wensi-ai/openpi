"""Replay a deterministic pilot sample, preserving source annotation boundaries."""
import json
from pathlib import Path

try:
    from openpi.skill_data.output_paths import output_path
except ModuleNotFoundError:
    from output_paths import output_path
import subprocess
import sys


def main():
    root = Path('/data/behavior_1k/2026-challenge-rawdata')
    output = output_path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=False)
    selected = sorted(Path(sys.argv[2]).glob('episode_*.json'))
    if len(selected) != 6:
        raise ValueError('Expected six staged pilot annotations')
    results = []
    for annotation in selected:
        data = json.loads(annotation.read_text())
        skill = data['skill_annotation'][0]
        if skill['skill_type'] != ['navigation'] or skill['frame_duration'][0] != 0:
            raise ValueError('Pilot expects an initial navigation segment')
        boundary = skill['frame_duration'][1]
        episode = root/'task-0000'/annotation.with_suffix('.hdf5').name
        destination = output/annotation.stem
        with (output/(annotation.stem+'.log')).open('w') as log:
            result = subprocess.run([
                sys.executable, "-m", "openpi.skill_data.replay_video",
                "--annotation", str(annotation),
                '--episode', str(episode), '--output', str(destination), '--end-frame', str(boundary+90),
            ], check=False, stdout=log, stderr=subprocess.STDOUT)
        results.append(dict(episode=annotation.stem, annotation=str(annotation),
                            boundary=boundary, annotation_metadata=data['meta_data'],
                            video=str(destination/'rollout.mp4'), returncode=result.returncode))
        (output/'inventory.json').write_text(json.dumps(results, indent=2))
    if any(item['returncode'] for item in results):
        raise SystemExit('Some replays failed; inspect inventory and log')
    with (output/'plot.log').open('w') as log:
        subprocess.run([sys.executable, '-m', 'openpi.skill_data.plot_navigation_state',
                        '--root', str(output), '--annotations', str(Path(sys.argv[2]).resolve()),
                        '--output', str(output/'policy-state')], check=True, stdout=log, stderr=subprocess.STDOUT)



if __name__ == '__main__':
    main()
