"""Run one recorded navigation experiment with all artifacts under openpi/.output."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .output_paths import output_path


def run_logged(module, arguments, log):
    with log.open('w') as stream:
        subprocess.run([sys.executable, '-m', module, *map(str, arguments)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--annotation', type=Path, required=True)
    parser.add_argument('--output', type=output_path, required=True, help='Run name below openpi/.output')
    parser.add_argument('--end-frame', type=int)
    args = parser.parse_args()
    annotation = json.loads(args.annotation.read_text())
    skill = annotation['skill_annotation'][0]
    if skill['skill_type'] != ['navigation']:
        parser.error('Expected an initial navigation annotation')
    boundary = skill['frame_duration'][1]
    end = args.end_frame if args.end_frame is not None else boundary + 90
    if end < boundary:
        parser.error('The review must include the navigation boundary')
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / 'annotations'
    inputs.mkdir()
    staged = inputs / (args.episode.stem + '.json')
    shutil.copy2(args.annotation, staged)
    destination = output / args.episode.stem
    manifest = dict(episode=str(args.episode.resolve()), annotation=str(staged), end_frame=end, status='running')
    (output/'run.json').write_text(json.dumps(manifest, indent=2)+'\n')
    try:
        run_logged('openpi.skill_data.replay_video',
                   ['--episode', args.episode.resolve(), '--annotation', staged,
                    '--output', destination, '--end-frame', end], output / 'replay.log')
        (output/'inventory.json').write_text(json.dumps([dict(episode=args.episode.stem,
            annotation=str(staged), boundary=boundary, video=str(destination/'rollout.mp4'), returncode=0)], indent=2))
        run_logged('openpi.skill_data.plot_navigation_state',
                   ['--root', output, '--annotations', inputs, '--output', output/'policy-state'], output/'plot.log')
        manifest['status'] = 'completed'
    except Exception as error:
        manifest.update(status='failed', error=str(error))
        raise
    finally:
        (output/'run.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'EXPERIMENT_COMPLETE {output}', flush=True)


if __name__ == '__main__':
    main()
