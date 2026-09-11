"""Compare frozen arrival-candidate variants; never export atomic success labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

try:
    from openpi.skill_data.output_paths import output_path
except ModuleNotFoundError:
    from output_paths import output_path

from analyze_navigation import evaluate, first_success
from navigation import NavigationCriteria


def summarize_variant(rows, criteria, boundary, fps):
    trace = evaluate(rows, criteria)
    first = first_success(trace)
    at_boundary = next(row for row in trace if row['frame'] == boundary)
    reversions = [current['frame'] for previous, current in zip(trace, trace[1:])
                 if previous['status'] == 'success' and current['status'] != 'success']
    return {
        'first_candidate_frame': first,
        'candidate_at_annotation_boundary': at_boundary['status'] == 'success',
        'confirmation_offset_s': None if first is None else (first-boundary)/fps,
        'candidate_reversions': reversions,
        'candidate_samples_earlier_than_boundary_minus_60': sum(
            row['status'] == 'success' and row['frame'] < boundary-60 for row in trace),
    }, trace


def evaluate_episode(data, boundary, recipe, start_frame=0):
    if data['fps'] != recipe['fps_required']:
        raise ValueError('Frozen sample-count experiment requires 30 Hz data')
    rows = [row for row in data["rows"] if row["frame"] >= start_frame]
    if not rows or rows[0]["frame"] != start_frame:
        raise ValueError("Missing annotation entry state")
    reports, traces = {}, {}
    for name, config in recipe['variants'].items():
        reports[name], traces[name] = summarize_variant(
            rows, NavigationCriteria(**config), boundary, data['fps'])
    return reports, traces


def write_trace(path, traces):
    names = list(traces)
    with path.open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['frame', *names])
        for rows in zip(*(traces[name] for name in names)):
            writer.writerow([rows[0]['frame'], *[
                'candidate_ready' if row['status'] == 'success' else row['status'] for row in rows]])


def write_review(output, results):
    lines = ['# Frozen arrival-candidate experiment', '',
             'Values below are first candidate frames, not atomic success labels. The comparison used six pilot and four separate episodes. Parameters were frozen before inspecting the separate episode outcomes.', '',
             '| Episode | Split | Annotation boundary | Baseline | 1 s stability | 1 s + geometry tolerance |',
             '|---|---|---:|---:|---:|---:|']
    for item in results:
        values = [str(value['first_candidate_frame']) for value in item['variants'].values()]
        lines.append('| '+ ' | '.join([item['episode'], item['split'], str(item['boundary']), *values])+' |')
    lines += ['',
        'The refined variants keep body-motion limits unchanged. One second means 31 consecutive samples at 30 Hz. The geometry-tolerance variant uses 1.11 m and 16 degrees, compared with 1.10 m and 15 degrees. These margins are exploratory, not calibrated sensor uncertainties.', '',
        'None means no candidate was found through annotation boundary +90 frames (three seconds); it is not a full-episode failure. Evaluation starts at each navigation annotation entry.', '',
        'Actuator/joint and command signals remain diagnostic-only. No success latching, policy changes, parent BDDL changes, or training-label changes were introduced.', '',
        'Agreement with an annotation boundary is not accuracy: semantic endpoints and the target approach region are not independently established. Post-boundary candidates must not relabel the earlier segment. Reversions show that a candidate was followed by a state failing the same predicate, not that the task necessarily failed.', '',
        'Inspect report.json for per-episode boundary status, readiness reversions, and pre-boundary events. Each episode also has a candidate trace CSV.',
    ]
    (output/'REVIEW.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--output', type=output_path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_text())
    pilot = json.loads((args.pilot/'inventory.json').read_text())
    review = json.loads((args.review/'inventory.json').read_text())
    held_out = [item for item in review if item['split'] == 'held_out']
    if {item['episode'] for item in held_out} != set(recipe['held_out_episodes']):
        raise ValueError('Held-out inventory does not match frozen experiment')
    if any(item['returncode'] for item in pilot+review):
        raise ValueError('Replay failures require inspection before evaluation')
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for root, items, split in [(args.pilot, pilot, 'pilot'), (args.review, held_out, 'held_out')]:
        for item in items:
            data = json.loads((root/item['episode']/'measurements.json').read_text())
            start = 0
            if split == 'held_out':
                annotation = json.loads((args.annotations/(item['episode']+'.json')).read_text())
                skill = annotation['skill_annotation'][0]
                if skill['skill_type'] != ['navigation'] or skill['frame_duration'][1] != item['boundary']:
                    raise ValueError('Annotation does not match replay plan')
                start = skill['frame_duration'][0]
            variants, traces = evaluate_episode(data, item['boundary'], recipe, start_frame=start)
            results.append(dict(episode=item['episode'], split=split, start_frame=start, boundary=item['boundary'], variants=variants))
            write_trace(args.output/(item['episode']+'.csv'), traces)
    report = dict(status='experimental_candidates_not_success_labels', recipe=recipe,
                  recipe_sha256=hashlib.sha256(args.recipe.read_bytes()).hexdigest(), episodes=results)
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    write_review(args.output, results)
    print((args.output/'REVIEW.md').read_text())


if __name__ == '__main__':
    main()
