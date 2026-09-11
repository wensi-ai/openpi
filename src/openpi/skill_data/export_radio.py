"""Export non-destructive, goal-preserving radio episode bundles.

This stage records skill contracts, not replay-derived success labels. Navigation
and grasp monitor semantics must be validated before exporting atomic BDDL goals.
"""
import argparse
import hashlib
import json
from pathlib import Path

try:
    from openpi.skill_data.output_paths import output_path
except ModuleNotFoundError:
    from output_paths import output_path
import shutil
import tempfile

import h5py
from bddl.parsing import parse_problem
from bddl.parsing import scan_tokens

TASK = "turning_on_radio"
SKILLS = {"move to": "navigate_to", "pick up from": "pick_up", "press": "press", "place on": "place_on"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_episode(path):
    with h5py.File(path, "r") as episode:
        data = episode["data"]
        config = json.loads(data.attrs["config"])
        scene = json.loads(data.attrs["scene_file"])
        demo = data["demo_0"]
        return {
            "task": config["task"],
            "object_bindings": scene["metadata"]["task"]["inst_to_name"],
            "versions": scene.get("versions", {}),
            "action_count": len(demo["action"]),
            "state_count": len(demo["state"]),
            "rollback_branches": list(demo.get("rollbacks", {})),
        }


def validate_parent(text):
    parsed = parse_problem(TASK, 0, "behavior-1k", predefined_problem=text)
    if not parsed[3]:
        raise ValueError("Original BDDL has no goals")
    return {name for names in parsed[1].values() for name in names}


def validate_goal_identity(original, exported):
    def goal(text):
        return next(section for section in scan_tokens(string=text) if isinstance(section, list) and section[0] == ":goal")
    if goal(original) != goal(exported):
        raise ValueError("Custom parent changed the original goal")


def bind_objects(value, reverse):
    if isinstance(value, list):
        return [bind_objects(item, reverse) for item in value]
    if value not in reverse:
        raise ValueError(f"Annotation object has no BDDL binding: {value}")
    return reverse[value]


def build_segments(annotation, episode):
    bindings = episode["object_bindings"]
    reverse = {name: inst for inst, name in bindings.items()}
    if len(reverse) != len(bindings):
        raise ValueError("Ambiguous scene object bindings")
    segments = []
    for skill in annotation["skill_annotation"]:
        descriptions = skill["skill_description"]
        if len(descriptions) != 1 or descriptions[0] not in SKILLS:
            raise ValueError(f"Unsupported skill: {descriptions}")
        start, end = skill["frame_duration"]
        if not (0 <= start < end <= episode["action_count"]):
            raise ValueError(f"Invalid annotation interval: {start}, {end}")
        segments.append({
            "skill_idx": skill["skill_idx"],
            "command": SKILLS[descriptions[0]],
            "source_annotation": skill,
            "bddl_object_ids": bind_objects(skill["object_id"], reverse),
            "manipulating_bddl_object_ids": bind_objects(skill.get("manipulating_object_id", []), reverse),
            "frame_alignment": "unverified",
            "interval_convention": "source_preserved_unverified",
            "outcome": "not_evaluated",
            "monitor_version": None,
            "atomic_bddl": None,
            "atomic_goal_status": "pending_replay_and_monitor_definition",
        })
    return segments


def make_bundle(annotation_path, episode_path, original_bddl):
    annotation = json.loads(annotation_path.read_text())
    episode = read_episode(episode_path)
    task = episode["task"]
    if task["activity_name"] != TASK or task["activity_definition_id"] != 0:
        raise ValueError(f"Unexpected source task: {task}")
    if task.get("predefined_problem"):
        raise ValueError("Episode overrides original BDDL; manual goal reconciliation required")
    if annotation["task_name"].replace(" ", "_") != TASK:
        raise ValueError("Annotation task does not match episode")
    original = original_bddl.read_text()
    objects = validate_parent(original)
    if set(episode["object_bindings"]) != objects:
        raise ValueError("Scene bindings do not match BDDL object declarations")
    if episode["state_count"] != episode["action_count"] + 1:
        raise ValueError("Expected one more state than action")
    return {
        "schema_version": 1,
        "status": "draft_not_replay_validated",
        "episode_id": episode_path.stem,
        "task_name": TASK,
        "original_bddl": {"path": str(original_bddl.resolve()), "sha256": digest(original_bddl)},
        "source_annotation": {"path": str(annotation_path.resolve()), "sha256": digest(annotation_path)},
        "source_episode": str(episode_path.resolve()),
        "parent_bddl": "parent.bddl",
        "parent_goal_validation": "identical_to_original",
        "episode": episode,
        "segments": build_segments(annotation, episode),
        "primitive_annotations": annotation.get("primitive_annotation", []),
    }


def export_task(raw_root, original_bddl, output, expected_count=200, limit=None):
    raw_root, original_bddl, output = map(Path, (raw_root, original_bddl, output))
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite export: {output}")
    if output.resolve().is_relative_to(raw_root.resolve()):
        raise ValueError("Output must be outside the original raw dataset")
    if output.resolve().is_relative_to(original_bddl.parent.resolve()):
        raise ValueError("Output must be outside the original task definitions")
    annotations = sorted((raw_root / "annotations/task-0000").glob("*.json"))
    episodes = {p.stem: p for p in (raw_root / "task-0000").glob("*.hdf5")}
    if len(annotations) != expected_count or {p.stem for p in annotations} != set(episodes):
        raise ValueError("Episode/annotation inventory does not match expected count")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    selected = annotations if limit is None else annotations[:limit]
    bundles = [make_bundle(p, episodes[p.stem], original_bddl) for p in selected]
    original = original_bddl.read_text()
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".radio-export-", dir=output.parent))
    try:
        for bundle in bundles:
            folder = staging / bundle["episode_id"]
            folder.mkdir()
            shutil.copyfile(original_bddl, folder / "parent.bddl")
            validate_goal_identity(original, (folder / "parent.bddl").read_text())
            (folder / "manifest.json").write_text(json.dumps(bundle, indent=2) + "\n")
        summary = {"schema_version": 1, "task": TASK, "available_episodes": len(annotations),
                   "exported_episodes": len(bundles), "episodes": [b["episode_id"] for b in bundles],
                   "status": "draft_not_replay_validated", "atomic_bddl_exported": False}
        (staging / "index.json").write_text(json.dumps(summary, indent=2) + "\n")
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
        return summary
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--original-bddl", type=Path, required=True)
    parser.add_argument("--output", type=output_path, required=True)
    parser.add_argument("--expected-count", type=int, default=200)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(json.dumps(export_task(args.raw_root, args.original_bddl, args.output, args.expected_count, args.limit), indent=2))


if __name__ == "__main__":
    main()
