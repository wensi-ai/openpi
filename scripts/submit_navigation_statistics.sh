#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 && $# != 5 ]] || [[ $# == 5 && "$5" != --video ]]; then
    echo 'Usage: submit_navigation_statistics.sh RAW_TASK_DIR ANNOTATION_TASK_DIR RUN_NAME EXPECTED_EPISODES [--video]' >&2
    echo 'Existing prepared runs are resumed; their frozen settings remain authoritative.' >&2
    exit 2
fi
video_args=()
if [[ $# == 5 ]]; then video_args=(--video); fi
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
prepare_python=${PREPARE_PYTHON:-/home/hamidreza/miniconda3/envs/behavior_copy_01/bin/python}
run_python=${ROLLOUT_PYTHON:-/home/hamidreza/miniconda3/envs/behavior_challenge/bin/python}
run_path=$(PYTHONPATH="$repo_dir/src" "$prepare_python" -c 'import sys; from openpi.skill_data.output_paths import output_path; print(output_path(sys.argv[1]))' "$3")
if [[ ! -f "$run_path/settings.json" ]]; then
    PYTHONPATH="$repo_dir/src" "$prepare_python" -m openpi.skill_data.navigation_statistics \
        --raw-dir "$1" --annotations "$2" --output "$run_path" --expected-episodes "$4" --prepare-only "${video_args[@]}"
else
    PYTHONPATH="$repo_dir/src" "$prepare_python" -m openpi.skill_data.navigation_statistics \
        --output "$run_path" --resume --prepare-only "${video_args[@]}"
fi
mkdir -p "$repo_dir/.output/slurm-logs"
printf -v command '%q ' /usr/bin/env -u DISPLAY -u ISAAC_PATH -u EXP_PATH -u CARB_APP_PATH \
    "PYTHONPATH=$repo_dir/src" OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 \
    "$run_python" -m openpi.skill_data.navigation_statistics --output "$run_path" --resume
sbatch --parsable --job-name navigation-statistics --partition gpu --nodelist slurm02 \
    --nodes 1 --ntasks 1 --gres gpu:1 --cpus-per-task 8 --mem 40G --time "${WALL_TIME:-24:00:00}" \
    --chdir "$repo_dir" --output "$repo_dir/.output/slurm-logs/%j.log" --wrap "$command"
