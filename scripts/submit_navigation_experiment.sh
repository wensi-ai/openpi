#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
    echo 'Usage: submit_navigation_experiment.sh EPISODE ANNOTATION RUN_NAME' >&2
    exit 2
fi
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
episode_path=$(realpath -- "$1")
annotation_path=$(realpath -- "$2")
mkdir -p "$repo_dir/.output/slurm-logs"
printf -v command '%q ' /usr/bin/env -u DISPLAY -u ISAAC_PATH -u EXP_PATH -u CARB_APP_PATH \
    "PYTHONPATH=$repo_dir/src" OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 \
    /home/hamidreza/miniconda3/envs/behavior_challenge/bin/python \
    -m openpi.skill_data.run_navigation_experiment --episode "$episode_path" --annotation "$annotation_path" --output "$3"
sbatch --parsable --job-name navigation-review --partition gpu --nodelist slurm02 \
    --nodes 1 --ntasks 1 --gres gpu:1 --cpus-per-task 8 --mem 40G --time 00:15:00 \
    --chdir "$repo_dir" --output "$repo_dir/.output/slurm-logs/%j.log" --wrap "$command"
