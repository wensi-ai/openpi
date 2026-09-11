"""Shared output root for policy experiments, independent of working directory."""
from pathlib import Path

OUTPUT_ROOT = Path(__file__).resolve().parents[3] / '.output'


def output_path(value):
    """Resolve run-relative names; reject outputs outside the ignored root."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        if path.parts and path.parts[0] == '.output':
            path = Path(*path.parts[1:])
        path = OUTPUT_ROOT / path
    path = path.resolve()
    if path == OUTPUT_ROOT or not path.is_relative_to(OUTPUT_ROOT):
        raise ValueError(f'Experiment output must be a child of {OUTPUT_ROOT}: {value}')
    return path


def configure_runtime_logs():
    """Use OmniGibson's supported appdata setting for Kit logs and runtime data."""
    import os
    runtime = OUTPUT_ROOT / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    os.environ['OMNIGIBSON_APPDATA_PATH'] = str(runtime)
