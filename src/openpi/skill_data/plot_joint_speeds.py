"""Plot every recorded simulation joint velocity with explicit units."""
import argparse
import json
import math
from pathlib import Path

try:
    from openpi.skill_data.output_paths import output_path
except ModuleNotFoundError:
    from output_paths import output_path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_joint_speeds(data, boundary, output):
    schema = data['telemetry_schema']
    names, units = schema['joint_names'], schema['joint_velocity_units']
    values = np.asarray([row['joint_velocities'] for row in data['rows']])
    if values.shape[1] != len(names) or len(names) != len(units):
        raise ValueError('Joint names, units and recorded DOFs must match')
    times = np.asarray([(row['frame']-boundary)/data['fps'] for row in data['rows']])
    window = (times >= -5) & (times <= 3)
    fig, axes = plt.subplots(math.ceil(len(names)/4), 4, figsize=(16, 2.2*math.ceil(len(names)/4)))
    for index, ax in enumerate(axes.flat):
        if index >= len(names):
            ax.set_visible(False)
            continue
        ax.plot(times[window], values[window,index], linewidth=.8)
        ax.axvline(0, color='black', linestyle=':')
        ax.set_xlim(max(-5, times[0]), min(3, times[-1]))
        ax.set_title(names[index], fontsize=9)
        ax.set_ylabel(units[index])
        ax.set_xlabel('Seconds relative to annotation boundary', fontsize=8)
    fig.suptitle('All simulated joint velocities — '+Path(data['episode']).stem)
    fig.tight_layout()
    fig.savefig(output, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('measurements', type=Path)
    parser.add_argument('--boundary', type=int, required=True)
    parser.add_argument('--output', type=output_path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_joint_speeds(json.loads(args.measurements.read_text()), args.boundary, args.output)


if __name__ == '__main__':
    main()
