"""Export PPO training curves from multiple runs, including resumed event files."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAGS = {
    "Train/mean_reward": "Mean episode return",
    "Episode_Metrics/success": "Logged success metric",
    "Episode_Metrics/turn_rad": "Terminal turn (deg)",
    "Curriculum/goal_deg": "Curriculum goal (deg)",
    "Policy/mean_std": "Action std",
    "Loss/value": "Value loss",
}


def read_run(path):
    rows = {}
    for file in sorted(path.glob("events.out.tfevents.*")):
        events = EventAccumulator(str(file), size_guidance={"scalars": 0}).Reload()
        for tag in TAGS.keys() & set(events.Tags()["scalars"]):
            for event in events.Scalars(tag):
                row = rows.setdefault(event.step, {})
                if tag not in row or event.wall_time >= row[tag].wall_time:
                    row[tag] = event
    if not rows:
        raise ValueError(f"No matching PPO scalars in {path}")
    steps = sorted(rows)
    series = {}
    for tag, label in TAGS.items():
        values = np.array([rows[s][tag].value if tag in rows[s] else np.nan for s in steps])
        if np.isfinite(values).any():
            series[label] = np.degrees(values) if tag.endswith("turn_rad") else values
    return np.array(steps), series


def trailing_mean(values, window):
    valid = np.isfinite(values)
    sums = np.cumsum(np.where(valid, values, 0.0))
    counts = np.cumsum(valid)
    for a in (sums, counts):
        a[window:] -= a[:-window]
    return np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window", type=int, default=50)
    parser.add_argument("--samples-per-iteration", type=int, default=1024 * 32)
    args = parser.parse_args()
    if min(args.window, args.samples_per_iteration) < 1:
        parser.error("Window and samples per iteration must be positive")
    data = [(path, *read_run(path)) for path in args.runs]
    labels = [label for label in TAGS.values() if any(label in s for _, _, s in data)]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "training.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "iteration", "samples", *labels])
        for path, steps, series in data:
            for i, step in enumerate(steps):
                writer.writerow([path, step, (step + 1) * args.samples_per_iteration,
                                 *(series[k][i] if k in series else None for k in labels)])

    fig, axes = plt.subplots(math.ceil(len(labels) / 2), 2, figsize=(12, 8),
                             sharex=True, squeeze=False, layout="constrained")
    for ax, label in zip(axes.flat, labels):
        ax.set_title(label, loc="left")
        ax.grid(alpha=0.2)
        for i, (path, steps, series) in enumerate(data):
            if label not in series:
                continue
            values = series[label]
            color = f"C{i % 10}"
            if label == TAGS["Curriculum/goal_deg"]:
                ax.step(steps, values, where="post", color=color, label=path.name)
            else:
                ax.plot(steps, values, color=color, alpha=0.18, lw=0.7)
                ax.plot(steps, trailing_mean(values, args.window), color=color, lw=1.4,
                        label=path.name)
        ax.legend(fontsize=8)
    if len(labels) % 2:
        axes.flat[-1].remove()
    fig.suptitle(f"PPO training   |   raw and trailing mean ({args.window} rows)")
    fig.supxlabel("PPO iteration")
    fig.savefig(args.output / "training.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
