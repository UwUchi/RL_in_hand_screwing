"""Compare deterministic checkpoints on paired native MuJoCo episodes."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

import numpy as np
import torch

from .grasp_poses import GRASP_KEYS
from .screw import PregraspError, ScrewEnv
from .screw_mjlab import DECIMATION, cpu_policy


def episode(env, policy, seed, phase=None):
    try:
        obs, reset = env.reset(seed=seed, options={"phase_deg": phase})
    except PregraspError:
        return dict(seed=seed, phase_deg=env.phase_deg, start_deg=None, retries=env.grasp_retries,
                    outcome="reset_failed", turn_deg=None, steps=0, seconds=None, pairs="", warnings=0)
    warnings = 0
    while True:
        action = policy(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
        obs, _, terminated, truncated, info = env.step(action)
        if info["nonfinite_substeps"] or info["simulation_anomaly"]:
            raise RuntimeError(f"Invalid simulation at seed {seed}, step {env.steps}")
        warnings += info["warning_count"]
        if terminated or truncated:
            break
    outcome = "success" if info["is_success"] else "collision" if info["self_collision"] else "timeout"
    return dict(seed=seed, phase_deg=reset["phase_deg"], start_deg=math.degrees(env.start_angle), retries=env.grasp_retries,
                outcome=outcome, turn_deg=math.degrees(info["turn_rad"]), steps=env.steps,
                seconds=env.steps * DECIMATION * env.model.opt.timestep,
                pairs="|".join(info["self_collision_pairs"]), warnings=warnings)


def summarize(rows):
    times = [r["seconds"] for r in rows if r["outcome"] == "success"]
    turns = [r["turn_deg"] for r in rows if r["turn_deg"] is not None]
    collisions = sum(r["outcome"] == "collision" for r in rows)
    timeouts = sum(r["outcome"] == "timeout" for r in rows)
    n = len(rows)
    return dict(episodes=n, successes=len(times), success_rate=len(times) / n,
                reset_failures=n - len(turns), collisions=collisions, collision_rate=collisions / n,
                timeouts=timeouts, timeout_rate=timeouts / n,
                mean_turn_deg=mean(turns) if turns else None,
                median_success_s=median(times) if times else None,
                warning_episodes=sum(r["warnings"] > 0 for r in rows))


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_scan(output, details, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    goals = sorted({row["goal_deg"] for row in summaries})
    paths = list(dict.fromkeys(row["checkpoint"] for row in summaries))
    fig, axes = plt.subplots(len(goals), 1, figsize=(9, 3 * len(goals)), squeeze=False,
                             layout="constrained")
    bars, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    width = 0.8 / len(paths)
    for i, path in enumerate(paths):
        label = str(Path(path).relative_to(Path(path).parent.parent))
        rates = []
        for goal, panel in zip(goals, axes[:, 0]):
            rows = sorted((r for r in details if r["checkpoint"] == path and r["goal_deg"] == goal),
                          key=lambda r: r["phase_deg"])
            panel.plot([r["phase_deg"] for r in rows], [r["turn_deg"] for r in rows],
                       "o-", ms=3, label=label)
            rates.append(100 * next(r["success_rate"] for r in summaries
                                    if r["checkpoint"] == path and r["goal_deg"] == goal))
        ax.bar(np.arange(len(goals)) + (i - (len(paths) - 1) / 2) * width, rates, width, label=label)
    for goal, panel in zip(goals, axes[:, 0]):
        panel.axhline(goal, ls="--", color="grey", lw=1)
        panel.set(ylabel="Net turn (deg)", title=f"Target {goal:g}°")
        panel.grid(alpha=0.2)
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("Initial phase offset (deg)")
    ax.set(xticks=np.arange(len(goals)), xticklabels=[f"{g:g}°" for g in goals],
           xlabel="Target", ylabel="Success rate (%)", ylim=(0, 105))
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(output / "phase_turn.png", dpi=180)
    bars.savefig(output / "success_rate.png", dpi=180)
    plt.close(fig)
    plt.close(bars)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--goal-deg", type=float, action="append", required=True,
                        help="Repeat for multiple targets")
    parser.add_argument("--grasp-pose", choices=GRASP_KEYS, required=True)
    parser.add_argument("--max-episode-steps", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--episodes", type=int, help="Random episodes (default 30)")
    mode.add_argument("--phases", type=float, nargs="+", help="Explicit offsets in degrees")
    mode.add_argument("--phase-scan", type=int, nargs=3, metavar=("START", "STOP", "STEP"),
                      help="Inclusive integer grid in degrees")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0 or not all(0 < g <= 360 for g in args.goal_deg):
        parser.error("Use a nonnegative seed and targets in (0, 360]")
    if args.phase_scan:
        start, stop, step = args.phase_scan
        if step <= 0 or stop < start or (stop - start) % step:
            parser.error("Use an increasing grid with a positive step that reaches STOP")
        phases = range(start, stop + 1, step)
    elif args.phases:
        if not all(map(math.isfinite, args.phases)) or len(set(args.phases)) != len(args.phases):
            parser.error("Use distinct finite phases")
        phases = args.phases
    else:
        if args.episodes is not None and args.episodes < 1:
            parser.error("Use positive episode count")
        phases = [None] * (args.episodes or 30)
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    details, summaries = [], []
    with ScrewEnv(scene="primitive", grasp_pose=args.grasp_pose,
                  max_episode_steps=args.max_episode_steps) as env:
        for path in args.checkpoints:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            policy = cpu_policy(SimpleNamespace(actor_state=checkpoint["actor_state_dict"]), env)
            for goal in args.goal_deg:
                env.set_goal_degrees(goal)
                rows = [episode(env, policy, args.seed + i, phase) for i, phase in enumerate(phases)]
                config = dict(checkpoint=str(path), pose=args.grasp_pose, goal_deg=goal,
                              limit=env.max_episode_steps, first_seed=args.seed)
                details.extend(config | row for row in rows)
                summaries.append(config | summarize(rows))
                write_csv(args.output / "episodes.csv", details)
                write_csv(args.output / "summary.csv", summaries)
                print(summaries[-1], flush=True)
    if args.phases or args.phase_scan:
        plot_scan(args.output, details, summaries)


if __name__ == "__main__":
    main()
