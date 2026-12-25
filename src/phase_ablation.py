"""Launch matched fixed-phase and randomized-phase curriculum training runs."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=Path("runs/phase"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds) or args.iterations < 1:
        parser.error("Use distinct nonnegative seeds and positive iterations")
    commands = []
    for seed in args.seeds:
        for name, width in (("fixed", 0), ("random", 15)):
            output = args.output / f"{name}_s{seed}"
            if not args.dry_run and output.exists() and any(output.iterdir()):
                parser.error(f"Run directory already contains data: {output}")
            commands.append([
                sys.executable, "-m", "src.screw_mjlab", "train", "--curriculum",
                "--grasp-pose", "optimized", "--reward-mode", "relational",
                "--num-envs", "1024", "--rollout-length", "32",
                "--iterations", str(args.iterations), "--seed", str(seed),
                "--phase-range-deg", str(width), "--output", str(output),
            ])
    for command in commands:
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
