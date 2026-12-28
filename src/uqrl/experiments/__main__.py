"""Run an experiment with python -m uqrl.experiments CONFIG.yaml."""

from argparse import ArgumentParser

import yaml

from .manager import ExperimentManager
from .results import config_id
from .runner import run_plan
from .terminal import SweepProgress


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Path to the experiment YAML")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--epsilons", nargs="+", type=float)
    parser.add_argument("--learning-rates", nargs="+", type=float)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent CPU processes (default 1)")
    parser.add_argument("--no-progress", action="store_true", help="Only print completed run paths")
    parser.add_argument("--dry-run", action="store_true", help="List runs without writing files")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be a positive integer.")
    try:
        runs = ExperimentManager.plan(
            args.config, seeds=args.seeds, epsilons=args.epsilons, learning_rates=args.learning_rates
        )
    except (ValueError, TypeError, FileNotFoundError, yaml.YAMLError) as error:
        parser.error(str(error))
    groups = {}
    for run in runs:
        cfg = run.config
        key = config_id(cfg)
        if key not in groups:
            groups[key] = {**cfg, "seed": []}
        groups[key]["seed"].append(cfg["seed"])
    print(f"{len(groups)} configurations, {len(runs)} runs", flush=True)
    if args.dry_run:
        print(yaml.safe_dump(groups, sort_keys=False, default_flow_style=None))
        return
    print(f"Execution folder: {runs[0].root}", flush=True)
    print(f"Using up to {min(args.workers, len(runs))} workers", flush=True)
    progress = None if args.no_progress else SweepProgress(runs)
    try:
        for completed, folder in enumerate(run_plan(runs, args.workers, progress=progress), start=1):
            if progress is None:
                print(f"[{completed}/{len(runs)}] {folder}", flush=True)
    finally:
        if progress:
            progress.close()


if __name__ == "__main__":
    main()
