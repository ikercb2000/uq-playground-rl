"""Run and compare the separate and uncertainty-aware FrozenLake experiments."""

import csv
from argparse import ArgumentParser
from datetime import datetime
from os.path import relpath
from pathlib import Path

import torch
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator

from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.references.exact import frozen_lake_transitions
from uqrl.evaluation.visualization import plot_learning_curve
from uqrl.experiments import ExperimentManager
from uqrl.uncertainty.decomposition import entropy_decomposition
from uqrl.uncertainty.measures import kl_divergence, total_variation_distance
from uqrl.utils.configuration import load_config

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "Separate components": ("experiment_separate.yaml", "#257de0"),
    "Uncertainty-aware policy": ("experiment_uncertainty_aware.yaml", "#ec4647"),
}


def _run_policy(filename: str, seeds: list[int]) -> list[Path]:
    """Finish individual outputs for this policy before comparing histories."""
    folders = []
    for seed in seeds:
        manager = ExperimentManager(ROOT / filename)
        manager.config["seed"] = seed
        folder = manager.run(run_id=f"seed_{seed}", reuse=True)
        print(folder, flush=True)
        folders.append(folder)
    return folders


def _series(folder: Path) -> dict[str, torch.Tensor]:
    """Load stored metrics and derive transition errors from the exact model."""
    history = torch.load(folder / "history.pt", weights_only=True)
    config = load_config(folder / "config.yaml")
    env_config = dict(config["environment"])
    env_config.pop("name")
    env = FrozenLakeEnv(**env_config)
    try:
        truth = frozen_lake_transitions(env)
        state, action, _ = config["uncertainty"]["transition"]
        posterior = history["alpha"][:, state, action]
        estimate = posterior / posterior.sum(dim=-1, keepdim=True)
        target = truth[state, action].to(estimate)
        return {
            "frames": history["frames"],
            "success_rate": history["success_rate"],
            "mean_return": history["mean_return"],
            "mean_episode_length": history["mean_episode_length"],
            "visits": (posterior - config["uncertainty"]["prior"]).sum(-1),
            "epistemic": entropy_decomposition(posterior)["epistemic"],
            "transition_tv": total_variation_distance(estimate, target),
            "transition_kl": kl_divergence(target, estimate),
        }
    finally:
        env.close()


def _save_curve(
    output: Path,
    name: str,
    values: dict[str, torch.Tensor],
    frames: torch.Tensor,
    ylabel: str,
) -> None:
    """Save one mean curve with a bootstrap band across independent seeds."""
    axis = None
    for label, color in ((label, EXPERIMENTS[label][1]) for label in values):
        axis = plot_learning_curve(
            frames,
            values[label],
            ax=axis,
            color=color,
            label=label,
            ylabel=ylabel,
        )
    axis.figure.savefig(output / f"{name}.png", dpi=160)
    plt.close(axis.figure)


def compare(runs: dict[str, list[Path]], output: Path) -> Path:
    """Create comparison CSV, curves and a final performance summary."""
    data = {label: [_series(folder) for folder in folders] for label, folders in runs.items()}
    frames = next(iter(data.values()))[0]["frames"]
    metrics = (
        "success_rate",
        "mean_return",
        "mean_episode_length",
        "visits",
        "epistemic",
        "transition_tv",
        "transition_kl",
    )

    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, runs_data in data.items():
        for seed_index, run_data in enumerate(runs_data):
            config = load_config(runs[label][seed_index] / "config.yaml")
            for index, frame in enumerate(run_data["frames"].tolist()):
                rows.append({
                    "policy": label,
                    "seed": config["seed"],
                    "frames": frame,
                    **{metric: run_data[metric][index].item() for metric in metrics},
                    "run": relpath(runs[label][seed_index], ROOT),
                })
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    for metric, title in (
        ("success_rate", "Greedy success rate"),
        ("mean_return", "Mean return"),
        ("mean_episode_length", "Mean episode length"),
        ("visits", "Visits of selected state-action pair"),
        ("epistemic", "Epistemic uncertainty"),
        ("transition_tv", "Total variation error"),
        ("transition_kl", "KL error"),
    ):
        curves = {
            label: torch.stack([run[metric] for run in runs_data])
            for label, runs_data in data.items()
        }
        _save_curve(output, metric, curves, frames, title)

    final_rows = []
    for label, runs_data in data.items():
        for seed_index, run_data in enumerate(runs_data):
            config = load_config(runs[label][seed_index] / "config.yaml")
            final_rows.append({
                "policy": label,
                "seed": config["seed"],
                **{metric: run_data[metric][-1].item() for metric in metrics},
            })
    with (output / "final_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=final_rows[0].keys())
        writer.writeheader()
        writer.writerows(final_rows)

    labels = list(data)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].boxplot(
        [[row["success_rate"] for row in final_rows if row["policy"] == label] for label in labels],
        tick_labels=labels,
    )
    for axis in axes:
        axis.xaxis.set_minor_locator(NullLocator())  # One box per policy.
    axes[0].set_ylabel("Final greedy success rate")
    axes[0].tick_params(axis="x", rotation=15)
    axes[1].boxplot(
        [[row["transition_tv"] for row in final_rows if row["policy"] == label] for label in labels],
        tick_labels=labels,
    )
    axes[1].set_ylabel("Final transition TV error")
    axes[1].tick_params(axis="x", rotation=15)
    figure.savefig(output / "final_performance.png", dpi=160)
    plt.close(figure)
    return output


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 197, 623, 158, 24, 740])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= seed < 2**63 for seed in args.seeds):
        parser.error("Use distinct non-negative 63-bit seeds.")

    runs = {
        label: _run_policy(filename, args.seeds)
        for label, (filename, _) in EXPERIMENTS.items()
    }   
    output = ROOT / "runs" / "comparison" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(compare(runs, output))


if __name__ == "__main__":
    main()
