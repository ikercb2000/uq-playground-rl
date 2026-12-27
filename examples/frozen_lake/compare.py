"""Compare FrozenLake exploration policies on the same training seeds."""

import csv
from argparse import ArgumentParser
from datetime import datetime
from os.path import relpath
from pathlib import Path

import torch
from matplotlib import pyplot as plt

from uqrl.evaluation.visualization import plot_learning_curve
from uqrl.experiments import ExperimentManager
from uqrl.utils.configuration import load_config

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "Epsilon-greedy": ("experiment.yaml", "#215daa"),
    "Visit bonus": ("experiment_count.yaml", "#c45323"),
    "Epistemic bonus": ("experiment_epistemic.yaml", "#008474"),
}


def compare(runs: dict[str, list[Path]]) -> Path:
    """Save per-seed metrics and mean greedy success at each checkpoint."""
    rows = []
    reference = None
    axis = None
    for label, folders in runs.items():
        curves = []
        settings = []
        for folder in folders:
            cfg = load_config(folder / "config.yaml")
            shared = (
                "seed",
                "environment",
                "algorithm",
                "training",
                "evaluation",
                "uncertainty",
            )
            settings.append({key: cfg[key] for key in shared})
            history = torch.load(folder / "history.pt", weights_only=True)
            frames = history["frames"]
            curves.append(history["success_rate"])
            for index, frame in enumerate(frames.tolist()):
                rows.append(
                    {
                        "policy": label,
                        "seed": cfg["seed"],
                        "frames": frame,
                        "success_rate": history["success_rate"][index].item(),
                        "mean_return": history["mean_return"][index].item(),
                        "visits": history["visits"][index].item(),
                        "run": relpath(folder, ROOT),
                    }
                )
        if reference is None:
            reference = settings
        elif settings != reference:
            raise ValueError("Use matching seeds and settings for all policies.")
        axis = plot_learning_curve(
            frames,
            torch.stack(curves).mean(0),
            ax=axis,
            label=label,
            color=EXPERIMENTS[label][1],
            ylabel="Mean greedy success rate",
        )

    output = ROOT / "runs" / "comparison" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    axis.set_ylim(0, 1)
    axis.set_title(f"FrozenLake  /  {len(reference)} training seeds", loc="left")
    axis.figure.savefig(output / "comparison.png", dpi=160)
    plt.close(axis.figure)
    return output


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    seeds = parser.parse_args().seeds
    if len(set(seeds)) != len(seeds) or not all(0 <= s < 2**63 for s in seeds):
        parser.error("Use distinct non-negative 63-bit seeds.")

    runs = {}
    for label, (filename, _) in EXPERIMENTS.items():
        manager = ExperimentManager(ROOT / filename)
        # Only the comparison needs a figure. Keep all raw training histories.
        manager.config["output"] = {"plots": False, "images": False, "gif": False}
        runs[label] = []
        for seed in seeds:
            manager.config["seed"] = seed
            folder = manager.run()
            print(label, seed, folder, flush=True)
            runs[label].append(folder)
    print(compare(runs))


if __name__ == "__main__":
    main()
