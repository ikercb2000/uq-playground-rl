"""Compare saved FrozenLake runs across and within approaches without training."""

import csv
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import torch
import yaml
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator

from uqrl.evaluation.visualization import plot_learning_curve
from uqrl.experiments.plan import load_plan
from uqrl.experiments.results import METRICS, config_id, reindex

ROOT = Path(__file__).resolve().parent
PROTOCOL = ("map", "is_slippery", "max_steps", "total_frames", "every_frames", "episodes")
PERFORMANCE = {
    "success_rate": "Greedy success rate",
    "mean_return": "Mean return",
    "mean_episode_length": "Mean episode length",
}
CURVES = {
    **PERFORMANCE,
    "visits": "Visits to selected state-action pair",
    "epistemic": "Epistemic uncertainty (nats)",
    "transition_tv": "Transition TV error",
    "transition_kl": "Transition KL error (nats)",
}


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _label(row):
    name = "Separate" if row["approach"] == "separate" else row["bonus"].capitalize()
    beta = f" b={row['beta']}" if row["beta"] else ""
    return (f"{name} lr={row['learning_rate']} eps={row['epsilon']}{beta} "
            f"[{row['config_id'][:6]}]")


def _summary(final):
    rows = []
    for runs in final.values():
        first = next(iter(runs.values()))
        row = {k: v for k, v in first.items() if k not in (*METRICS, "seed", "run", "name")}
        row["n_seeds"] = len(runs)
        for metric in METRICS[2:]:
            values = [float(run[metric]) for run in runs.values() if run[metric]]
            row[f"{metric}_mean"] = mean(values) if values else None
            row[f"{metric}_sd"] = stdev(values) if len(values) > 1 else None
        rows.append(row)
    return rows


def _pairs(final):
    """Use only the intersection of seeds for each pair of configurations."""
    rows = []
    for a, b in combinations(final, 2):
        left, right = final[a], final[b]
        seeds = sorted(left.keys() & right.keys())
        x, y = next(iter(left.values())), next(iter(right.values()))
        scope = x["approach"] if x["approach"] == y["approach"] else "between"
        row = dict(scope=scope, config_a=a, config_b=b, n_shared=len(seeds), seeds=seeds)
        for key in ("approach", "learning_rate", "epsilon", "bonus", "beta", "gamma", "prior"):
            row[f"{key}_a"] = x[key]
            row[f"{key}_b"] = y[key]
        for metric in CURVES:
            comparable = metric in PERFORMANCE or (
                x["transition"] == y["transition"] and x[metric] and y[metric]
            )
            difference = None
            if seeds and comparable:
                difference = mean(float(left[s][metric]) - float(right[s][metric]) for s in seeds)
            row[f"{metric}_a_minus_b"] = difference
        rows.append(row)
    return rows


def _plots(output, groups, frames):
    output.mkdir(exist_ok=True)
    metadata = [next(iter(runs.values()))[0] for runs in groups.values()]
    labels = [f"{_label(row)} n={len(groups[row['config_id']])}" for row in metadata]
    metrics = [key for key in CURVES if all(row[key] for row in metadata)]
    if len({row["transition"] for row in metadata}) > 1:
        metrics = list(PERFORMANCE)
    colors = [*plt.cm.tab20.colors[::2], *plt.cm.tab20.colors[1::2]]
    for metric in metrics:
        figure, axis = plt.subplots(figsize=(11, max(4.5, len(labels) * 0.3)), layout="constrained")
        lines = []
        for i, (label, runs) in enumerate(zip(labels, groups.values())):
            values = torch.tensor([[float(row[metric]) for row in run] for run in runs.values()])
            plot_learning_curve(
                frames, values, ax=axis, color=colors[i % len(colors)], label=label,
                ylabel=CURVES[metric],
            )
            lines.append(axis.lines[-1])
        axis.legend(lines, labels, loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
        figure.savefig(output / f"{metric}.png", dpi=160)
        plt.close(figure)

    final_metrics = ["success_rate"]
    if "transition_tv" in metrics:
        final_metrics.append("transition_tv")
    figure, axes = plt.subplots(
        1, len(final_metrics), squeeze=False, sharey=True,
        figsize=(11, max(3, len(labels) * 0.43)), layout="constrained",
    )
    for axis, key in zip(axes[0], final_metrics):
        values = [[float(run[-1][key]) for run in runs.values()] for runs in groups.values()]
        axis.boxplot(values, tick_labels=labels, orientation="horizontal")
        axis.yaxis.set_minor_locator(NullLocator())
        axis.set_xlabel(CURVES[key])
    figure.savefig(output / "final_performance.png", dpi=160)
    plt.close(figure)


def _report(output, rows):
    rows.sort(key=lambda r: (
        r["approach"], float(r["learning_rate"]), float(r["epsilon"]),
        r["config_id"], int(r["seed"]), int(r["frames"]),
    ))
    total = int(rows[0]["total_frames"])
    expected = [*range(0, total, int(rows[0]["every_frames"])), total]
    groups = defaultdict(lambda: defaultdict(list))
    approaches = defaultdict(set)
    for row in rows:
        groups[row["config_id"]][int(row["seed"])].append(row)
        approaches[row["approach"]].add(row["config_id"])
    for runs in groups.values():
        for run in runs.values():
            if [int(row["frames"]) for row in run] != expected:
                raise ValueError(f"Missing or duplicate checkpoints for {run[0]['run']}")
    output.mkdir(parents=True)
    final = {key: {s: run[-1] for s, run in runs.items()} for key, runs in groups.items()}
    _write(output / "metrics.csv", rows)
    _write(output / "final_metrics.csv", [r for runs in final.values() for r in runs.values()])
    _write(output / "summary.csv", _summary(final))
    if len(groups) > 1:
        _write(output / "pairwise.csv", _pairs(final))
    frames = torch.tensor(expected)
    _plots(output, groups, frames)
    for approach, ids in approaches.items():
        if 1 < len(ids) < len(groups):
            subset = {key: runs for key, runs in groups.items() if key in ids}
            _plots(output / approach, subset, frames)


def compare(root: Path, seeds=None, config_ids=None, *, plan=None) -> Path:
    """Read only results.csv. Separate unlike environments and evaluation schedules."""
    table = root / "results.csv"
    if not table.exists():
        raise FileNotFoundError(f"Missing {table}. Run experiments or import histories with --reindex.")
    protocols = defaultdict(list)
    requested = None
    if plan is not None:
        requested = {
            (config_id(cfg), cfg["seed"]) for cfg in plan
            if (not seeds or cfg["seed"] in seeds)
            and (not config_ids or config_id(cfg) in config_ids)
        }
    found = set()
    with table.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = row["config_id"], int(row["seed"])
            if requested is not None and key not in requested:
                continue
            if seeds and int(row["seed"]) not in seeds:
                continue
            if config_ids and row["config_id"] not in config_ids:
                continue
            found.add(key)
            protocols[tuple(row[k] for k in PROTOCOL)].append(row)
    if requested and requested - found:
        missing = requested - found
        raise ValueError(f"{len(missing)} planned runs missing from {table}. "
                         f"First missing (config_id, seed): {min(missing)}")
    if not protocols:
        raise ValueError("No matching saved results.")
    output = root / "comparison" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    for i, rows in enumerate(protocols.values(), start=1):
        _report(output if len(protocols) == 1 else output / f"protocol_{i}", rows)
    return output


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--config", type=Path, help="Compare only the runs in this YAML plan")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--config-ids", nargs="+")
    parser.add_argument("--reindex", action="store_true", help="Rebuild results.csv from saved runs first")
    args = parser.parse_args()
    try:
        plan = load_plan(args.config) if args.config else None
        root = args.runs_dir
        if root is None:
            root = args.config.resolve().parent / plan[0]["output_dir"] if plan else ROOT / "runs"
        if args.reindex:
            reindex(root)
        print(compare(root, args.seeds, args.config_ids, plan=plan))
    except (ValueError, TypeError, FileNotFoundError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
