"""Compare saved FrozenLake runs across and within approaches without training."""

import csv
import shutil
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations, cycle
from math import ceil
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch
import yaml
from matplotlib import pyplot as plt
from matplotlib.ticker import LogLocator, NullLocator

from uqrl.evaluation.visualization import (
    COMPARISON_COLORS, POLICY_COLORS,
    plot_coverage_error, plot_epsilon_averaged, plot_learning_curve,
    plot_paired_differences, plot_success_differences,
)
from uqrl.experiments.plan import load_plan
from uqrl.experiments.results import (
    CONFIG, METRICS, PER_CONFIG, config_id, latest_execution, reindex,
)
from uqrl.utils.configuration import LOG_SCALE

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
GRID = ("mean_return", "success_rate", "transition_tv", "transition_kl")
# A bonus configuration is compared with the epsilon-greedy run that shares these.
MATCH = ("learning_rate", "epsilon", "gamma")
GREEDY = r"$\varepsilon$-greedy"
MINUS = "$-$"
APPROACHES = {"epsilon_greedy": GREEDY, "uncertainty_aware": "Uncertainty-aware"}
# Configurations that differ only in epsilon share these and are averaged together.
SETTING = ("approach", "bonus", "beta", "gamma", "prior", "uq_enabled", "transition")


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _label(row):
    name = GREEDY if row["approach"] == "epsilon_greedy" else row["bonus"].capitalize()
    beta = f" b={row['beta']}" if row["beta"] else ""
    return (f"{name} lr={row['learning_rate']} eps={row['epsilon']}{beta} "
            f"[{row['config_id'][:6]}]")


def _variant(row, *, pure=False):
    """Name the policy setting apart from learning rate and epsilon.

    A pure policy has epsilon 0: a bonus alone drives its exploration.
    """
    if row["approach"] == "epsilon_greedy":
        name = "Greedy" if pure else GREEDY
    else:
        name = f"Pure-{row['bonus']}" if pure else row["bonus"].capitalize()
    return f"{name} b={row['beta']}" if row["beta"] else name


def _baselines(summary):
    """Map each bonus configuration to its only epsilon-greedy match, if one exists."""
    greedy = defaultdict(list)
    for row in summary:
        if row["approach"] == "epsilon_greedy":
            greedy[tuple(row[k] for k in MATCH)].append(row["config_id"])
    matches = {}
    for row in summary:
        candidates = greedy[tuple(row[k] for k in MATCH)]
        if row["approach"] != "epsilon_greedy" and len(candidates) == 1:
            matches[row["config_id"]] = candidates[0]
    return matches


def _shared(*runs):
    """Seeds available in every configuration, so differences stay paired."""
    return sorted(set.intersection(*(set(seeds) for seeds in runs)))


def _setting(row):
    return row["setting"]


def _explores(row):
    """Epsilon 0 means no random exploration: only the bonus drives exploration."""
    return row["epsilon"] == "mean" or float(row["epsilon"]) > 0


def _policy_family(row):
    if row["approach"] == "epsilon_greedy" and _explores(row):
        return "standard"
    if row["bonus"] == "epistemic":
        return "hybrid" if _explores(row) else "pure"
    return None


def _curve_colors(rows):
    """Reserve each family's colour for its first curve, then distinguish variants."""
    colors = {}
    for row in rows:
        family = _policy_family(row)
        if family and POLICY_COLORS[family] not in colors.values():
            colors[row["config_id"]] = POLICY_COLORS[family]
    remaining = [color for color in COMPARISON_COLORS if color not in colors.values()]
    palette = cycle(remaining + list(colors.values()))
    for row in rows:
        key = row["config_id"]
        if key not in colors:
            colors[key] = next(palette)
    return colors


def _average_epsilon(groups):
    """Average each policy setting over epsilon, checkpoint by checkpoint within each seed.

    Only seeds shared by all of a setting's epsilon values are kept. Epsilon 0 is not
    averaged with the others: it is a setting of its own, a policy without random
    exploration. A setting is matched with the epsilon-greedy setting that has the same
    gamma and epsilon values. A setting at epsilon 0 without such a match is compared
    with the epsilon-greedy setting averaged over its nonzero epsilon values. The
    difference at a shared seed is then the mean of the matched differences.
    """
    settings = defaultdict(list)
    for key, runs in groups.items():
        row = next(iter(runs.values()))[0]
        settings[(*(row[k] for k in SETTING), _explores(row))].append(key)
    varying = [k for k in ("gamma", "prior", "uq_enabled")
               if len({setting[SETTING.index(k)] for setting in settings}) > 1]
    averaged, info = {}, {}
    for setting, keys in settings.items():
        seeds = _shared(*(groups[key] for key in keys))
        if not seeds:
            continue
        first = groups[keys[0]][seeds[0]][0]
        name = " ".join([_variant(first, pure=not setting[-1]),
                         *(f"{k}={first[k]}" for k in varying)])
        epsilon = "mean" if setting[-1] else first["epsilon"]
        runs = {}
        for seed in seeds:
            runs[seed] = []
            for checkpoint in zip(*(groups[key][seed] for key in keys)):
                row = {**checkpoint[0], "config_id": name, "setting": name, "epsilon": epsilon}
                for metric in METRICS[2:]:
                    values = [r[metric] for r in checkpoint]
                    # Keep text like results.csv, so a zero still counts as present.
                    row[metric] = str(mean(map(float, values))) if all(values) else ""
                runs[seed].append(row)
        averaged[name] = runs
        info[name] = setting, {groups[key][seeds[0]][0]["epsilon"] for key in keys}
    gamma = SETTING.index("gamma")
    greedy = [name for name, (setting, _) in info.items() if setting[0] == "epsilon_greedy"]
    matches = {}
    for name, (setting, epsilons) in info.items():
        if setting[0] == "epsilon_greedy":
            continue
        same = [g for g in greedy if info[g][0][gamma] == setting[gamma]]
        candidates = [g for g in same if info[g][1] == epsilons]
        if not candidates and not setting[-1]:
            candidates = [g for g in same if info[g][0][-1]]
        if len(candidates) == 1:
            matches[name] = candidates[0]
    return averaged, matches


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


def _top_plots(output, groups, frames, summary, *, approach=None, log_scale=()):
    """Use one ranking for every curve and box plot in this scope."""
    top = sorted(summary, key=lambda row: (-row["success_rate_mean"], row["config_id"]))[:6]
    selected = {row["config_id"]: groups[row["config_id"]] for row in top}
    title = f"Top {len(top)} by mean final success rate"
    if approach:
        title = f"{APPROACHES.get(approach, approach)} | {title}"
    output.mkdir(parents=True, exist_ok=True)
    _write(output / "top_6.csv", top)
    _plots(output, selected, frames, title=title, log_scale=log_scale)


def _plots(output, groups, frames, *, title, label=_label, log_scale=()):
    output.mkdir(parents=True, exist_ok=True)
    metadata = [next(iter(runs.values()))[0] for runs in groups.values()]
    labels = {row["config_id"]: f"{label(row)} n={len(groups[row['config_id']])}"
              for row in metadata}
    metrics = [key for key in CURVES if all(row[key] for row in metadata)]
    if len({row["transition"] for row in metadata}) > 1:
        metrics = list(PERFORMANCE)
    colors = _curve_colors(metadata)
    for metric in metrics:
        figure, axis = plt.subplots(figsize=(11, max(4.5, len(groups) * 0.3)), layout="constrained")
        lines = []
        for key, runs in groups.items():
            values = torch.tensor([[float(row[metric]) for row in run] for run in runs.values()])
            plot_learning_curve(
                frames, values, ax=axis, color=colors[key], label=labels[key],
                ylabel=CURVES[metric],
            )
            lines.append(axis.lines[-1])
        axis.set_title(title, loc="left")
        if metric in log_scale:
            axis.set_yscale("log")
        axis.legend(lines, list(labels.values()), loc="center left",
                    bbox_to_anchor=(1, 0.5), fontsize=8)
        figure.savefig(output / f"{metric}.png", dpi=160)
        plt.close(figure)

    _final_plot(output, groups, labels, metrics, title, log_scale)


def _final_plot(output, groups, labels, metrics, title, log_scale=()):
    final_metrics = ["success_rate"]
    if "transition_tv" in metrics:
        final_metrics.append("transition_tv")
    figure, axes = plt.subplots(
        1, len(final_metrics), squeeze=False, sharey=True,
        figsize=(11, max(3, len(labels) * 0.43)), layout="constrained",
    )
    figure.suptitle(f"Final performance | {title}")
    for axis, key in zip(axes[0], final_metrics):
        values = [[float(run[-1][key]) for run in runs.values()] for runs in groups.values()]
        # Both panels share the y-axis. Register each configuration label once.
        axis.boxplot(values, tick_labels=list(labels.values()), orientation="horizontal",
                     manage_ticks=axis is axes[0, 0])
        axis.yaxis.set_minor_locator(NullLocator())
        axis.set_xlabel(CURVES[key])
        if key in log_scale:
            axis.set_xscale("log")
            # Label only 2 and 5 within a decade, so the wide labels do not overlap.
            axis.xaxis.set_minor_locator(LogLocator(subs=(2, 5)))
    axes[0, 0].invert_yaxis()
    figure.savefig(output / "final_performance.png", dpi=160)
    plt.close(figure)


def _difference_plot(output, groups, baselines, title, label=None):
    """Final paired differences between each bonus and its epsilon-greedy match."""
    if label is None:
        def label(row):
            return f"{_variant(row)} [{row['config_id'][:6]}]"

    pairs = {key: baselines[key] for key in groups if baselines.get(key) in groups}
    pairs = {key: base for key, base in pairs.items() if _shared(groups[key], groups[base])}
    if not pairs:
        return
    output.mkdir(parents=True, exist_ok=True)
    metadata = {key: next(iter(runs.values()))[0] for key, runs in groups.items()}
    metrics = ["success_rate"]
    if all(row["transition_tv"] for row in metadata.values()) and len(
            {row["transition"] for row in metadata.values()}) == 1:
        metrics.append("transition_tv")
    labels = []
    for key, base in pairs.items():
        n = len(_shared(groups[key], groups[base]))
        labels.append(f"{label(metadata[key])} {MINUS} {label(metadata[base])} n={n}")
    figure, axes = plt.subplots(
        1, len(metrics), squeeze=False, sharey=True,
        figsize=(11, max(3, len(labels) * 0.55)), layout="constrained",
    )
    figure.suptitle(f"Final difference from {GREEDY} | {title}")
    for axis, metric in zip(axes[0], metrics):
        values = [[float(groups[key][seed][-1][metric]) - float(groups[base][seed][-1][metric])
                   for seed in _shared(groups[key], groups[base])]
                  for key, base in pairs.items()]
        axis.boxplot(values, tick_labels=labels, orientation="horizontal",
                     manage_ticks=axis is axes[0, 0])
        axis.axvline(0, color="black", lw=1)
        axis.yaxis.set_minor_locator(NullLocator())
        axis.set_xlabel(f"{CURVES[metric]} difference")
    axes[0, 0].invert_yaxis()
    figure.savefig(output / "final_difference.png", dpi=160)
    plt.close(figure)


def _lr_grid(output, averaged, frames, log_scale=()):
    """One panel per learning rate, with each setting averaged over epsilon."""
    lrs = sorted(averaged)
    rows = [next(iter(runs.values()))[0]
            for groups in averaged.values() for runs in groups.values()]
    metrics = [key for key in GRID if all(row[key] for row in rows)]
    if len({row["transition"] for row in rows}) > 1:
        metrics = [key for key in metrics if key in PERFORMANCE]
    colors = _curve_colors(rows)
    ncols = min(3, len(lrs))
    nrows = ceil(len(lrs) / ncols)
    output.mkdir(parents=True, exist_ok=True)
    for metric in metrics:
        figure, axes = plt.subplots(nrows, ncols, squeeze=False, sharey=True,
                                    figsize=(4.6 * ncols, 3.4 * nrows + 0.5), layout="constrained")
        figure.suptitle(f"{CURVES[metric]} | Mean over nonzero epsilon values, "
                         "paired by seed")
        handles = {}
        for index, (axis, lr) in enumerate(zip(axes.flat, lrs)):
            counts = set()
            for name, runs in averaged[lr].items():
                values = torch.tensor([[float(row[metric]) for row in run]
                                       for run in runs.values()])
                plot_learning_curve(frames, values, ax=axis, color=colors[name], label=name,
                                    ylabel=CURVES[metric])
                handles.setdefault(name, axis.lines[-1])
                counts.add(len(runs))
            if not counts:
                continue
            axis.get_legend().remove()
            if metric in log_scale:
                axis.set_yscale("log")
            n = "-".join(str(c) for c in sorted({min(counts), max(counts)}))
            axis.set_title(f"Learning rate {lr} | n={n}", loc="left")
            if index % ncols:
                axis.set_ylabel("")
            if index + ncols < len(lrs):
                axis.set_xlabel("")
        spare = axes.flat[len(lrs):]
        for axis in spare:
            axis.axis("off")
        legend = dict(handles=list(handles.values()), labels=list(handles))
        if len(spare):
            spare[0].legend(**legend, loc="center")
        else:
            figure.legend(**legend, loc="outside right center")
        figure.savefig(output / f"{metric}.png", dpi=160)
        plt.close(figure)


def _save_overview(output, name, figure):
    figure.savefig(output / f"{name}.png", dpi=160)
    plt.close(figure)


def _epistemic_overview(output, groups, averaged, frames, log_scale):
    """Pool runs for the curves, but use matched final observations for the grid."""
    families = defaultdict(list)
    for runs in groups.values():
        row = next(iter(runs.values()))[0]
        if family := _policy_family(row):
            families[family].extend(runs.values())
    if "standard" not in families or len(families) < 2:
        return
    metrics = ("pairs_100", "mean_transition_tv")
    if any(not r[k] for runs in families.values() for run in runs for r in run for k in metrics):
        return  # Older tables and runs without a posterior lack map-wide metrics.
    lake = families["standard"][0][0]["map"]
    pairs = 4 * sum(tile in "SF" for tile in lake)
    curves = {
        name: [torch.tensor([[float(r[k]) for r in run] for run in runs],
                            dtype=torch.float64).mean(0) for k in metrics]
        for name, runs in families.items()
    }
    _save_overview(output, "coverage_error", plot_coverage_error(
        frames, curves, pairs=pairs, log_tv="transition_tv" in log_scale))

    cells = defaultdict(list)
    for lr, (subset, matches) in averaged.items():
        for name, base in matches.items():
            row = next(iter(subset[name].values()))[0]
            if row["bonus"] != "epistemic" or not _explores(row):
                continue
            for seed in _shared(subset[name], subset[base]):
                hybrid, greedy = subset[name][seed][-1], subset[base][seed][-1]
                cells[lr, float(row["beta"])].append((
                    100 * (float(hybrid["success_rate"]) - float(greedy["success_rate"])),
                    float(hybrid["pairs_100"]) - float(greedy["pairs_100"]),
                    float(greedy["mean_transition_tv"]) - float(hybrid["mean_transition_tv"]),
                ))
    if cells:
        gains = {key: tuple(map(mean, zip(*rows))) for key, rows in cells.items()}
        _save_overview(output, "epsilon_averaged", plot_epsilon_averaged(gains, pairs=pairs))


def _bonus_effects(output, groups, summary, baselines, averaged, frames):
    """Seed-paired success difference of each bonus against epsilon-greedy, by learning rate.

    With exploration, each seed's difference averages every matched (epsilon, beta)
    pair. At epsilon 0 there is no epsilon-greedy run with the same epsilon, so the
    baseline is epsilon-greedy averaged over epsilon and the difference averages beta.
    The pooled row averages each seed over learning rates.
    """
    metadata = {row["config_id"]: row for row in summary}
    bonuses = defaultdict(lambda: defaultdict(list))
    for key, base in baselines.items():
        row = metadata[key]
        if not _explores(row):
            continue
        bonuses[row["bonus"], True][float(row["learning_rate"])].append(
            (groups[key], groups[base]))
    for lr, (subset, matches) in averaged.items():
        for name, base in matches.items():
            row = next(iter(subset[name].values()))[0]
            if not _explores(row):
                bonuses[row["bonus"], False][lr].append((subset[name], subset[base]))
    total = int(frames[-1])
    panels = {
        "Mean over the learning curve": lambda run: mean(float(r["success_rate"]) for r in run),
        f"Final checkpoint ({total:,} frames)": lambda run: float(run[-1]["success_rate"]),
    }
    epistemic = {}
    for (bonus, explores), by_lr in bonuses.items():
        tables = []
        for score in panels.values():
            seeds = {}
            for lr in sorted(by_lr):
                shared = _shared(*(runs for pair in by_lr[lr] for runs in pair))
                if shared:
                    seeds[lr] = {s: mean(score(a[s]) - score(b[s]) for a, b in by_lr[lr])
                                 for s in shared}
            rows = {str(lr): torch.tensor(list(d.values())) for lr, d in seeds.items()}
            common = _shared(*seeds.values()) if len(seeds) > 1 else []
            if common:
                rows["All"] = torch.tensor([mean(d[s] for d in seeds.values()) for s in common])
            tables.append(rows)
        if not tables[0]:
            continue
        family = "hybrid" if explores else "pure"
        if bonus == "epistemic":
            epistemic[family] = tables
        figure, axes = plt.subplots(1, 2, sharex=True, sharey=True, layout="constrained",
                                    figsize=(11, 1.6 + 0.7 * len(tables[0])))
        name = bonus.capitalize() if explores else f"Pure-{bonus}"
        if explores:
            suptitle = (f"{name} bonus vs {GREEDY} | Same learning rate and epsilon, "
                        "averaged over epsilon and b")
            filename = f"{bonus}_vs_epsilon_greedy.png"
        else:
            suptitle = (f"{name} vs {GREEDY} | Same learning rate, {GREEDY} averaged "
                        "over epsilon, bonus averaged over b")
            filename = f"pure_{bonus}_vs_epsilon_greedy.png"
        figure.suptitle(suptitle)
        for axis, title, rows in zip(axes, panels, tables):
            plot_paired_differences(
                rows, ax=axis, pooled="All" if "All" in rows else None, ylabel="Learning rate",
                color=POLICY_COLORS[family] if bonus == "epistemic" else COMPARISON_COLORS[0],
                xlabel=f"Success rate difference ({name} {MINUS} {GREEDY})",
            )
            axis.set_title(title, loc="left")
            axis.get_legend().remove()
        axes[1].set_ylabel("")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncols=2)
        figure.savefig(output / filename, dpi=160)
        plt.close(figure)
    if len(epistemic) == 2:
        _save_overview(output, "success_differences", plot_success_differences(
            epistemic, evaluations=len(frames), steps=total))


def _report(output, rows, log_scale=()):
    rows.sort(key=lambda r: (
        r["approach"], float(r["learning_rate"]), float(r["epsilon"]),
        r["bonus"], float(r["beta"] or 0), r["config_id"], int(r["seed"]), int(r["frames"]),
    ))
    total = int(rows[0]["total_frames"])
    expected = [*range(0, total, int(rows[0]["every_frames"])), total]
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["config_id"]][int(row["seed"])].append(row)
    for runs in groups.values():
        for run in runs.values():
            if [int(row["frames"]) for row in run] != expected:
                raise ValueError(f"Missing or duplicate checkpoints for {run[0]['run']}")
    output.mkdir(parents=True)
    final = {key: {s: run[-1] for s, run in runs.items()} for key, runs in groups.items()}
    _write(output / "metrics.csv", rows)
    _write(output / "final_metrics.csv", [r for runs in final.values() for r in runs.values()])
    summary = _summary(final)
    _write(output / "summary.csv", summary)
    if len(groups) > 1:
        _write(output / "pairwise.csv", _pairs(final))
    frames = torch.tensor(expected)
    _top_plots(output, groups, frames, summary, log_scale=log_scale)
    baselines = _baselines(summary)

    approaches = defaultdict(list)
    by_lr = defaultdict(dict)
    by_eps = defaultdict(dict)
    by_pair = defaultdict(dict)
    for row in summary:
        key = row["config_id"]
        lr, eps = float(row["learning_rate"]), float(row["epsilon"])
        approaches[row["approach"]].append(row)
        by_lr[lr][key] = groups[key]
        by_eps[eps][key] = groups[key]
        by_pair[lr, eps][key] = groups[key]

    for approach, subset in approaches.items():
        if 1 < len(subset) < len(groups):
            _top_plots(output / approach, groups, frames, subset, approach=approach,
                       log_scale=log_scale)
    for (lr, eps), subset in by_pair.items():
        title = f"Learning rate {lr} | Epsilon {eps}"
        _plots(output / "by_lr_epsilon" / f"lr_{lr}_eps_{eps}", subset, frames, title=title,
               log_scale=log_scale)
        _difference_plot(output / "by_lr_epsilon" / f"lr_{lr}_eps_{eps}", subset, baselines, title)
    averaged = {}
    if len(by_lr) > 1 or len(by_eps) > 1:
        averaged = {lr: _average_epsilon(subset) for lr, subset in by_lr.items()}
        _epistemic_overview(output, groups, averaged, frames, log_scale)
    _bonus_effects(output, groups, summary, baselines, averaged, frames)
    if len(by_lr) > 1:
        _lr_grid(output / "by_learning_rate", {lr: a for lr, (a, _) in averaged.items()}, frames,
                 log_scale)
    # Averaging over epsilon differs from the pairs only when epsilon varies.
    if len(by_eps) > 1:
        for lr, (subset, matches) in averaged.items():
            folder = output / "by_learning_rate" / f"lr_{lr}"
            title = f"Learning rate {lr} | Mean over nonzero epsilon"
            _plots(folder, subset, frames, title=title, label=_setting, log_scale=log_scale)
            _difference_plot(folder, subset, matches, title, label=_setting)
    # Holding epsilon fixed differs from the pairs only when the learning rate varies.
    if len(by_lr) > 1:
        for eps, subset in by_eps.items():
            _plots(output / "by_epsilon" / f"eps_{eps}", subset, frames,
                   title=f"Epsilon {eps}", log_scale=log_scale)


def _saved_log_scale(root):
    """Curves the execution's saved configurations ask to draw on a log y-axis."""
    chosen = set()
    for path in (root / PER_CONFIG).glob(f"*/{CONFIG}"):
        output = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("output") or {}
        chosen.update(output.get("log_scale") or [])
    return [metric for metric in LOG_SCALE if metric in chosen]


def compare(root: Path, seeds=None, config_ids=None, *, plan=None, log_scale=None) -> Path:
    """Report on one execution in root/comparison, replacing any earlier report.

    Read results.csv for the data. Separate unlike environments and evaluation
    schedules. Without log_scale, use output.log_scale from the plan, or else from
    the configurations saved in the execution.
    """
    if log_scale is None:
        log_scale = plan[0]["output"]["log_scale"] if plan else _saved_log_scale(root)
    if unknown := set(log_scale) - set(LOG_SCALE):
        raise ValueError(f"Unknown log_scale curves: {sorted(unknown)}")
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
            for metric in ("pairs_100", "mean_transition_tv"):
                row.setdefault(metric, "")  # Portable tables written before map-wide metrics.
            key = row["config_id"], int(row["seed"])
            if row["approach"] == "separate":
                row["approach"] = "epsilon_greedy"  # Name used by older results.csv files.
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
    output = root / "comparison"
    # Build the whole report first, so a failure keeps the previous one.
    with TemporaryDirectory(dir=root, prefix=".comparison-") as temp:
        staging = Path(temp) / output.name
        for i, rows in enumerate(protocols.values(), start=1):
            _report(staging if len(protocols) == 1 else staging / f"protocol_{i}", rows,
                    log_scale)
        if output.exists():
            shutil.rmtree(output)
        staging.rename(output)
    return output


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path,
                        help="Output directory with one folder per execution, or one execution")
    parser.add_argument("--execution", help="Execution folder name (default: the most recent)")
    parser.add_argument("--config", type=Path, help="Compare only the runs in this YAML plan")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--config-ids", nargs="+")
    parser.add_argument("--log-scale", nargs="*", choices=LOG_SCALE, metavar="CURVE",
                        help="Curves with a log y-axis, overriding output.log_scale "
                             "(none: all linear)")
    parser.add_argument("--reindex", action="store_true", help="Rebuild results.csv from saved runs first")
    args = parser.parse_args()
    try:
        plan = load_plan(args.config) if args.config else None
        root = args.runs_dir
        if root is None:
            root = args.config.resolve().parent / plan[0]["output_dir"] if plan else ROOT / "runs"
        root = root / args.execution if args.execution else latest_execution(root)
        if args.reindex:
            reindex(root)
        print(compare(root, args.seeds, args.config_ids, plan=plan, log_scale=args.log_scale))
    except (ValueError, TypeError, FileNotFoundError, yaml.YAMLError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
