"""Integration checks from YAML through evaluation and saved artifacts."""

import csv
import importlib.util
import json
import pickle
import shutil
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.references.exact import frozen_lake_transitions
from uqrl.experiments import ExperimentManager
from uqrl.experiments.artifacts import save_rollout
from uqrl.experiments.plan import load_plan
from uqrl.experiments.progress import _checkpoints
from uqrl.experiments.results import latest_execution, reindex, run_file
from uqrl.experiments.runner import run_plan
from uqrl.experiments.terminal import SweepProgress


@pytest.fixture
def config():
    # Keep tests independent of the user's sweep, seeds and output directory.
    return {
        "name": "test", "output_dir": "runs", "seed": 42,
        "environment": {"name": "frozen_lake", "desc": ["SFG"], "max_steps": 5,
                        "is_slippery": True},
        "algorithm": {"name": "tabular_q_learning", "learning_rate": 0.5, "gamma": 0.99},
        "policy": {"name": "epsilon_greedy", "epsilon": 0.2},
        "uncertainty": {"name": "dirichlet", "enabled": True, "prior": 1.0,
                        "transition": [0, 2, 1]},
        "training": {"total_frames": 11},
        "evaluation": {"every_frames": 5, "episodes": 2},
        "output": {"plots": True, "gif": True, "images": True},
    }


def manager(tmp_path, config):
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(config))
    return ExperimentManager(path)


def test_all_artifacts_and_budget(tmp_path, config):
    experiment = manager(tmp_path, config)
    path = experiment.run()
    folder = path.parent
    assert experiment.root.parent == tmp_path / "runs"
    assert folder.parent == experiment.root / "per_config"
    assert folder.name.startswith("epsilon_greedy_lr0.5_eps0.2_")
    # One config.yaml per configuration. Only the histories and figures name a seed.
    assert sorted(p.name for p in folder.iterdir()) == [
        "config.yaml", "history-seed-42.pt", "media-seed-42", "metrics.csv", "plots-seed-42",
    ]
    shared = {key: value for key, value in config.items() if key != "seed"}
    shared["output"] = {**config["output"], "log_scale": []}  # Linear axes by default.
    assert yaml.safe_load((folder / "config.yaml").read_text()) == shared
    with (folder / "metrics.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [int(row["frames"]) for row in rows] == [0, 5, 10, 11]
    history = torch.load(path, weights_only=True)
    assert history["q_table"].shape == (4, 3, 4)
    assert (history["alpha"] - 1).sum((1, 2, 3)).tolist() == [0, 5, 10, 11]
    assert len(list((folder / "plots-seed-42").glob("*.png"))) == 7
    with Image.open(folder / "plots-seed-42" / "learning.gif") as progress:
        assert progress.n_frames >= 4
        progress.seek(progress.n_frames - 1)
        assert progress.info["duration"] == 1300
    assert not list((folder / "media-seed-42").glob("*.png"))
    with Image.open(folder / "media-seed-42" / "episode.gif") as image:
        assert image.n_frames >= 2
        image.verify()


def test_rng_isolation_and_repeated_runs(tmp_path, config):
    config["output"] = {"plots": False, "gif": False, "images": False}
    first = manager(tmp_path, config)
    rng = torch.get_rng_state()
    one = first.run()
    two = first.run()
    assert torch.equal(rng, torch.get_rng_state())
    assert one == two
    config["evaluation"].update(every_frames=3, episodes=4)
    config.pop("uncertainty")
    three = manager(tmp_path, config).run()
    assert sorted(p.name for p in three.parent.iterdir()) == [
        "config.yaml", "history-seed-42.pt", "metrics.csv",
    ]
    history = torch.load(three, weights_only=True)
    assert "alpha" not in history
    original = torch.load(one, weights_only=True)
    torch.testing.assert_close(original["q_table"][-1], history["q_table"][-1])


def test_invalid_config_fails_before_training(tmp_path, config):
    config["evaluation"]["every_frames"] = 0
    with pytest.raises(ValueError, match="every_frames"):
        manager(tmp_path, config)
    assert not (tmp_path / "runs").exists()


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def test_map_wide_metrics_include_unvisited_pairs_and_exclude_terminals(tmp_path, config):
    from uqrl.experiments.results import _rows

    config["environment"]["is_slippery"] = False
    config["uncertainty"]["prior"] = 2.0
    config["training"]["total_frames"] = 100
    config["evaluation"]["every_frames"] = 99
    frames = torch.tensor([0, 99, 100])
    alpha = torch.full((3, 3, 4, 3), 2.0, dtype=torch.float64)
    alpha[:, 0, 0, 0] += frames  # Left at the start stays in place.
    history = dict(alpha=alpha, frames=frames, probability=torch.zeros(3, dtype=torch.float64))
    rows = list(_rows(tmp_path, tmp_path / "run.pt", config, history))
    assert [r["pairs_100"] for r in rows] == [0, 0, 1]
    assert rows[-1]["mean_transition_tv"] == pytest.approx((7 * 2 / 3 + 4 / 106) / 8)
    assert rows[-1]["transition_tv"] == pytest.approx(2 / 3)


def test_parallel_cli_matches_serial_and_reuses_history(tmp_path, config, monkeypatch, capsys):
    from uqrl.experiments.__main__ import main

    config["seed"] = [42, 43]
    config["policy"] = [config["policy"], {"name": "optimistic", "beta": 1, "epsilon": 0.1}]
    config["output"]["gif"] = False
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(config))
    runs = ExperimentManager.plan(path)
    cached = runs[0].run()
    timestamp = cached.stat().st_mtime_ns
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr("sys.argv", ["run", str(path), "--workers", "2"])
    main()
    output = capsys.readouterr().out
    assert "[4/4]" in output and "2/2 configs" in output
    assert output.count("2/2 seeds") == 2
    assert "Done  #1 epsilon_greedy" in output and "Done  #2 count" in output
    assert cached.stat().st_mtime_ns == timestamp
    root = latest_execution(tmp_path / "runs")
    assert root != runs[0].root
    # The new execution shares the earlier history instead of retraining it.
    linked = root / cached.relative_to(runs[0].root)
    assert linked.stat().st_ino == cached.stat().st_ino
    parallel = read_csv(root / "results.csv")
    assert len(parallel) == 16
    assert len({(r["config_id"], r["seed"], r["frames"]) for r in parallel}) == 16

    for run in runs:
        run.config["output_dir"] = "serial"
        run.config["output"]["plots"] = False
    for path in list(run_plan(runs)):
        matching = root / path.relative_to(runs[0].root)
        seed = path.stem.removeprefix("history-seed-")
        assert not (matching.parent / f"media-seed-{seed}").exists()
        assert (matching.parent / f"plots-seed-{seed}" / "learning.png").is_file()
        assert (matching.parent / "metrics.csv").read_bytes() == (path.parent / "metrics.csv").read_bytes()
        torch.testing.assert_close(
            torch.load(matching, weights_only=True),
            torch.load(path, weights_only=True),
            rtol=0, atol=0,
        )

    def key(row):
        return row["config_id"], row["seed"], row["frames"]

    serial = read_csv(runs[0].root / "results.csv")
    assert sorted(parallel, key=key) == sorted(serial, key=key)


def test_mean_plots_and_shared_metrics(tmp_path, config, monkeypatch):
    config["output"] = {"plots": "mean", "gif": False}
    path = manager(tmp_path, config).path
    plan = ExperimentManager.plan(path, seeds=[42, 43])
    paths = list(run_plan(plan, workers=2))
    directory = paths[0].parent
    charts = directory / "mean_plots"
    assert len(list(charts.glob("*.png"))) == 7
    assert set(json.loads((charts / "seeds.json").read_text())) == {"42", "43"}
    # Mean mode renders no per-seed folders at all.
    assert sorted(p.name for p in directory.iterdir() if not p.name.startswith(".")) == [
        "config.yaml", "history-seed-42.pt", "history-seed-43.pt", "mean_plots", "metrics.csv",
    ]
    metrics = read_csv(directory / "metrics.csv")
    assert [(r["seed"], r["frames"]) for r in metrics] == [
        (s, f) for s in ("42", "43") for f in ("0", "5", "10", "11")
    ]
    root = plan[0].root
    assert directory.parent == root / "per_config"
    assert not list(root.rglob("*.lock"))
    before = read_csv(root / "results.csv")
    (directory / "metrics.csv").unlink()
    reindex(root)
    assert read_csv(directory / "metrics.csv") == metrics
    assert sorted(read_csv(root / "results.csv"), key=str) == sorted(before, key=str)
    monkeypatch.setattr(ExperimentManager, "_run", lambda *a: pytest.fail("Retrained"))
    stamp = (charts / "learning.png").stat().st_mtime_ns
    list(run_plan(plan))
    assert (charts / "learning.png").stat().st_mtime_ns == stamp
    list(run_plan(plan[:1]))
    assert set(json.loads((charts / "seeds.json").read_text())) == {"42"}
    plan[0].config["output"]["plots"] = "per_seed"
    assert (directory / "plots-seed-42" / "learning.png").is_file() is False
    assert plan[0].run() == directory / "history-seed-42.pt"
    assert (directory / "plots-seed-42" / "learning.png").is_file()
    assert read_csv(directory / "metrics.csv") == metrics
    assert not list(root.rglob("*.lock"))


def test_live_progress_interleaved_and_throttled(tmp_path, config, monkeypatch, capsys):
    from uqrl.experiments import terminal

    now = 0.0
    monkeypatch.setattr(terminal, "monotonic", lambda: now)
    monkeypatch.setenv("COLUMNS", "120")
    path = manager(tmp_path, config).path
    runs = ExperimentManager.plan(path, seeds=[42, 43], epsilons=[0.1, 0.2])
    display = SweepProgress(runs)
    display.live = True
    display.start(0)
    display.start(1)
    display.start(2)
    display.checkpoint(0, 11)
    first = capsys.readouterr().out
    assert "50%" in first and "0/2 seeds" in first
    assert "eps=0.1" in first and "eps=0.2" in first
    assert "ETA --:--:--" in first
    now = 0.5
    display.checkpoint(2, 5)
    assert capsys.readouterr().out == ""
    now = 10
    display.finish(2, tmp_path)
    display.refresh()
    output = capsys.readouterr().out
    assert "1/2 seeds" in output and "ETA 00:00:30" in output
    assert "[1/4]" in output and "0/2 configs" in output
    display.close()
    assert "100%" not in capsys.readouterr().out


def test_serial_progress_and_plain_output(tmp_path, config, monkeypatch, capsys):
    from uqrl.experiments.__main__ import main

    config["output"].update(plots=False, images=False, gif=False)
    path = manager(tmp_path, config).path
    args = ["run", str(path)]
    monkeypatch.setattr("sys.argv", args)
    main()
    output = capsys.readouterr().out
    assert "1/1 seeds" in output and "ETA 00:00:00" in output
    assert "\x1b" not in output
    monkeypatch.setattr("sys.argv", [*args, "--no-progress"])
    main()
    plain = capsys.readouterr().out
    assert "[1/1]" in plain and "ETA" not in plain


def test_parallel_worker_error_identifies_run(tmp_path, config):
    config["output"].update(plots=False, images=False, gif=False)
    path = manager(tmp_path, config).path
    runs = ExperimentManager.plan(path, seeds=[42, 43])
    root = runs[0].root
    corrupt = run_file(root, runs[0].config)
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b"not a history")
    with pytest.raises(pickle.UnpicklingError) as error:
        list(run_plan(runs, workers=2))
    assert "seed 42" in error.value.__notes__[-1]
    assert {row["seed"] for row in read_csv(root / "results.csv")} == {"43"}


def test_workers_flag_validation_and_preview(tmp_path, config, monkeypatch):
    from uqrl.experiments.__main__ import main

    path = manager(tmp_path, config).path
    args = ["run", str(path), "--dry-run", "--seeds", "42", "43", "--workers"]
    monkeypatch.setattr("sys.argv", [*args, "0"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    monkeypatch.setattr("sys.argv", [*args, "2"])
    main()
    assert not (tmp_path / "runs").exists()


def comparison_module():
    path = Path(__file__).parents[2] / "examples" / "frozen_lake" / "compare.py"
    spec = importlib.util.spec_from_file_location("frozen_lake_compare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_yaml_plan_expansion(tmp_path, config):
    config["seed"] = [42, 43, 42]
    env = config["environment"]
    config["environment"] = [env, {**env, "is_slippery": False}]
    algo = config["algorithm"]
    config["algorithm"] = [
        {**algo, "learning_rate": [0.1, 0.2]},
        {**algo, "gamma": 0.9},
    ]
    config["policy"] = [
        config["policy"],
        {"name": "optimistic", "beta": [1, 2], "epsilon": [0.0, 0.1]},
    ]
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(config))
    runs = ExperimentManager.plan(path)
    assert len(runs) == 2 * 2 * 3 * (1 + 2 * 2)
    assert all(r.config["environment"]["desc"] == ["SFG"] for r in runs)
    assert all(r.config["uncertainty"]["transition"] == [0, 2, 1] for r in runs)
    runs[0].config["policy"]["epsilon"] = 1
    assert runs[1].config["policy"]["epsilon"] == 0.2
    with pytest.raises(ValueError, match="ExperimentManager.plan"):
        ExperimentManager(path)
    assert not (tmp_path / "runs").exists()


def test_yaml_variants_comparison_and_reuse(tmp_path, config, monkeypatch, capsys):
    compare = comparison_module()
    from uqrl.experiments.__main__ import main

    config["output"] = {"plots": False, "gif": False, "images": False}
    config["variants"] = [
        {"seed": [42, 43], "uncertainty": {"enabled": False}},
        {"seed": [42, 44], "policy": {"name": "optimistic", "beta": 1}},
    ]
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    base = tmp_path / "runs"
    monkeypatch.setattr("sys.argv", ["run", str(path), "--dry-run"])
    main()
    assert "2 configurations, 4 runs" in capsys.readouterr().out
    assert not base.exists()
    monkeypatch.setattr("sys.argv", ["run", str(path)])
    main()
    root = latest_execution(base)
    rows = read_csv(root / "results.csv")
    assert len(rows) == 16
    assert all(row["transition_tv"] == "" for row in rows if row["approach"] == "epsilon_greedy")
    monkeypatch.setattr(ExperimentManager, "_run", lambda *a: pytest.fail("Retrained"))
    main()
    assert latest_execution(base) != root
    root = latest_execution(base)

    def key(row):
        return row["config_id"], row["seed"], row["frames"]

    assert sorted(read_csv(root / "results.csv"), key=key) == sorted(rows, key=key)
    monkeypatch.setattr(compare, "_plots", lambda *a, **kw: None)
    config["variants"][0]["seed"] = 43
    config["variants"][1]["seed"] = 42
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr("sys.argv", ["compare", "--config", str(path)])
    compare.main()
    report = root / "comparison"
    assert len(read_csv(report / "final_metrics.csv")) == 2
    assert read_csv(report / "pairwise.csv")[0]["n_shared"] == "0"
    with pytest.raises(ValueError, match="missing"):
        compare.compare(root, plan=load_plan(path, seeds=[123]))


@pytest.mark.parametrize("invalid", [
    {"policy": []},
    {"output": {"plots": "invalid"}},
    {"algorithm": {"name": "unknown", "learning_rate": 0.1, "gamma": 1}},
    {"policy": {"name": "optimistic", "beta": 1}, "uncertainty": {"enabled": False}},
    {"environment": {"name": "frozen_lake", "desc": ["SFG", "F"], "max_steps": 5,
                     "is_slippery": False}},
])
def test_validate_entire_plan_before_training(tmp_path, config, invalid, monkeypatch):
    from uqrl.experiments.__main__ import main

    config["variants"] = [{}, invalid]
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr("sys.argv", ["run", str(path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not (tmp_path / "runs").exists()


def test_log_scale_curves(tmp_path, config, monkeypatch):
    from uqrl.utils.configuration import validate_config

    config["output"]["log_scale"] = ["transition_tv", "unknown"]
    with pytest.raises(ValueError, match="log_scale"):
        validate_config(config)

    compare = comparison_module()
    rows = []
    for approach, eps in (("epsilon_greedy", "0.1"), ("uncertainty_aware", "0.1"),
                          ("epsilon_greedy", "0.2"), ("uncertainty_aware", "0.2")):
        greedy = approach == "epsilon_greedy"
        for seed in (1, 2):
            for frame in (0, 10):
                row = dict.fromkeys(compare.METRICS, str(0.5 / (frame + 1) + seed / 100))
                row.update(config_id=f"{approach}-{eps}", seed=str(seed), frames=str(frame),
                           total_frames="10", every_frames="10", approach=approach,
                           learning_rate="0.1", epsilon=eps, bonus="" if greedy else "epistemic",
                           beta="" if greedy else "1", gamma="0.99", prior="1",
                           uq_enabled="True", transition="[0, 1, 4]", map="SFFFG")
                rows.append(row)
    scales = {}

    def record_figure(figure, path, **kwargs):
        scales[path] = {axis.get_yscale() for axis in figure.axes if axis.has_data()}

    monkeypatch.setattr(compare.plt.Figure, "savefig", record_figure)
    output = tmp_path / "report"
    compare._report(output, rows, ["transition_tv", "epistemic"])
    assert scales[output / "coverage_error.png"] == {"linear", "log"}
    assert scales[output / "epsilon_averaged.png"] == {"linear"}
    for folder in (output, output / "by_lr_epsilon" / "lr_0.1_eps_0.1",
                   output / "by_learning_rate" / "lr_0.1"):
        assert scales[folder / "transition_tv.png"] == {"log"}
        assert scales[folder / "epistemic.png"] == {"log"}
        assert scales[folder / "transition_kl.png"] == {"linear"}
        assert scales[folder / "success_rate.png"] == {"linear"}


def test_sweep_and_cached_comparison(tmp_path, config, monkeypatch):
    compare = comparison_module()
    from uqrl.experiments.__main__ import main

    config["output"] = {"plots": False, "gif": False, "images": False}
    path = manager(tmp_path, config).path
    monkeypatch.setattr("sys.argv", ["run", str(path), "--seeds", "42", "43",
                                    "--epsilons", "0.1", "0.2", "--learning-rates", "0.1", "0.5"])
    main()
    root = latest_execution(tmp_path / "runs")
    config["policy"] = {"name": "optimistic", "beta": 1, "epsilon": 0.1}
    experiment = manager(tmp_path, config)
    experiment.execution = root.name
    one = experiment.run()
    experiment.config["policy"]["epsilon"] = 0.2
    two = experiment.run()
    assert one.parent != two.parent
    table = root / "results.csv"
    rows = read_csv(table)
    assert len(rows) == 40
    assert len({r["run"] for r in rows}) == 10
    assert len({r["config_id"] for r in rows}) == 6
    assert all(r["transition_tv"] and r["epistemic"] for r in rows)
    assert all(((root / r["run"]).parent / "metrics.csv").exists() for r in rows)

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected training or history read")

    monkeypatch.setattr(ExperimentManager, "_run", forbidden)
    experiment.config["name"] = "alias"
    assert experiment.run() == two
    assert read_csv(table) == rows
    monkeypatch.setattr(torch, "load", forbidden)
    # A portable CSV is sufficient even with no run directories.
    detached = tmp_path / "detached"
    detached.mkdir()
    (detached / table.name).write_bytes(table.read_bytes())
    plotted = {}

    def final(path):
        # Reports are built in a temporary folder and then moved into place.
        return Path(*(part for part in path.parts if not part.startswith(".comparison-")))

    def record_plots(path, groups, frames, **kwargs):
        plotted[final(path)] = set(groups)

    effects = []

    def record_effects(rows, **kwargs):
        effects.append({key: value.tolist() for key, value in rows.items()})
        return plot_effects(rows, **kwargs)

    differences = {}

    def record_differences(path, groups, baselines, *args, **kwargs):
        differences[final(path)] = groups, baselines
        return plot_differences(path, groups, baselines, *args, **kwargs)

    plot_effects = compare.plot_paired_differences
    plot_differences = compare._difference_plot
    monkeypatch.setattr(compare, "_plots", record_plots)
    monkeypatch.setattr(compare, "plot_paired_differences", record_effects)
    monkeypatch.setattr(compare, "_difference_plot", record_differences)
    output = compare.compare(detached)
    for metric in ("mean_return", "success_rate", "transition_tv", "transition_kl"):
        assert (output / "by_learning_rate" / f"{metric}.png").is_file()
    assert (output / "count_vs_epsilon_greedy.png").is_file()
    for eps in ("0.1", "0.2"):
        assert (output / "by_lr_epsilon" / f"lr_0.5_eps_{eps}" / "final_difference.png").is_file()
        assert not (output / "by_lr_epsilon" / f"lr_0.1_eps_{eps}").exists()
    # Each bonus run is paired with epsilon-greedy at its own epsilon and seed 42.
    final = {(r["approach"], r["epsilon"]): float(r["success_rate"]) for r in rows
             if r["learning_rate"] == "0.5" and r["seed"] == "42" and r["frames"] == "11"}
    expected = sum(final["uncertainty_aware", e] - final["epsilon_greedy", e] for e in ("0.1", "0.2")) / 2
    assert effects[1] == {"0.5": [pytest.approx(expected)]}
    # By learning rate, each policy setting is first averaged over epsilon seed by seed.
    groups, matches = differences[output / "by_learning_rate" / "lr_0.5"]
    assert len(groups) == 2 and len(matches) == 1
    (bonus, greedy), = matches.items()
    assert greedy == compare.GREEDY and sorted(groups[greedy]) == [42, 43]
    assert sorted(groups[bonus]) == [42]
    difference = (float(groups[bonus][42][-1]["success_rate"])
                  - float(groups[greedy][42][-1]["success_rate"]))
    assert difference == pytest.approx(expected)
    assert (output / "by_learning_rate" / "lr_0.5" / "final_difference.png").is_file()
    assert plotted[output / "by_learning_rate" / "lr_0.1"] == {compare.GREEDY}
    assert len(plotted[output]) == 6
    assert len(plotted[output / "epsilon_greedy"]) == 4
    assert len(plotted[output / "uncertainty_aware"]) == 2
    for lr in ("0.1", "0.5"):
        for eps in ("0.1", "0.2"):
            expected = {r["config_id"] for r in rows
                        if r["learning_rate"] == lr and r["epsilon"] == eps}
            pair = output / "by_lr_epsilon" / f"lr_{lr}_eps_{eps}"
            assert plotted[pair] == expected
            assert plotted[pair] <= plotted[output / "by_epsilon" / f"eps_{eps}"]
    assert len(read_csv(output / "final_metrics.csv")) == 10
    assert len(read_csv(output / "summary.csv")) == 6
    pairs = read_csv(output / "pairwise.csv")
    assert len(pairs) == 15
    assert {row["scope"] for row in pairs} == {"between", "epsilon_greedy", "uncertainty_aware"}
    for pair in pairs:
        if pair["scope"] == "between":
            assert pair["seeds"] == "[42]"
            a, b = [next(float(r["success_rate"]) for r in rows if r["config_id"] == key
                         and r["seed"] == "42" and r["frames"] == "11")
                    for key in (pair["config_a"], pair["config_b"])]
            assert float(pair["success_rate_a_minus_b"]) == pytest.approx(a - b)


def test_epsilon_zero_is_its_own_setting(tmp_path, monkeypatch):
    compare = comparison_module()
    groups = {}
    for approach, epsilons in (("epsilon_greedy", ("0.1", "0.2")),
                               ("uncertainty_aware", ("0.0", "0.1", "0.2"))):
        greedy = approach == "epsilon_greedy"
        for eps in epsilons:
            key = f"{approach}-{eps}"
            row = dict.fromkeys(compare.METRICS, "0.5")
            row.update(config_id=key, approach=approach, epsilon=eps, learning_rate="0.1", map="SFG",
                       bonus="" if greedy else "epistemic", beta="" if greedy else "1",
                       gamma="0.99", prior="1", uq_enabled="True", transition="[0, 1, 4]",
                       pairs_100="1" if greedy else "3", mean_transition_tv="0.3" if greedy else "0.1",
                       success_rate=str(float(eps) + (0 if greedy else 0.5)))
            groups[key] = {42: [dict(row, success_rate="0"), row]}

    averaged, matches = compare._average_epsilon(groups)
    zero = "Pure-epistemic b=1"
    assert set(averaged) == {compare.GREEDY, "Epistemic b=1", zero}
    # Epsilon 0 stays out of the mean of the exploring setting.
    assert float(averaged["Epistemic b=1"][42][-1]["success_rate"]) == pytest.approx(0.65)
    assert averaged["Epistemic b=1"][42][0]["epsilon"] == "mean"
    assert float(averaged[zero][42][-1]["success_rate"]) == pytest.approx(0.5)
    assert averaged[zero][42][0]["epsilon"] == "0.0"
    # Without an epsilon-greedy run at epsilon 0, it is compared with the mean over epsilon.
    assert matches == {"Epistemic b=1": compare.GREEDY, zero: compare.GREEDY}

    figures = {}

    def record(figure, path, **kwargs):
        figures[path.name] = figure

    monkeypatch.setattr(compare.plt.Figure, "savefig", record)
    frames = torch.tensor([0, 10])
    by_lr = {0.1: (averaged, matches)}
    summary = [runs[42][-1] for runs in groups.values()]
    compare._epistemic_overview(tmp_path, groups, by_lr, frames, [])
    compare._bonus_effects(tmp_path, groups, summary, compare._baselines(summary), by_lr, frames)
    assert set(figures) == {
        "coverage_error.png", "epsilon_averaged.png", "success_differences.png",
        "epistemic_vs_epsilon_greedy.png", "pure_epistemic_vs_epsilon_greedy.png",
    }
    heatmaps = figures["epsilon_averaged.png"].axes
    assert all(ax.images[0].get_cmap().name == "viridis" for ax in heatmaps)
    assert [ax.images[0].get_array().item() for ax in heatmaps] == pytest.approx([50, 2, 0.2])
    average, final = figures["success_differences.png"].axes
    assert [t.get_text() for t in average.texts] == ["$+25.0$", "$+17.5$"]
    assert [t.get_text() for t in final.texts] == ["$+50.0$", "$+35.0$"]
    colors = compare._curve_colors([runs[42][0] for runs in averaged.values()])
    expected = [colors[compare.GREEDY], colors["Epistemic b=1"], colors[zero]]
    assert len(set(expected)) == 3
    for ax in figures["coverage_error.png"].axes:
        assert [line.get_color() for line in ax.lines] == expected
    for ax in (average, final):
        assert [t.get_color() for t in ax.texts] == expected[1:]
    for prefix, color in zip(("", "pure_"), expected[1:]):
        for ax in figures[f"{prefix}epistemic_vs_epsilon_greedy.png"].axes:
            assert ax.lines[1].get_color() == color


def test_comparison_top_six_outside_filtered_folders(tmp_path, monkeypatch):
    compare = comparison_module()
    rows = []
    for index in range(16):
        greedy = index < 8
        for seed in (1, 2):
            for frame in (0, 10):
                row = dict.fromkeys(compare.METRICS, "0")
                row.update(config_id=str(index), seed=str(seed), frames=str(frame),
                           total_frames="10", every_frames="10",
                           approach="epsilon_greedy" if greedy else "uncertainty_aware",
                           learning_rate="0.1", epsilon="0.2", bonus="" if greedy else "epistemic",
                           beta="" if greedy else str(index), gamma="0.99",
                           prior="1", transition="[0, 1, 4]")
                # The first seed and initial checkpoint alone would select config 0.
                row["success_rate"] = str(1 - index / 40 if not frame or seed == 1 else index / 20)
                rows.append(row)

    output = tmp_path / "report"
    plotted = {}

    def record_figure(figure, path, **kwargs):
        axis = figure.axes[0]
        labels = (axis.get_yticklabels() if path.stem == "final_performance"
                  else axis.get_legend().get_texts())
        plotted[path] = [int(label.get_text().split("[")[1].split("]")[0]) for label in labels]

    monkeypatch.setattr(compare.plt.Figure, "savefig", record_figure)
    compare._report(output, rows)
    assert len(read_csv(output / "summary.csv")) == 16
    assert len(read_csv(output / "pairwise.csv")) == 120
    for directory, best in [(output, 15), (output / "epsilon_greedy", 7), (output / "uncertainty_aware", 15)]:
        expected = list(range(best, best - 6, -1))
        assert [int(r["config_id"]) for r in read_csv(directory / "top_6.csv")] == expected
        for metric in (*compare.CURVES, "final_performance"):
            assert plotted[directory / f"{metric}.png"] == expected
    pair = output / "by_lr_epsilon" / "lr_0.1_eps_0.2"
    for metric in (*compare.CURVES, "final_performance"):
        assert plotted[pair / f"{metric}.png"] == list(range(16))


def test_reindex_and_reuse_legacy_runs(tmp_path, config, monkeypatch):
    config["output"] = {"plots": False, "gif": False, "images": False}
    config["policy"] = {"name": "optimistic", "beta": 1}
    experiment = manager(tmp_path, config)
    path = experiment.run()
    root = experiment.root
    # Recreate the earlier layout: one folder per seed, each with its own config.yaml.
    saved = {**yaml.safe_load((path.parent / "config.yaml").read_text()), "seed": 42}
    del saved["policy"]["epsilon"]
    legacy = root / "per_config" / "old" / "seed_42"
    duplicate = root / "per_config" / "old" / "nested" / "seed_42"
    for folder in (legacy, duplicate):
        folder.mkdir(parents=True)
        (folder / "config.yaml").write_text(yaml.safe_dump(saved))
        shutil.copy(path, folder / "history.pt")
    shutil.rmtree(path.parent)
    (root / "results.csv").unlink()
    reindex(root)
    monkeypatch.setattr(experiment, "_run", lambda *args: pytest.fail("Unexpected training"))
    assert experiment.run() == legacy / "history.pt"
    rows = read_csv(root / "results.csv")
    assert len(rows) == 4
    assert all(r["epsilon"] == "0.0" for r in rows)


def test_retry_interrupted_run(tmp_path, config, monkeypatch):
    config["output"] = {"plots": False, "gif": False, "images": False}
    experiment = manager(tmp_path, config)

    def interrupt(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(experiment, "_run", interrupt)
        with pytest.raises(KeyboardInterrupt):
            experiment.run()
    assert not (experiment.root / "results.csv").exists()
    assert experiment.run().exists()


def test_new_execution_links_previous_runs(tmp_path, config, monkeypatch):
    config["output"] = {"plots": True, "gif": False, "images": False}
    path = manager(tmp_path, config).path
    first = ExperimentManager(path, execution="first")
    old = first.run()
    assert (old.parent / "plots-seed-42").is_dir()
    monkeypatch.setattr(ExperimentManager, "_run", lambda *a: pytest.fail("Retrained"))
    second = ExperimentManager(path, execution="second")
    second.config["output"]["plots"] = "mean"
    new = second.run()
    assert latest_execution(tmp_path / "runs") == second.root
    assert new.relative_to(second.root) == old.relative_to(first.root)
    assert new.stat().st_ino == old.stat().st_ino
    # Only the history is shared. Figures and config.yaml follow the new execution.
    assert sorted(p.name for p in new.parent.iterdir() if not p.name.startswith(".")) == [
        "config.yaml", "history-seed-42.pt", "mean_plots", "metrics.csv",
    ]
    assert yaml.safe_load((new.parent / "config.yaml").read_text())["output"]["plots"] == "mean"
    assert read_csv(second.root / "results.csv") == read_csv(first.root / "results.csv")
    assert (new.parent / "metrics.csv").read_bytes() == (old.parent / "metrics.csv").read_bytes()
    # Each execution stays complete when the other is deleted.
    shutil.rmtree(first.root)
    assert torch.load(new, weights_only=True)["frames"].tolist() == [0, 5, 10, 11]
    assert second.run() == new


def test_reuse_renders_missing_outputs_without_retraining(tmp_path, config, monkeypatch):
    config["policy"] = {"name": "optimistic", "beta": 1, "bonus": "epistemic"}
    config["output"] = {"plots": False, "gif": False, "images": False}
    experiment = manager(tmp_path, config)
    path = experiment.run()
    folder = path.parent
    original = {p: p.read_bytes() for p in folder.iterdir() if p.is_file()}

    def unexpected_training(*args):
        pytest.fail("A matching history should not trigger training.")

    monkeypatch.setattr(experiment, "_run", unexpected_training)
    experiment.config["output"].update(plots=True, gif=True)
    assert experiment.run() == path
    charts, media = folder / "plots-seed-42", folder / "media-seed-42"
    assert len(list(charts.glob("*.png"))) == 7
    assert (charts / "learning.gif").is_file()
    assert (media / "episode.gif").is_file()
    assert not (media / "start.png").exists()

    experiment.config["output"]["images"] = True
    experiment.run()
    assert not list(media.glob("*.png"))
    assert all(p.read_bytes() == contents for p, contents in original.items())

    tampered = yaml.safe_load((folder / "config.yaml").read_text())
    tampered["policy"]["beta"] = 2
    (folder / "config.yaml").write_text(yaml.safe_dump(tampered))
    with pytest.raises(ValueError, match="configuration differs"):
        experiment.run()


@pytest.mark.parametrize("bonus", ["count", "epistemic"])
def test_optimistic_explores_once_per_unseen_action(tmp_path, config, bonus):
    # Each step ends at the time limit. No action can reach the goal in one step.
    config["environment"]["max_steps"] = 1
    config["training"]["total_frames"] = 4
    config["policy"] = {"name": "optimistic", "beta": 2, "bonus": bonus}
    config["output"] = {"plots": False, "gif": False, "images": False}
    history = torch.load(manager(tmp_path, config).run(), weights_only=True)
    visits = (history["alpha"][-1] - config["uncertainty"]["prior"]).sum(-1)
    assert visits[0].tolist() == [1, 1, 1, 1]
    assert visits.sum() == 4
    assert not history["q_table"].any()


@pytest.mark.parametrize("extra", [{"beta": -1}, {"bonus": "total"}, {"epsilon": 1.1}])
def test_invalid_optimistic_settings(tmp_path, config, extra):
    config["policy"] = {"name": "optimistic", "beta": 1, **extra}
    with pytest.raises(ValueError):
        manager(tmp_path, config)


def test_optimistic_requires_posterior(tmp_path, config):
    config["policy"] = {"name": "optimistic", "beta": 1}
    config.pop("uncertainty")
    with pytest.raises(ValueError, match="uncertainty"):
        manager(tmp_path, config)


def test_optional_rendering(tmp_path):
    save_rollout(tmp_path / "media", object(), None, 10)
    assert not (tmp_path / "media").exists()


def test_exact_reference_on_rectangular_map():
    env = FrozenLakeEnv(desc=("SFH", "FFG"), is_slippery=True)
    truth = frozen_lake_transitions(env)
    assert truth[0, 0, 0].item() == pytest.approx(2 / 3)
    assert truth[0, 0, 3].item() == pytest.approx(1 / 3)
    assert (truth[2, :, 2] == 1).all()
    assert (truth[5, :, 5] == 1).all()
    assert torch.allclose(truth.sum(-1), torch.ones_like(truth[..., 0]))


def test_replay_selects_policy_changes_including_ties():
    tables = torch.zeros(7, 2, 4)
    tables[2:, 0, 0] = 1
    tables[3:, 0, 0] = 2  # A larger Q-value alone does not change the policy.
    tables[4:, 0, 1] = 2
    assert _checkpoints(tables) == [0, 2, 4, 6]
