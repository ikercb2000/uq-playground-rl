"""Integration checks from YAML through evaluation and saved artifacts."""

import csv
import importlib.util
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
from uqrl.experiments.results import reindex, run_folder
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
    folder = manager(tmp_path, config).run()
    assert folder.parent.parent == tmp_path / "runs"
    assert folder.parent.name.startswith("separate_lr0.5_eps0.2_")
    assert folder.name == "seed_42"
    assert yaml.safe_load((folder / "config.yaml").read_text()) == config
    with (folder / "metrics.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [int(row["frames"]) for row in rows] == [0, 5, 10, 11]
    history = torch.load(folder / "history.pt", weights_only=True)
    assert history["q_table"].shape == (4, 3, 4)
    assert (history["alpha"] - 1).sum((1, 2, 3)).tolist() == [0, 5, 10, 11]
    assert len(list((folder / "plots").glob("*.png"))) == 7
    with Image.open(folder / "plots" / "learning.gif") as progress:
        assert progress.n_frames >= 4
        progress.seek(progress.n_frames - 1)
        assert progress.info["duration"] == 1300
    for name in ("start.png", "final.png", "episode.gif"):
        with Image.open(folder / "media" / name) as image:
            if name.endswith("gif"):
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
    assert not (three / "media").exists() and not (three / "plots").exists()
    history = torch.load(three / "history.pt", weights_only=True)
    assert "alpha" not in history
    original = torch.load(one / "history.pt", weights_only=True)
    torch.testing.assert_close(original["q_table"][-1], history["q_table"][-1])


def test_invalid_config_fails_before_training(tmp_path, config):
    config["evaluation"]["every_frames"] = 0
    with pytest.raises(ValueError, match="every_frames"):
        manager(tmp_path, config)
    assert not (tmp_path / "runs").exists()


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def test_parallel_cli_matches_serial_and_reuses_history(tmp_path, config, monkeypatch, capsys):
    from uqrl.experiments.__main__ import main

    config["seed"] = [42, 43]
    config["policy"] = [config["policy"], {"name": "optimistic", "beta": 1, "epsilon": 0.1}]
    config["output"]["gif"] = False
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(config))
    runs = ExperimentManager.plan(path)
    cached = runs[0].run() / "history.pt"
    timestamp = cached.stat().st_mtime_ns
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setattr("sys.argv", ["run", str(path), "--workers", "2"])
    main()
    output = capsys.readouterr().out
    assert "[4/4]" in output and "2/2 configs" in output
    assert output.count("2/2 seeds") == 2
    assert "Done  #1 separate" in output and "Done  #2 count" in output
    assert cached.stat().st_mtime_ns == timestamp
    root = tmp_path / "runs"
    parallel = read_csv(root / "results.csv")
    assert len(parallel) == 16
    assert len({(r["config_id"], r["seed"], r["frames"]) for r in parallel}) == 16

    for run in runs:
        run.config["output_dir"] = "serial"
        run.config["output"]["plots"] = False
    for folder in run_plan(runs):
        matching = root / folder.relative_to(tmp_path / "serial")
        assert (matching / "media" / "final.png").is_file()
        assert (matching / "plots" / "learning.png").is_file()
        assert (matching / "metrics.csv").read_bytes() == (folder / "metrics.csv").read_bytes()
        torch.testing.assert_close(
            torch.load(matching / "history.pt", weights_only=True),
            torch.load(folder / "history.pt", weights_only=True),
            rtol=0, atol=0,
        )

    def key(row):
        return row["config_id"], row["seed"], row["frames"]

    serial = read_csv(tmp_path / "serial" / "results.csv")
    assert sorted(parallel, key=key) == sorted(serial, key=key)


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
    root = tmp_path / "runs"
    run_folder(root, runs[0].config).mkdir(parents=True)
    with pytest.raises(ValueError, match="Incomplete run directory") as error:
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
    root = tmp_path / "runs"
    monkeypatch.setattr("sys.argv", ["run", str(path), "--dry-run"])
    main()
    assert "2 configurations, 4 runs" in capsys.readouterr().out
    assert not root.exists()
    monkeypatch.setattr("sys.argv", ["run", str(path)])
    main()
    rows = read_csv(root / "results.csv")
    assert len(rows) == 16
    assert all(row["transition_tv"] == "" for row in rows if row["approach"] == "separate")
    monkeypatch.setattr(ExperimentManager, "_run", lambda *a: pytest.fail("Retrained"))
    main()
    assert read_csv(root / "results.csv") == rows
    monkeypatch.setattr(compare, "_plots", lambda *a: None)
    config["variants"][0]["seed"] = 43
    config["variants"][1]["seed"] = 42
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr("sys.argv", ["compare", "--config", str(path)])
    compare.main()
    report = next((root / "comparison").iterdir())
    assert len(read_csv(report / "final_metrics.csv")) == 2
    assert read_csv(report / "pairwise.csv")[0]["n_shared"] == "0"
    with pytest.raises(ValueError, match="missing"):
        compare.compare(root, plan=load_plan(path, seeds=[123]))


@pytest.mark.parametrize("invalid", [
    {"policy": []},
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


def test_sweep_and_cached_comparison(tmp_path, config, monkeypatch):
    compare = comparison_module()
    from uqrl.experiments.__main__ import main

    config["output"] = {"plots": False, "gif": False, "images": False}
    path = manager(tmp_path, config).path
    root = tmp_path / "runs"
    monkeypatch.setattr("sys.argv", ["run", str(path), "--seeds", "42", "43",
                                    "--epsilons", "0.1", "0.2", "--learning-rates", "0.1", "0.5"])
    main()
    config["policy"] = {"name": "optimistic", "beta": 1, "epsilon": 0.1}
    experiment = manager(tmp_path, config)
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
    assert all((root / r["run"] / "metrics.csv").exists() for r in rows)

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
    plotted = []
    monkeypatch.setattr(compare, "_plots", lambda path, groups, frames: plotted.append(len(groups)))
    output = compare.compare(detached)
    assert sorted(plotted) == [2, 4, 6]
    assert len(read_csv(output / "final_metrics.csv")) == 10
    assert len(read_csv(output / "summary.csv")) == 6
    pairs = read_csv(output / "pairwise.csv")
    assert len(pairs) == 15
    assert {row["scope"] for row in pairs} == {"between", "separate", "uncertainty_aware"}
    for pair in pairs:
        if pair["scope"] == "between":
            assert pair["seeds"] == "[42]"
            a, b = [next(float(r["success_rate"]) for r in rows if r["config_id"] == key
                         and r["seed"] == "42" and r["frames"] == "11")
                    for key in (pair["config_a"], pair["config_b"])]
            assert float(pair["success_rate_a_minus_b"]) == pytest.approx(a - b)


def test_reindex_and_reuse_legacy_runs(tmp_path, config, monkeypatch):
    config["output"] = {"plots": False, "gif": False, "images": False}
    config["policy"] = {"name": "optimistic", "beta": 1}
    experiment = manager(tmp_path, config)
    original = experiment.run(run_id="seed_42")
    experiment.run(run_id="old_duplicate")
    saved = yaml.safe_load((original / "config.yaml").read_text())
    del saved["policy"]["epsilon"]
    (original / "config.yaml").write_text(yaml.safe_dump(saved))
    root = tmp_path / "runs"
    reindex(root)
    monkeypatch.setattr(experiment, "_run", lambda *args: pytest.fail("Unexpected training"))
    assert experiment.run() == original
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
    assert not (tmp_path / "runs" / "results.csv").exists()
    assert (experiment.run() / "history.pt").exists()


def test_run_id_creates_stable_seed_directory(tmp_path, config):
    config["output"] = {"plots": False, "gif": False, "images": False}
    experiment = manager(tmp_path, config)
    folder = experiment.run(run_id="seed_42")
    assert folder == tmp_path / "runs" / config["name"] / "seed_42"
    with pytest.raises(FileExistsError):
        experiment.run(run_id="seed_42")


def test_reuse_renders_missing_outputs_without_retraining(tmp_path, config, monkeypatch):
    config["policy"] = {"name": "optimistic", "beta": 1, "bonus": "epistemic"}
    config["output"] = {"plots": False, "gif": False, "images": False}
    experiment = manager(tmp_path, config)
    folder = experiment.run(run_id="seed_42")
    original = {path: path.read_bytes() for path in folder.iterdir()}

    def unexpected_training(*args):
        pytest.fail("A matching history should not trigger training.")

    monkeypatch.setattr(experiment, "_run", unexpected_training)
    experiment.config["output"].update(plots=True, gif=True)
    experiment.run(run_id="seed_42", reuse=True)
    assert len(list((folder / "plots").glob("*.png"))) == 7
    assert (folder / "plots" / "learning.gif").is_file()
    assert (folder / "media" / "episode.gif").is_file()
    assert not (folder / "media" / "start.png").exists()

    experiment.config["output"]["images"] = True
    experiment.run(run_id="seed_42", reuse=True)
    assert (folder / "media" / "start.png").is_file()
    assert (folder / "media" / "final.png").is_file()
    assert all(path.read_bytes() == contents for path, contents in original.items())

    experiment.config["policy"]["beta"] = 2
    with pytest.raises(ValueError, match="configuration differs"):
        experiment.run(run_id="seed_42", reuse=True)


@pytest.mark.parametrize("bonus", ["count", "epistemic"])
def test_optimistic_explores_once_per_unseen_action(tmp_path, config, bonus):
    # Each step ends at the time limit. No action can reach the goal in one step.
    config["environment"]["max_steps"] = 1
    config["training"]["total_frames"] = 4
    config["policy"] = {"name": "optimistic", "beta": 2, "bonus": bonus}
    config["output"] = {"plots": False, "gif": False, "images": False}
    folder = manager(tmp_path, config).run()
    history = torch.load(folder / "history.pt", weights_only=True)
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
    save_rollout(tmp_path, object(), None, 10, images=True, gif=True)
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
