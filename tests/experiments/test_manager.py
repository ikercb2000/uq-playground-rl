"""Integration checks from YAML through evaluation and saved artifacts."""

import csv
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.references.exact import frozen_lake_transitions
from uqrl.experiments import ExperimentManager
from uqrl.experiments.artifacts import save_rollout
from uqrl.experiments.progress import _checkpoints


@pytest.fixture
def config():
    path = Path(__file__).parents[2] / "examples" / "frozen_lake" / "experiment.yaml"
    data = yaml.safe_load(path.read_text())
    data["environment"].update(desc=["SFG"], max_steps=5, is_slippery=True)
    data["uncertainty"]["transition"] = [0, 2, 1]
    data["training"]["total_frames"] = 11
    data["evaluation"].update(every_frames=5, episodes=2)
    return data


def manager(tmp_path, config):
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(config))
    return ExperimentManager(path)


def test_all_artifacts_and_budget(tmp_path, config):
    folder = manager(tmp_path, config).run()
    assert folder.parent == tmp_path / "runs" / config["name"]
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
    assert one != two
    assert (one / "metrics.csv").read_bytes() == (two / "metrics.csv").read_bytes()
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


@pytest.mark.parametrize("extra", [{"beta": -1}, {"bonus": "total"}, {"epsilon": 0.1}])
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
