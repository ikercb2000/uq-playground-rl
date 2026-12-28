"""Run a configured online experiment and keep its results together."""

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml
from filelock import SoftFileLock

from uqrl.algorithms.model_free.value_based.q_learning import TabularQLearning
from uqrl.collectors.step import StepCollector
from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.evaluator import Evaluator
from uqrl.evaluation.metrics import (
    cutoff_rate,
    mean_episode_length,
    mean_return,
    success_rate,
    truncation_rate,
)
from uqrl.policies.epsilon_greedy import EpsilonGreedyPolicy
from uqrl.policies.optimistic import OptimisticPolicy
from uqrl.trainers.online import OnlineTrainer
from uqrl.uncertainty.decomposition import entropy_decomposition
from uqrl.uncertainty.estimation import DirichletTransitionEstimator
from uqrl.utils.configuration import load_config, validate_config

from . import results
from .artifacts import save_mean_plots, save_plots, save_rollout
from .plan import load_plan
from .progress import save_learning_gif


class ExperimentManager:
    """Coordinate one reproducible CPU run of FrozenLake and tabular Q-learning.

    Parameters
    ----------
    yaml_path : str or Path
        Configuration file. Relative output paths resolve from its directory.
    """

    def __init__(self, yaml_path: str | Path, *, config: dict | None = None) -> None:
        self.path = Path(yaml_path).resolve()
        if config is None:
            configs = load_plan(self.path)
            if len(configs) != 1:
                raise ValueError("Multiple runs requested. Use ExperimentManager.plan(path).")
            config = configs[0]
        self.config = validate_config(config)

    @classmethod
    def plan(cls, yaml_path: str | Path, **overrides) -> list["ExperimentManager"]:
        """Build one independent manager per distinct configuration and seed."""
        configs = load_plan(Path(yaml_path), **overrides)
        return [cls(yaml_path, config=cfg) for cfg in configs]

    def run(
        self, *, run_id: str | None = None, reuse: bool = False,
        on_checkpoint: Callable[[int], None] | None = None,
        defer_mean: bool = False,
    ) -> Path:
        """Run an experiment and save the requested figures and media.

        Parameters
        ----------
        run_id : str, optional
            Explicit legacy directory under the YAML name. By default, use
            the effective configuration and seed and reuse existing results.
        reuse : bool, optional
            Allow reuse also when supplying an explicit run_id.
        on_checkpoint : callable, optional
            Report training frames after each evaluation on a fresh run.
        defer_mean : bool, optional
            Let run_plan render once after all requested seeds have finished.
        """
        cfg = validate_config(self.config)
        if run_id is not None and (
            not isinstance(run_id, str)
            or run_id in ("", ".", "..")
            or Path(run_id).name != run_id
        ):
            raise ValueError("run_id must be a non-empty directory name.")
        root = (self.path.parent / cfg["output_dir"]).resolve()
        root.mkdir(parents=True, exist_ok=True)
        canonical = results.run_folder(root, cfg)
        with SoftFileLock(root / f".running-{results.config_id(cfg)}_{cfg['seed']}.lock"):
            indexed = results.indexed_folder(root, cfg)
            if run_id is None:
                folder = indexed or canonical
                reuse = True
            else:
                folder = root / cfg["name"] / run_id
            registered = indexed == folder and (canonical.parent / "metrics.csv").is_file()
            self._execute(root, folder, reuse, registered, on_checkpoint)
        if cfg["output"]["plots"] == "mean" and not defer_mean:
            save_mean_plots(canonical.parent, {cfg["seed"]: folder}, cfg)
        return folder

    def _execute(self, root: Path, folder: Path, reuse: bool, indexed: bool, on_checkpoint) -> Path:
        cfg = self.config
        cached = folder.exists()
        if cached:
            if not reuse:
                raise FileExistsError(f"Run directory already exists: {folder}")
            required = ("config.yaml", "history.pt")
            if not all((folder / f).is_file() for f in required):
                raise ValueError(f"Incomplete run directory: {folder}")
            saved = load_config(folder / "config.yaml")
            if saved["seed"] != cfg["seed"] or results.config_id(saved) != results.config_id(cfg):
                raise ValueError(f"Saved configuration differs from requested run: {folder}")
            output = cfg["output"]
            if indexed and not output["gif"] and output["plots"] in ("mean", False):
                # The configuration renderer loads histories only on a cache miss.
                return folder

        params = dict(cfg["environment"])
        params.pop("name")
        env = FrozenLakeEnv(**params)
        test_env = FrozenLakeEnv(**params)
        try:
            with torch.random.fork_rng(devices=[]):
                if cached:
                    history = torch.load(folder / "history.pt", weights_only=True)
                else:
                    # Publish only complete runs. An interrupted sweep can retry this seed.
                    folder.parent.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(dir=folder.parent, prefix=".training-") as temp:
                        staging = Path(temp)
                        (staging / "config.yaml").write_text(
                            yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
                        )
                        torch.default_generator.manual_seed(cfg["seed"])
                        history = self._run(staging, env, test_env, on_checkpoint)
                        staging.rename(folder)
                if not cached or not indexed:
                    results.register(root, folder, saved if cached else cfg, history)
                self._save_outputs(folder, test_env, history)
            return folder
        finally:
            env.close()
            test_env.close()

    def _run(
        self, folder: Path, env: FrozenLakeEnv, test_env: FrozenLakeEnv, on_checkpoint=None
    ) -> dict[str, torch.Tensor]:
        cfg = self.config
        training, evaluation = cfg["training"], cfg["evaluation"]
        uq = cfg["uncertainty"]
        states = env.nrow * env.ncol
        learner = TabularQLearning(
            in_keys=[
                "state",
                "action",
                ("next", "state"),
                ("next", "reward"),
                ("next", "terminated"),
            ],
            n_states=states,
            n_actions=4,
            learning_rate=cfg["algorithm"]["learning_rate"],
            gamma=cfg["algorithm"]["gamma"],
        )
        estimator = (
            DirichletTransitionEstimator(states, 4, prior=uq["prior"])
            if uq["enabled"]
            else None
        )
        settings = cfg["policy"]
        if settings["name"] == "optimistic":
            policy = OptimisticPolicy(
                learner.q_table,
                env.action_spec,
                estimator,
                beta=settings["beta"],
                epsilon=settings["epsilon"],
                bonus=settings["bonus"],
            )
        else:
            policy = EpsilonGreedyPolicy(
                learner.q_table, env.action_spec, settings["epsilon"]
            )
        # Evaluate what Q has learned without the training exploration bonus.
        greedy = EpsilonGreedyPolicy(learner.q_table, test_env.action_spec, epsilon=0)
        collector = StepCollector(env, policy, total_frames=training["total_frames"])
        collector.set_seed(cfg["seed"])
        trainer = OnlineTrainer(collector, learner, estimator=estimator)
        evaluator = Evaluator(test_env, greedy, max_steps=test_env.max_steps)

        rows, tables, posteriors = [], [], []
        while True:
            frame = collector.frames_collected
            # Reuse evaluation seeds across checkpoints without advancing training RNG.
            with torch.random.fork_rng(devices=[]):
                test_env.set_seed(cfg["seed"] + 1)
                torch.default_generator.manual_seed(cfg["seed"] + 1)
                results = evaluator.evaluate(evaluation["episodes"])
            row = {
                "frames": frame,
                "updates": learner.update_count,
                "success_rate": success_rate(results).item(),
                "mean_return": mean_return(results).item(),
                "mean_episode_length": mean_episode_length(results).item(),
                "truncation_rate": truncation_rate(results).item(),
                "cutoff_rate": cutoff_rate(results).item(),
            }
            tables.append(learner.q_table.clone())
            if estimator is not None:
                posteriors.append(estimator.alpha.clone())
                s, a, outcome = uq["transition"]
                alpha = estimator.alpha[s, a]
                row["visits"] = round((alpha - estimator.prior).sum().item())
                row["probability"] = (alpha[outcome] / alpha.sum()).item()
                for key, value in entropy_decomposition(alpha).items():
                    row[key] = value.item()
            rows.append(row)
            if on_checkpoint is not None:
                on_checkpoint(frame)
            if frame == training["total_frames"]:
                break
            steps = min(evaluation["every_frames"], training["total_frames"] - frame)
            for _ in range(steps):
                trainer.step()

        # Preserve Python float precision so CSVs can be reconstructed from history.
        history = {
            key: torch.tensor([row[key] for row in rows],
                              dtype=torch.float64 if isinstance(rows[0][key], float) else torch.long)
            for key in rows[0]
        }
        history["q_table"] = torch.stack(tables)
        if posteriors:
            history["alpha"] = torch.stack(posteriors)
        torch.save(history, folder / "history.pt")
        return history

    def _save_outputs(
        self, folder: Path, test_env: FrozenLakeEnv, history: dict[str, torch.Tensor]
    ) -> None:
        """Render both fresh and cached runs from the same Q snapshots."""
        cfg = self.config
        output = cfg["output"]
        if output["plots"] in (True, "per_seed"):
            save_plots(folder / "plots", test_env, [history], cfg["uncertainty"])
            if output["gif"] and not (folder / "plots" / "learning.gif").exists():
                save_learning_gif(folder, test_env, history, cfg["seed"] + 3)
        if not output["gif"]:
            return
        greedy = EpsilonGreedyPolicy(history["q_table"][-1], test_env.action_spec, epsilon=0)
        test_env.set_seed(cfg["seed"] + 2)
        torch.default_generator.manual_seed(cfg["seed"] + 2)
        save_rollout(folder, test_env, greedy, test_env.max_steps)
