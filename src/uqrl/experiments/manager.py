"""Run a configured online experiment and keep its results together."""

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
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
from uqrl.utils.configuration import validate_config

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
    execution : str, optional
        Folder of this execution inside output_dir. Defaults to the current time.
        Managers from one plan share it.
    """

    def __init__(
        self, yaml_path: str | Path, *, config: dict | None = None, execution: str | None = None
    ) -> None:
        self.path = Path(yaml_path).resolve()
        self.execution = execution or results.execution_name()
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
        execution = results.execution_name()
        return [cls(yaml_path, config=cfg, execution=execution) for cfg in configs]

    @property
    def root(self) -> Path:
        """Folder of this execution, holding per_config/, results.csv and comparison/."""
        return (self.path.parent / self.config["output_dir"]).resolve() / self.execution

    def run(
        self, *, on_checkpoint: Callable[[int], None] | None = None, defer_mean: bool = False,
    ) -> Path:
        """Train or reuse one seed, save the requested figures and return its history file.

        A run already in this execution is reused. One from an earlier execution in
        output_dir is hard-linked instead of retrained.

        Parameters
        ----------
        on_checkpoint : callable, optional
            Report training frames after each evaluation on a fresh run.
        defer_mean : bool, optional
            Let run_plan render once after all requested seeds have finished.
        """
        cfg = validate_config(self.config)
        root = self.root
        root.mkdir(parents=True, exist_ok=True)
        folder = results.config_folder(root, cfg)
        with SoftFileLock(root / f".running-{results.config_id(cfg)}_{cfg['seed']}.lock"):
            indexed = results.indexed_run(root, cfg)
            if indexed is None:
                results.link_previous(root, cfg)
            path = indexed or results.run_file(root, cfg)
            registered = indexed is not None and (folder / "metrics.csv").is_file()
            self._execute(root, path, registered, on_checkpoint)
        if cfg["output"]["plots"] == "mean" and not defer_mean:
            save_mean_plots(folder, {cfg["seed"]: path}, cfg)
        return path

    def _execute(self, root: Path, path: Path, registered: bool, on_checkpoint) -> Path:
        cfg = self.config
        folder = path.parent
        cached = path.exists()
        if cached:
            # A history linked from an earlier execution arrives without config.yaml.
            results.save_config(folder, cfg)
            saved = results.load_run_config(path)
            if saved["seed"] != cfg["seed"] or results.config_id(saved) != results.config_id(cfg):
                raise ValueError(f"Saved configuration differs from requested run: {path}")
            output = cfg["output"]
            if registered and not output["gif"] and output["plots"] in ("mean", False):
                # The configuration renderer loads histories only on a cache miss.
                return path

        params = dict(cfg["environment"])
        params.pop("name")
        env = FrozenLakeEnv(**params)
        test_env = FrozenLakeEnv(**params)
        try:
            with torch.random.fork_rng(devices=[]):
                if cached:
                    history = torch.load(path, weights_only=True)
                else:
                    # Publish only complete runs. An interrupted sweep can retry this seed.
                    results.save_config(folder, cfg)
                    with TemporaryDirectory(dir=folder, prefix=".training-") as temp:
                        torch.default_generator.manual_seed(cfg["seed"])
                        history = self._run(Path(temp), env, test_env, on_checkpoint)
                        (Path(temp) / "history.pt").rename(path)
                if not cached or not registered:
                    results.register(root, path, saved if cached else cfg, history)
                self._save_outputs(folder, test_env, history)
            return path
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
        seed = cfg["seed"]
        if output["plots"] in (True, "per_seed"):
            charts = folder / f"plots-seed-{seed}"
            save_plots(charts, test_env, [history], cfg["uncertainty"])
            if output["gif"] and not (charts / "learning.gif").exists():
                save_learning_gif(charts / "learning.gif", test_env, history, seed + 3)
        if not output["gif"]:
            return
        greedy = EpsilonGreedyPolicy(history["q_table"][-1], test_env.action_spec, epsilon=0)
        test_env.set_seed(seed + 2)
        torch.default_generator.manual_seed(seed + 2)
        save_rollout(folder / f"media-seed-{seed}", test_env, greedy, test_env.max_steps)
