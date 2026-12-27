# import modules
from uqrl.core import (
    AlgorithmBase,
    CollectorBase,
    TensorTree,
    UncertaintyBase,
)

class OnlineTrainer:
    """
    Update the algorithm once per batch of freshly collected experience and records
    metrics of training.
    """

    def __init__(
        self,
        collector: CollectorBase,
        algorithm: AlgorithmBase,
        *,
        estimator: UncertaintyBase | None = None,
    ) -> None:
        self.collector = collector
        self.algorithm = algorithm
        self.estimator = estimator

    def step(self) -> TensorTree | None:
        """Collect one batch and return optional learning metrics."""
        return self._update(self.collector.collect())

    def _update(self, batch: TensorTree) -> TensorTree | None:
        # Send the batch to the algorithm's device before learning.
        batch = batch.to(self.algorithm.device)
        metrics = self.algorithm.update(batch)
        if self.estimator is not None:
            self.estimator.update(batch)
        return metrics

    def train(self) -> list[TensorTree]:
        """Use the remaining frame budget and keep any reported metrics."""
        if self.collector.total_frames is None:
            raise ValueError("train() requires a finite total_frames budget.")

        history = []
        for batch in self.collector:
            metrics = self._update(batch)
            if metrics is not None:
                history.append(metrics)
        return history
