"""What can happen between the rounds of training. The interface is that of XGBoost's callbacks."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

_HIGHER_IS_BETTER = "auc", "aucpr", "pre", "map", "ndcg", "ams@", "interval-regression-accuracy"


def higher_is_better(metric: str) -> bool:
    """Whether early stopping maximizes a metric, judged by its name."""
    return metric != "mape" and metric.startswith(_HIGHER_IS_BETTER)


class TrainingCallback:
    """Base class. `model` is the Booster in training and `evals_log[data][metric]` the list of scores so far; in `orge.cv` a
    score is the pair of mean and standard deviation, and `model` stands for the boosters of all folds.

    `before_iteration` and `after_iteration` return True to stop. `before_training` and `after_training` return the model.
    """

    def before_training(self, model: Any) -> Any:
        return model

    def after_training(self, model: Any) -> Any:
        return model

    def before_iteration(self, model: Any, epoch: int, evals_log: dict) -> bool | None:
        return False

    def after_iteration(self, model: Any, epoch: int, evals_log: dict) -> bool | None:
        return False


class LearningRateScheduler(TrainingCallback):
    """Sets the learning rate of each round, from a list or from a function of the round's number."""

    def __init__(self, learning_rates: Sequence[float] | Callable[[int], float]) -> None:
        self.rate = learning_rates if callable(learning_rates) else learning_rates.__getitem__

    def before_iteration(self, model: Any, epoch: int, evals_log: dict) -> bool | None:
        model.set_param("learning_rate", self.rate(epoch))
        return False


class EarlyStopping(TrainingCallback):
    """Stops when a score has not improved by more than `min_delta` for `rounds` rounds.

    It watches the last metric of the last evaluation set, unless `metric_name` and `data_name` say otherwise. The model gets the
    attributes `best_iteration` and `best_score`; with `save_best` it ends at the best round.
    """

    def __init__(self, *, rounds: int, metric_name: str | None = None, data_name: str | None = None, maximize: bool | None = None,
                 save_best: bool = False, min_delta: float = 0.0) -> None:
        if rounds < 1:
            raise ValueError("early stopping needs at least one round")
        if min_delta < 0:
            raise ValueError("min_delta must not be negative")
        self.rounds, self.metric_name, self.data_name, self.maximize = rounds, metric_name, data_name, maximize
        self.save_best, self.min_delta = save_best, min_delta

    def before_training(self, model: Any) -> Any:
        self.start, self.best, self.waited = model.num_boosted_rounds(), None, 0
        return model

    def after_iteration(self, model: Any, epoch: int, evals_log: dict) -> bool | None:
        if not evals_log:
            raise ValueError("early stopping needs at least one evaluation set and metric")
        data = self.data_name or list(evals_log)[-1]
        if data not in evals_log:
            raise ValueError(f"early stopping watches the evaluation set {data!r}, which does not exist")
        metric = self.metric_name or list(evals_log[data])[-1]
        if metric not in evals_log[data]:
            raise ValueError(f"early stopping watches the metric {metric!r}, which is not evaluated on {data!r}")
        score = evals_log[data][metric][-1]
        value = score[0] if isinstance(score, tuple) else score
        up = higher_is_better(metric) if self.maximize is None else self.maximize
        if self.best is None or (value - self.min_delta > self.best if up else value + self.min_delta < self.best):
            self.best, self.waited = value, 0
            model.set_attr(best_score=value, best_iteration=self.start + epoch)
        else:
            self.waited += 1
        return self.waited >= self.rounds

    def after_training(self, model: Any) -> Any:
        return model[: model.best_iteration + 1] if self.save_best and self.best is not None else model


class EvaluationMonitor(TrainingCallback):
    """Prints the scores of every `period`-th round and of the last one."""

    def __init__(self, period: int = 1, show_stdv: bool = False) -> None:
        if period < 1:
            raise ValueError("period must be positive")
        self.period, self.show_stdv = period, show_stdv
        self.line: str | None = None

    def after_iteration(self, model: Any, epoch: int, evals_log: dict) -> bool | None:
        line = f"[{epoch}]"
        for data, metrics in evals_log.items():
            for metric, scores in metrics.items():
                value, spread = scores[-1] if isinstance(scores[-1], tuple) else (scores[-1], None)
                line += f"\t{data}-{metric}:{value:.5f}" + (f"+{spread:.5f}" if self.show_stdv and spread is not None else "")
        self.line = None if epoch % self.period == 0 else line
        if self.line is None and evals_log:
            print(line, flush=True)
        return False

    def after_training(self, model: Any) -> Any:
        if self.line is not None and "\t" in self.line:
            print(self.line, flush=True)
        return model


class TrainingCheckPoint(TrainingCallback):
    """Saves the model as `directory/name_<rounds - 1>.ubj` (or with another `extension`: "json" or "orge") every `interval` rounds."""

    def __init__(self, directory: str | os.PathLike, name: str = "model", interval: int = 100, extension: str = "ubj") -> None:
        self.path, self.interval, self.extension = os.path.join(os.fspath(directory), name), interval, extension

    def after_iteration(self, model: Any, epoch: int, evals_log: dict) -> bool | None:
        if (epoch + 1) % self.interval == 0:
            model.save_model(f"{self.path}_{model.num_boosted_rounds() - 1}.{self.extension}")
        return False
