"""Bagging and AdaBoost, whose `estimator` is one of our trees."""

from __future__ import annotations

from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from sklearn.base import clone, is_classifier
from sklearn.metrics import accuracy_score, r2_score
from sklearn.utils import get_tags
from sklearn.utils._param_validation import HasMethods, Hidden, Interval, RealNotInt, StrOptions
from sklearn.utils.validation import _check_sample_weight, check_is_fitted, column_or_1d, validate_data

from .. import _compat, tree
from .._categories import categorical_columns
from .._estimator import FLOATS, only_ours
from ..tree._tree import BaseDecisionTree, Values, Votes
from ._parts import Draws, Parts, Stages

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike


class OverTrees(Parts):
    _depth: int | None = None  # of the usual tree

    def _inner(self):
        """An unfitted copy of the tree to grow."""
        kind = tree.DecisionTreeClassifier if is_classifier(self) else tree.DecisionTreeRegressor
        inner = kind(max_depth=self._depth) if self.estimator is None else self.estimator
        only_ours(self._name, "estimator", inner, BaseDecisionTree)
        return clone(inner)

    def _params(self):
        inner = self._inner()
        inner._validate_params()
        if is_classifier(self):
            inner._class_lists = self._class_lists
        out = super()._params()
        out["estimator"] = inner._name
        more = inner._params()
        more["categorical_features"] = self._marked
        if inner.random_state is None:
            more.pop("random_state", None)
        return {**out, **{f"estimator__{k}": v for k, v in more.items()}}

    def _part_class(self):
        return type(self.estimator_), self.estimator_.get_params()

    def _send(self, X, y, sample_weight=None, init=None, folds=()):
        mask = categorical_columns(X, self._inner().categorical_features)
        self._marked = "None" if mask is None else ",".join(str(i) for i in np.flatnonzero(mask))
        super()._send(X, y, sample_weight, init, folds)

    def _receive(self):
        super()._receive()
        self.estimator_ = self._inner()
        del self.n_outputs_


class Bagging(Draws, OverTrees):
    _takes = frozenset({"sparse", "nan"})
    _row_type = np.int64

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        if self.estimator is not None:
            inner = get_tags(self.estimator).input_tags
            tags.input_tags.sparse, tags.input_tags.allow_nan = inner.sparse, inner.allow_nan
        return tags

    @property
    def feature_importances_(self):
        raise AttributeError(f"'{type(self).__name__}' object has no attribute 'feature_importances_'")

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """Grows the trees."""
        return self._fit(X, y, sample_weight)

    def _old(self):
        return self._model if self.warm_start and hasattr(self, "_model") else None

    def _check(self, X, y, **more):
        X, y = validate_data(self, X, y, accept_sparse=["csr", "csc"], dtype=np.float32, ensure_all_finite=False, multi_output=True)
        if is_classifier(self) or y.ndim == 2 and y.shape[1] == 1:
            y = column_or_1d(y, warn=True)
        self._finite(X)
        return X, y

    def _send(self, X, y, sample_weight=None, init=None, folds=()):
        if self.warm_start and self.oob_score:
            raise ValueError("Out of bag estimate only available if warm_start=False")
        self.__dict__.pop("oob_score_", None)
        super()._send(X, y, sample_weight, init, folds)

    def _store(self, name, v):
        if name == "estimators_features_":
            v = list(v.astype(np.int64))
        if name == "oob_prediction_" and self._flat:
            v = v[:, 0]
        super()._store(name, v)


class BaggingClassifier(Bagging, Votes):
    """Classification trees on random samples of the rows, and of the features if you like.

    Parameters
    ----------
    estimator : default=None
        The model to fit repeatedly. Only estimators of this package; None takes the usual one.
    n_estimators : default=10
        Number of trees or rounds.
    max_samples : default=None
        Rows to draw for every tree: a number or a share; None for as many as there are.
    max_features : default=1.0
        Features to look at for a split, or to give to a model: a number, a share, "sqrt", "log2" or all.
    bootstrap : default=True
        Draw the rows of every tree with replacement; otherwise see `max_samples`.
    bootstrap_features : default=False
        Draw the features with replacement.
    oob_score : default=False
        Score the model on the rows that a tree did not draw.
    warm_start : default=False
        Continue from the last fit.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    verbose : default=0
        Has no effect: nothing is printed.
    """

    _parameter_constraints: dict = {
        "estimator": [HasMethods(["fit", "predict"]), None],
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "max_samples": [None, Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0, 1, closed="right")],
        "max_features": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0, 1, closed="right")],
        "bootstrap": ["boolean"],
        "bootstrap_features": ["boolean"],
        "oob_score": ["boolean"],
        "warm_start": ["boolean"],
        "n_jobs": [None, Integral],
        "random_state": ["random_state"],
        "verbose": ["verbose"],
    }

    def __init__(
        self,
        estimator: Any = None,
        n_estimators: int = 10,
        *,
        max_samples: int | float | None = None,
        max_features: int | float = 1.0,
        bootstrap: bool = True,
        bootstrap_features: bool = False,
        oob_score: bool = False,
        warm_start: bool = False,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int | bool = 0,
    ) -> None:
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        self.oob_score = oob_score
        self.warm_start = warm_start
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose


class BaggingRegressor(Bagging, Values):
    """Regression trees on random samples of the rows, and of the features if you like.

    Parameters
    ----------
    estimator : default=None
        The model to fit repeatedly. Only estimators of this package; None takes the usual one.
    n_estimators : default=10
        Number of trees or rounds.
    max_samples : default=None
        Rows to draw for every tree: a number or a share; None for as many as there are.
    max_features : default=1.0
        Features to look at for a split, or to give to a model: a number, a share, "sqrt", "log2" or all.
    bootstrap : default=True
        Draw the rows of every tree with replacement; otherwise see `max_samples`.
    bootstrap_features : default=False
        Draw the features with replacement.
    oob_score : default=False
        Score the model on the rows that a tree did not draw.
    warm_start : default=False
        Continue from the last fit.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    verbose : default=0
        Has no effect: nothing is printed.
    """

    _parameter_constraints: dict = {
        "estimator": [HasMethods(["fit", "predict"]), None],
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "max_samples": [None, Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0, 1, closed="right")],
        "max_features": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0, 1, closed="right")],
        "bootstrap": ["boolean"],
        "bootstrap_features": ["boolean"],
        "oob_score": ["boolean"],
        "warm_start": ["boolean"],
        "n_jobs": [None, Integral],
        "random_state": ["random_state"],
        "verbose": ["verbose"],
    }

    def __init__(
        self,
        estimator: Any = None,
        n_estimators: int = 10,
        *,
        max_samples: int | float | None = None,
        max_features: int | float = 1.0,
        bootstrap: bool = True,
        bootstrap_features: bool = False,
        oob_score: bool = False,
        warm_start: bool = False,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int | bool = 0,
    ) -> None:
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.bootstrap_features = bootstrap_features
        self.oob_score = oob_score
        self.warm_start = warm_start
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose


class Boosting(Stages, OverTrees):
    _takes = frozenset({"sparse"})

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """Fits the rounds."""
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X, dtype=np.float64, ensure_non_negative=True)
        return self._fit(X, y, sample_weight)

    def _check(self, X, y, **more):
        return validate_data(self, X, y, accept_sparse=["csr", "csc"], ensure_2d=True, dtype=np.float32, y_numeric=not is_classifier(self))

    def _input(self, X, check_input=True):
        check_is_fitted(self)
        # Its trees take NaN, so Blood would too.
        return validate_data(self, X, dtype=FLOATS, accept_sparse="csr", reset=False)

    @property
    def feature_importances_(self) -> np.ndarray:
        """How much every feature lowers the impurity, as shares of 1."""
        if not hasattr(self, "_model"):
            raise ValueError("Estimator not fitted, call `fit` before `feature_importances_`.")
        return self._model.fact("feature_importances_")

    def staged_score(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None):
        """The score after every round, one round at a time."""
        for p in self.staged_predict(X):
            yield (accuracy_score if is_classifier(self) else r2_score)(y, p, sample_weight=sample_weight)


class AdaBoostClassifier(Boosting, Votes):
    """Small trees one after the other, each with more weight on the rows that the last ones got wrong.

    Parameters
    ----------
    estimator : default=None
        The model to fit repeatedly. Only estimators of this package; None takes the usual one.
    n_estimators : default=50
        Number of trees or rounds.
    learning_rate : default=1.0
        Factor on the step of every round or row, or the name of its schedule.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    algorithm : default='deprecated'
        Old parameter without effect. "SAMME.R" is an error.
    """

    _parameter_constraints: dict = {
        "estimator": [HasMethods(["fit", "predict"]), None],
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "learning_rate": [Interval(Real, 0, None, closed="neither")],
        "random_state": ["random_state"],
        "algorithm": [StrOptions({"SAMME", "SAMME.R"}), Hidden(StrOptions({"deprecated"}))],
    }

    def __init__(
        self,
        estimator: Any = None,
        *,
        n_estimators: int = 50,
        learning_rate: float = 1.0,
        random_state: int | np.random.RandomState | None = None,
        algorithm: Literal["SAMME", "SAMME.R", "deprecated"] = "deprecated",
    ) -> None:
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.algorithm = algorithm

    _depth = 1

    def _params(self):
        out = super()._params()
        if _compat.is_set(out.pop("algorithm", "deprecated")):
            if self.algorithm == "SAMME.R":
                raise ValueError('AdaBoostClassifier(algorithm="SAMME.R") no longer exists: leave algorithm out. The rounds are then those of "SAMME".')
            _compat.old((1, 6), 'algorithm="SAMME"', "leave it out, it is the only one")
        return out

    def decision_function(self, X: MatrixLike) -> np.ndarray:
        """Weighted votes: one number per row with two classes, otherwise one per class."""
        out = self._ask(X, "decision")
        return out[:, 0] if len(self.classes_) == 2 else out

    def staged_decision_function(self, X: MatrixLike):
        """Weighted votes after every round, one round at a time."""
        for p in self._stages(X, "decision"):
            yield p[:, 0] if len(self.classes_) == 2 else p

    def staged_predict_proba(self, X: MatrixLike):
        """Probabilities after every round, one round at a time."""
        yield from self._stages(X, "proba")


class AdaBoostRegressor(Boosting, Values):
    """Small trees one after the other, each on a sample with more of the rows that the last ones got wrong.

    Parameters
    ----------
    estimator : default=None
        The model to fit repeatedly. Only estimators of this package; None takes the usual one.
    n_estimators : default=50
        Number of trees or rounds.
    learning_rate : default=1.0
        Factor on the step of every round or row, or the name of its schedule.
    loss : default='linear'
        The loss to minimize.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    """

    _parameter_constraints: dict = {
        "estimator": [HasMethods(["fit", "predict"]), None],
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "learning_rate": [Interval(Real, 0, None, closed="neither")],
        "loss": [StrOptions({"exponential", "linear", "square"})],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        estimator: Any = None,
        *,
        n_estimators: int = 50,
        learning_rate: float = 1.0,
        loss: Literal["exponential", "linear", "square"] = "linear",
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.estimator = estimator
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.loss = loss
        self.random_state = random_state

    _depth = 3
