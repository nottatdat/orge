"""Gradient boosting on exact values."""

from __future__ import annotations

from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from sklearn.base import clone, is_classifier
from sklearn.utils._param_validation import HasMethods, Hidden, Interval, RealNotInt, StrOptions
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, column_or_1d, validate_data

from .. import _compat, tree
from .._estimator import FLOATS, Classifier, Estimator, Regressor, only_ours, refuse
from ._parts import Parts, Stages, single

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike


class Boost(Stages):
    """What both kinds of gradient boosting share."""

    _dtypes = np.float32

    def _old(self):
        return self._model if self.warm_start and hasattr(self, "_model") else None

    def _labels(self, codes):
        return self._class_lists[0][codes.ravel().astype(np.intp)]


class BoostClassifier(Boost, Classifier):
    def predict_proba(self, X: MatrixLike) -> np.ndarray:
        """Probabilities of the classes, one column each."""
        return self._ask(X, "proba")

    def staged_predict_proba(self, X: MatrixLike):
        """Probabilities after every round, one round at a time."""
        yield from self._stages(X, "proba")

    def decision_function(self, X: MatrixLike) -> np.ndarray:
        """Sums of the trees before they become probabilities: one per row with two classes, otherwise one per class."""
        out = self._ask(X, "decision")
        return out[:, 0] if out.shape[1] == 1 else out


class BoostRegressor(Boost, Regressor):
    pass


class Gradient(Parts):
    _takes = frozenset({"sparse"})

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None, monitor=None) -> Self:
        """Fits the rounds. `monitor` is not supported."""
        if monitor is not None:
            raise refuse(self._name, "monitor", monitor, "a Python function cannot run inside the fit; use `n_iter_no_change`, or `staged_predict` afterwards")
        return self._fit(X, y, sample_weight)

    def _params(self):
        first = {}
        if not (self.init is None or isinstance(self.init, str)):
            only_ours(self._name, "init", self.init, Estimator)
            init = clone(self.init)
            if is_classifier(self):
                init._class_lists = self._class_lists
            if getattr(init, "categorical_features", None) is not None:
                raise refuse(self._name, "init", init, "its `categorical_features` must be None")
            first = {"init": init._name, **{f"init__{k}": v for k, v in init._params().items()}}
        if self.criterion != "deprecated":
            _compat.deprecated("The parameter `criterion` is deprecated and will be removed in 1.11. It has no effect. Leave it to its default value to avoid this warning.", since=(1, 9))
        out = super()._params()
        out.pop("criterion", None)
        return {**out, **first}

    def _check(self, X, y, **more):
        X, y = validate_data(self, X, y, accept_sparse=["csr", "csc", "coo"], dtype=np.float32, multi_output=True)
        if is_classifier(self):
            check_classification_targets(y)
        y = column_or_1d(y, warn=True)
        return X, y if is_classifier(self) else y.astype(np.float64)

    def _input(self, X):
        check_is_fitted(self)
        # The model in `init` has learned from single precision. For the trees, Blood rounds the numbers itself.
        dtype = FLOATS if self.init is None or isinstance(self.init, str) else np.float32
        return validate_data(self, X, dtype=dtype, order="C", accept_sparse="csr", reset=False, ensure_all_finite=False)

    def _receive(self):
        super()._receive()
        # The parameters that each round was made with, for `estimators_`. A continued fit keeps those of the old rounds.
        rounds = int(self._model.fact("trees")) // self.n_trees_per_iteration_
        old = self.__dict__.get("_settings", []) if self.warm_start else []
        now = {k: v for k, v in self.get_params(deep=False).items() if k != "criterion"}
        self._settings = old[:rounds] + [now] * (rounds - len(old))

    def _store(self, name, v):
        if name == "feature_importances_":
            return
        if name in ("n_estimators_", "max_features_", "n_trees_per_iteration_"):
            v = int(v)
        super()._store(name, v)

    @property
    def feature_importances_(self) -> np.ndarray:
        """How much every feature lowers the loss, as shares of 1."""
        check_is_fitted(self)
        return self._model.fact("feature_importances_")

    def _make(self):
        k = self.n_trees_per_iteration_
        out = np.empty((int(self._model.fact("trees")) // k, k), dtype=object)
        for i in range(out.size):
            out[i // k, i % k] = single(tree.DecisionTreeRegressor, self._settings[i // k], self._model.part(i), self.n_features_in_)
        return out

    def apply(self, X: MatrixLike) -> np.ndarray:
        """The leaf of every row in every tree."""
        out = self._ask(X, "apply")
        return out.reshape(len(out), -1, self.n_trees_per_iteration_) if is_classifier(self) else out


class GradientBoostingClassifier(Gradient, BoostClassifier):
    """Trees one after the other, each on the gradient of the loss of the last ones, for classes.

    Parameters
    ----------
    loss : default='log_loss'
        The loss to minimize.
    learning_rate : default=0.1
        Factor on the step of every round or row, or the name of its schedule.
    n_estimators : default=100
        Number of trees or rounds.
    subsample : default=1.0
        Share of the rows to draw for every round.
    criterion : default='deprecated'
        What a split or a model is judged by.
    min_samples_split : default=2
        Fewest rows of a node that may be split: a number or a share.
    min_samples_leaf : default=1
        Fewest rows of a leaf: a number or a share.
    min_weight_fraction_leaf : default=0.0
        Smallest share of the total weight in a leaf.
    max_depth : default=3
        Most levels of a tree; None has no limit.
    min_impurity_decrease : default=0.0
        Split only if the weighted impurity falls by at least this.
    init : default=None
        The model to start from: None, "zero" or an estimator of this package.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    max_features : default=None
        Features to look at for a split, or to give to a model: a number, a share, "sqrt", "log2" or all.
    verbose : default=0
        Has no effect: nothing is printed.
    max_leaf_nodes : default=None
        Most leaves of a tree, best splits first; None has no limit.
    warm_start : default=False
        Continue from the last fit.
    validation_fraction : default=0.1
        Share of the rows to hold out for early stopping.
    n_iter_no_change : default=None
        Rounds without improvement before stopping.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    ccp_alpha : default=0.0
        Prune subtrees that gain less than this for every leaf.
    """

    _parameter_constraints: dict = {
        "loss": [StrOptions({"exponential", "log_loss"})],
        "learning_rate": [Interval(Real, 0.0, None, closed="left")],
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "subsample": [Interval(Real, 0.0, 1.0, closed="right")],
        "criterion": [StrOptions({"squared_error"}), Hidden(StrOptions({"deprecated", "friedman_mse"}))],
        "min_samples_split": [Interval(Integral, 2, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="neither")],
        "min_weight_fraction_leaf": [Interval(Real, 0.0, 0.5, closed="both")],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_impurity_decrease": [Interval(Real, 0.0, None, closed="left")],
        "init": [StrOptions({"zero"}), None, HasMethods(["fit", "predict_proba"])],
        "random_state": ["random_state"],
        "max_features": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right"), StrOptions({"log2", "sqrt"}), None],
        "verbose": ["verbose"],
        "max_leaf_nodes": [Interval(Integral, 2, None, closed="left"), None],
        "warm_start": ["boolean"],
        "validation_fraction": [Interval(Real, 0.0, 1.0, closed="neither")],
        "n_iter_no_change": [Interval(Integral, 1, None, closed="left"), None],
        "tol": [Interval(Real, 0.0, None, closed="left")],
        "ccp_alpha": [Interval(Real, 0.0, None, closed="left")],
    }

    def __init__(
        self,
        *,
        loss: Literal["exponential", "log_loss"] = "log_loss",
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample: float = 1.0,
        criterion: Literal["squared_error"] | Literal["deprecated"] = "deprecated",
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_depth: int | None = 3,
        min_impurity_decrease: float = 0.0,
        init: Any = None,
        random_state: int | np.random.RandomState | None = None,
        max_features: int | float | Literal["log2", "sqrt"] | None = None,
        verbose: int | bool = 0,
        max_leaf_nodes: int | None = None,
        warm_start: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int | None = None,
        tol: float = 0.0001,
        ccp_alpha: float = 0.0,
    ) -> None:
        self.loss = loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.criterion = criterion
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_depth = max_depth
        self.min_impurity_decrease = min_impurity_decrease
        self.init = init
        self.random_state = random_state
        self.max_features = max_features
        self.verbose = verbose
        self.max_leaf_nodes = max_leaf_nodes
        self.warm_start = warm_start
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.ccp_alpha = ccp_alpha

    def _receive(self):
        super()._receive()
        self.n_classes_ = len(self.classes_)

    def predict_log_proba(self, X: MatrixLike) -> np.ndarray:
        """Logarithms of the probabilities."""
        return self._ask(X, "log_proba")

    def staged_decision_function(self, X: MatrixLike):
        """Sums of the trees after every round, one round at a time."""
        yield from self._stages(X, "decision")


class GradientBoostingRegressor(Gradient, BoostRegressor):
    """Trees one after the other, each on the gradient of the loss of the last ones, for numbers.

    Parameters
    ----------
    loss : default='squared_error'
        The loss to minimize.
    learning_rate : default=0.1
        Factor on the step of every round or row, or the name of its schedule.
    n_estimators : default=100
        Number of trees or rounds.
    subsample : default=1.0
        Share of the rows to draw for every round.
    criterion : default='deprecated'
        What a split or a model is judged by.
    min_samples_split : default=2
        Fewest rows of a node that may be split: a number or a share.
    min_samples_leaf : default=1
        Fewest rows of a leaf: a number or a share.
    min_weight_fraction_leaf : default=0.0
        Smallest share of the total weight in a leaf.
    max_depth : default=3
        Most levels of a tree; None has no limit.
    min_impurity_decrease : default=0.0
        Split only if the weighted impurity falls by at least this.
    init : default=None
        The model to start from: None, "zero" or an estimator of this package.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    max_features : default=None
        Features to look at for a split, or to give to a model: a number, a share, "sqrt", "log2" or all.
    alpha : default=0.9
        Strength of the penalty; 0 means none.
    verbose : default=0
        Has no effect: nothing is printed.
    max_leaf_nodes : default=None
        Most leaves of a tree, best splits first; None has no limit.
    warm_start : default=False
        Continue from the last fit.
    validation_fraction : default=0.1
        Share of the rows to hold out for early stopping.
    n_iter_no_change : default=None
        Rounds without improvement before stopping.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    ccp_alpha : default=0.0
        Prune subtrees that gain less than this for every leaf.
    """

    _parameter_constraints: dict = {
        "loss": [StrOptions({"absolute_error", "huber", "quantile", "squared_error"})],
        "learning_rate": [Interval(Real, 0.0, None, closed="left")],
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "subsample": [Interval(Real, 0.0, 1.0, closed="right")],
        "criterion": [StrOptions({"squared_error"}), Hidden(StrOptions({"deprecated", "friedman_mse"}))],
        "min_samples_split": [Interval(Integral, 2, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="neither")],
        "min_weight_fraction_leaf": [Interval(Real, 0.0, 0.5, closed="both")],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_impurity_decrease": [Interval(Real, 0.0, None, closed="left")],
        "init": [StrOptions({"zero"}), None, HasMethods(["fit", "predict"])],
        "random_state": ["random_state"],
        "max_features": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right"), StrOptions({"log2", "sqrt"}), None],
        "alpha": [Interval(Real, 0.0, 1.0, closed="neither")],
        "verbose": ["verbose"],
        "max_leaf_nodes": [Interval(Integral, 2, None, closed="left"), None],
        "warm_start": ["boolean"],
        "validation_fraction": [Interval(Real, 0.0, 1.0, closed="neither")],
        "n_iter_no_change": [Interval(Integral, 1, None, closed="left"), None],
        "tol": [Interval(Real, 0.0, None, closed="left")],
        "ccp_alpha": [Interval(Real, 0.0, None, closed="left")],
    }

    def __init__(
        self,
        *,
        loss: Literal["absolute_error", "huber", "quantile", "squared_error"] = "squared_error",
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample: float = 1.0,
        criterion: Literal["squared_error"] | Literal["deprecated"] = "deprecated",
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_depth: int | None = 3,
        min_impurity_decrease: float = 0.0,
        init: Any = None,
        random_state: int | np.random.RandomState | None = None,
        max_features: int | float | Literal["log2", "sqrt"] | None = None,
        alpha: float = 0.9,
        verbose: int | bool = 0,
        max_leaf_nodes: int | None = None,
        warm_start: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int | None = None,
        tol: float = 0.0001,
        ccp_alpha: float = 0.0,
    ) -> None:
        self.loss = loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.criterion = criterion
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_depth = max_depth
        self.min_impurity_decrease = min_impurity_decrease
        self.init = init
        self.random_state = random_state
        self.max_features = max_features
        self.alpha = alpha
        self.verbose = verbose
        self.max_leaf_nodes = max_leaf_nodes
        self.warm_start = warm_start
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.ccp_alpha = ccp_alpha
