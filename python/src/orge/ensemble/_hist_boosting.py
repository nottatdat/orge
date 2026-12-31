"""Gradient boosting on histograms."""

from __future__ import annotations

from numbers import Integral, Real
from typing import TYPE_CHECKING, Callable, Literal

import numpy as np
from sklearn.utils._param_validation import Interval, RealNotInt, StrOptions
from sklearn.utils.validation import _check_monotonic_cst, _check_sample_weight, _check_y, _num_samples, check_consistent_length, check_is_fitted, validate_data

from .._categories import Codes, categorical_columns
from .._estimator import FLOATS, Estimator
from ._boosting import BoostClassifier, BoostRegressor

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike


class Hist(Estimator):
    _takes = frozenset({"nan"})
    _apart = ("interaction_cst",)
    _codes: Codes | None = None

    def fit(
        self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None, *, X_val: MatrixLike | None = None, y_val: ArrayLike | None = None,
        sample_weight_val: ArrayLike | None = None
    ) -> Self:
        """Fits the rounds. `X_val` and `y_val` are for early stopping."""
        self._validate_params()
        X = self._columns(X, True)
        y = _check_y(y, estimator=self)
        check_consistent_length(X, y)
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X, dtype=np.float64)
        folds = []
        if X_val is not None or y_val is not None:
            if y_val is None:
                raise ValueError("X_val is provided, but y_val was not provided.")
            if X_val is None:
                raise ValueError("y_val is provided, but X_val was not provided.")
            X_val = self._columns(X_val, False)
            y_val = _check_y(y_val, estimator=self)
            check_consistent_length(X_val, y_val)
            if self.early_stopping is False:
                raise ValueError(
                    "X_val and y_val are passed to fit while at the same time early_stopping is False. When passing X_val and y_val to fit,"
                    "early_stopping should be set to either 'auto' or True."
                )
            n, m = _num_samples(X), _num_samples(X_val)
            if sample_weight is not None or sample_weight_val is not None:
                own = _check_sample_weight(sample_weight_val, X_val, dtype=np.float64)
                sample_weight = np.concatenate([np.ones(n) if sample_weight is None else sample_weight, own])
            X, y = np.vstack([X, X_val]), np.concatenate([y, y_val])
            folds = [(np.arange(n), np.arange(n, n + m))]
        self._flat = True
        self._send(X, y, sample_weight, folds=folds)
        return self

    def _columns(self, X, reset):
        """The data with codes for categories."""
        if reset:
            mask = categorical_columns(X, self.categorical_features)
            self._codes = None
            if mask is not None:
                validate_data(self, X, reset=True, skip_check_array=True)
                self._codes = Codes(X, mask, np.float32)
                self._check_counts()
                return self._codes.take_first()
        elif self._codes is not None:
            validate_data(self, X, reset=False, skip_check_array=True)
            return self._codes(X)
        return validate_data(self, X, reset=reset, dtype=FLOATS, ensure_all_finite=False)

    def _check_counts(self):
        for i, n in enumerate(self._codes.counts):
            if n > self.max_bins:
                name = repr(self.feature_names_in_[i]) if hasattr(self, "feature_names_in_") else f"at index {i}"
                raise ValueError(f"Categorical feature {name} is expected to have a cardinality <= {self.max_bins} but actually has a cardinality of {n}.")

    @property
    def is_categorical_(self):
        """The mask of the columns with categories, or None."""
        check_is_fitted(self)
        return self._codes and self._codes.mask

    def _params(self):
        out = super()._params()
        out["categorical_features"] = "None" if self._codes is None else ",".join(str(i) for i in np.flatnonzero(self._codes.mask))
        signs = _check_monotonic_cst(self, self.monotonic_cst)
        out["monotonic_cst"] = "None" if self.monotonic_cst is None else ",".join(str(v) for v in signs)
        cst = self.interaction_cst
        if cst is not None and not isinstance(cst, str):
            try:
                cst = ";".join(",".join(str(v) for v in group) for group in cst)
            except TypeError:
                raise ValueError(f"Interaction constraints must be a sequence of tuples or lists, got: {self.interaction_cst!r}.") from None
        out["interaction_cst"] = str(cst)
        return out

    def _input(self, X):
        check_is_fitted(self)
        return self._columns(X, False)

    def _store(self, name, v):
        if name in ("n_iter_", "n_trees_per_iteration_"):
            v = int(v)
        if name == "do_early_stopping_":
            v = bool(v)
        super()._store(name, v)


class HistGradientBoostingClassifier(Hist, BoostClassifier):
    """Fast gradient boosting for classes: values are put into at most 255 bins, and missing ones get their own.

    Parameters
    ----------
    loss : default='log_loss'
        The loss to minimize.
    learning_rate : default=0.1
        Factor on the step of every round or row, or the name of its schedule.
    max_iter : default=100
        Most iterations, passes over the data or rounds.
    max_leaf_nodes : default=31
        Most leaves of a tree, best splits first; None has no limit.
    max_depth : default=None
        Most levels of a tree; None has no limit.
    min_samples_leaf : default=20
        Fewest rows of a leaf: a number or a share.
    l2_regularization : default=0.0
        L2 penalty on the values of the leaves.
    max_features : default=1.0
        Features to look at for a split, or to give to a model: a number, a share, "sqrt", "log2" or all.
    max_bins : default=255
        Most bins for the values of a feature, without the one for missing values.
    categorical_features : default='from_dtype'
        Features that hold categories: a mask, positions or column names; "from_dtype" takes the categorical columns of a table.
    monotonic_cst : default=None
        For every feature 1 (predictions may only rise with it), -1 (only fall) or 0.
    interaction_cst : default=None
        Groups of features that may appear together on a path of a tree.
    warm_start : default=False
        Continue from the last fit.
    early_stopping : default='auto'
        Stop when the score on rows held out no longer improves.
    scoring : default='loss'
        Name of the score to choose by. Python functions are not supported.
    validation_fraction : default=0.1
        Share of the rows to hold out for early stopping.
    n_iter_no_change : default=10
        Rounds without improvement before stopping.
    tol : default=1e-07
        When to stop: the change or error that is small enough.
    verbose : default=0
        Has no effect: nothing is printed.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    class_weight : default=None
        Weight of every class: a dict, None for equal ones, or "balanced" for weights against their frequency.
    """

    _parameter_constraints: dict = {
        "loss": [StrOptions({"log_loss"})],
        "learning_rate": [Interval(Real, 0, None, closed="neither")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "max_leaf_nodes": [Interval(Integral, 2, None, closed="left"), None],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left")],
        "l2_regularization": [Interval(Real, 0, None, closed="left")],
        "max_features": [Interval(RealNotInt, 0, 1, closed="right")],
        "max_bins": [Interval(Integral, 2, 255, closed="both")],
        "categorical_features": ["array-like", StrOptions({"from_dtype"}), None],
        "monotonic_cst": ["array-like", dict, None],
        "interaction_cst": [list, tuple, StrOptions({"no_interactions", "pairwise"}), None],
        "warm_start": ["boolean"],
        "early_stopping": [StrOptions({"auto"}), "boolean"],
        "scoring": [str, callable, None],
        "validation_fraction": [Interval(RealNotInt, 0, 1, closed="neither"), Interval(Integral, 1, None, closed="left"), None],
        "n_iter_no_change": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
        "verbose": ["verbose"],
        "random_state": ["random_state"],
        "class_weight": [dict, StrOptions({"balanced"}), None],
    }

    def __init__(
        self,
        loss: Literal["log_loss"] = "log_loss",
        *,
        learning_rate: float = 0.1,
        max_iter: int = 100,
        max_leaf_nodes: int | None = 31,
        max_depth: int | None = None,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        max_features: float = 1.0,
        max_bins: int = 255,
        categorical_features: ArrayLike | Literal["from_dtype"] | None = "from_dtype",
        monotonic_cst: ArrayLike | dict | None = None,
        interaction_cst: list | tuple | Literal["no_interactions", "pairwise"] | None = None,
        warm_start: bool = False,
        early_stopping: Literal["auto"] | bool = "auto",
        scoring: str | Callable | None = "loss",
        validation_fraction: float | int | None = 0.1,
        n_iter_no_change: int = 10,
        tol: float = 1e-07,
        verbose: int | bool = 0,
        random_state: int | np.random.RandomState | None = None,
        class_weight: dict | Literal["balanced"] | None = None,
    ) -> None:
        self.loss = loss
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.max_features = max_features
        self.max_bins = max_bins
        self.categorical_features = categorical_features
        self.monotonic_cst = monotonic_cst
        self.interaction_cst = interaction_cst
        self.warm_start = warm_start
        self.early_stopping = early_stopping
        self.scoring = scoring
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.verbose = verbose
        self.random_state = random_state
        self.class_weight = class_weight

    def staged_decision_function(self, X: MatrixLike):
        """Sums of the trees after every round, one round at a time."""
        for p in self._stages(X, "decision"):
            yield p[:, 0] if p.shape[1] == 1 else p


class HistGradientBoostingRegressor(Hist, BoostRegressor):
    """Fast gradient boosting for numbers: values are put into at most 255 bins, and missing ones get their own.

    Parameters
    ----------
    loss : default='squared_error'
        The loss to minimize.
    quantile : default=None
        The quantile to predict.
    learning_rate : default=0.1
        Factor on the step of every round or row, or the name of its schedule.
    max_iter : default=100
        Most iterations, passes over the data or rounds.
    max_leaf_nodes : default=31
        Most leaves of a tree, best splits first; None has no limit.
    max_depth : default=None
        Most levels of a tree; None has no limit.
    min_samples_leaf : default=20
        Fewest rows of a leaf: a number or a share.
    l2_regularization : default=0.0
        L2 penalty on the values of the leaves.
    max_features : default=1.0
        Features to look at for a split, or to give to a model: a number, a share, "sqrt", "log2" or all.
    max_bins : default=255
        Most bins for the values of a feature, without the one for missing values.
    categorical_features : default='from_dtype'
        Features that hold categories: a mask, positions or column names; "from_dtype" takes the categorical columns of a table.
    monotonic_cst : default=None
        For every feature 1 (predictions may only rise with it), -1 (only fall) or 0.
    interaction_cst : default=None
        Groups of features that may appear together on a path of a tree.
    warm_start : default=False
        Continue from the last fit.
    early_stopping : default='auto'
        Stop when the score on rows held out no longer improves.
    scoring : default='loss'
        Name of the score to choose by. Python functions are not supported.
    validation_fraction : default=0.1
        Share of the rows to hold out for early stopping.
    n_iter_no_change : default=10
        Rounds without improvement before stopping.
    tol : default=1e-07
        When to stop: the change or error that is small enough.
    verbose : default=0
        Has no effect: nothing is printed.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    """

    _parameter_constraints: dict = {
        "loss": [StrOptions({"absolute_error", "gamma", "poisson", "quantile", "squared_error"})],
        "quantile": [Interval(Real, 0, 1, closed="both"), None],
        "learning_rate": [Interval(Real, 0, None, closed="neither")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "max_leaf_nodes": [Interval(Integral, 2, None, closed="left"), None],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left")],
        "l2_regularization": [Interval(Real, 0, None, closed="left")],
        "max_features": [Interval(RealNotInt, 0, 1, closed="right")],
        "max_bins": [Interval(Integral, 2, 255, closed="both")],
        "categorical_features": ["array-like", StrOptions({"from_dtype"}), None],
        "monotonic_cst": ["array-like", dict, None],
        "interaction_cst": [list, tuple, StrOptions({"no_interactions", "pairwise"}), None],
        "warm_start": ["boolean"],
        "early_stopping": [StrOptions({"auto"}), "boolean"],
        "scoring": [str, callable, None],
        "validation_fraction": [Interval(RealNotInt, 0, 1, closed="neither"), Interval(Integral, 1, None, closed="left"), None],
        "n_iter_no_change": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
        "verbose": ["verbose"],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        loss: Literal["absolute_error", "gamma", "poisson", "quantile", "squared_error"] = "squared_error",
        *,
        quantile: float | None = None,
        learning_rate: float = 0.1,
        max_iter: int = 100,
        max_leaf_nodes: int | None = 31,
        max_depth: int | None = None,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        max_features: float = 1.0,
        max_bins: int = 255,
        categorical_features: ArrayLike | Literal["from_dtype"] | None = "from_dtype",
        monotonic_cst: ArrayLike | dict | None = None,
        interaction_cst: list | tuple | Literal["no_interactions", "pairwise"] | None = None,
        warm_start: bool = False,
        early_stopping: Literal["auto"] | bool = "auto",
        scoring: str | Callable | None = "loss",
        validation_fraction: float | int | None = 0.1,
        n_iter_no_change: int = 10,
        tol: float = 1e-07,
        verbose: int | bool = 0,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.loss = loss
        self.quantile = quantile
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.max_features = max_features
        self.max_bins = max_bins
        self.categorical_features = categorical_features
        self.monotonic_cst = monotonic_cst
        self.interaction_cst = interaction_cst
        self.warm_start = warm_start
        self.early_stopping = early_stopping
        self.scoring = scoring
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.tol = tol
        self.verbose = verbose
        self.random_state = random_state
