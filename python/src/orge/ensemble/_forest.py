"""Random forests and extra-trees."""

from __future__ import annotations

import warnings
from numbers import Integral, Real
from typing import TYPE_CHECKING, Callable, Literal

import numpy as np
import scipy.sparse as sp
from sklearn.base import is_classifier
from sklearn.exceptions import DataConversionWarning
from sklearn.utils._param_validation import Interval, RealNotInt, StrOptions
from sklearn.utils.validation import check_is_fitted

from .. import tree
from .._categories import categorical_columns
from ..tree._tree import OldName, Values, Votes, paths
from ._parts import Draws, Parts

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike


class Forest(Draws, Parts):
    _tree: type

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """Grows the trees for one or more targets y."""
        return self._fit(X, y, sample_weight)

    @property
    def is_categorical_(self):
        """The mask of the columns with categories, or None."""
        check_is_fitted(self)
        return self._codes and self._codes.mask

    @property
    def estimator(self):
        """The kind of tree that the forest is made of."""
        return self._tree()

    def _part_class(self):
        params = self.get_params(deep=False)
        if is_classifier(self):
            params["class_weight"] = None
        return self._tree, params

    def _receive(self):
        super()._receive()
        self.estimator_ = self.estimator

    def _old(self):
        if not (self.warm_start and hasattr(self, "_model")):
            return None
        if is_classifier(self) and isinstance(self.class_weight, str):
            warnings.warn("class_weight presets are not recommended for warm_start if the fitted data differs from the full dataset.")
        return self._model

    def _check(self, X, y, **more):
        if sp.issparse(y):
            raise ValueError("sparse multilabel-indicator for y is not supported.")
        if self.warm_start and hasattr(self, "_model") and categorical_columns(X, self.categorical_features) is not None:
            raise ValueError("warm_start is not supported with categorical features. Refitting would re-encode categories.")
        X, y = super()._check(X, y)
        if y.ndim == 2 and y.shape[1] == 1:
            warnings.warn(
                "A column-vector y was passed when a 1d array was expected. Please change the shape of y to (n_samples,), for example using ravel().", DataConversionWarning, stacklevel=2
            )
        return X, y

    def _send(self, X, y, sample_weight=None, init=None, folds=()):
        old = self.__dict__.get("_model")
        super()._send(X, y, sample_weight, init, folds)
        if callable(self.oob_score) and old is not self._model:
            if is_classifier(self):
                self.oob_score_ = self.oob_score(self._encode(y), np.argmax(self.oob_decision_function_, axis=1))
            else:
                self.oob_score_ = self.oob_score(y.reshape(len(y), -1), self.oob_prediction_)

    def _store(self, name, v):
        if name == "oob_prediction_" and self._flat:
            v = v[:, 0]
        if name == "oob_decision_function_" and not self._flat:
            v = np.stack(np.split(v, len(self._class_lists), axis=1), axis=2)
        super()._store(name, v)

    def apply(self, X: MatrixLike) -> np.ndarray:
        """The leaf of every row in every tree."""
        return self._ask(X, "apply").astype(np.int64)

    def decision_path(self, X: MatrixLike):
        """The nodes that every row passes, as a sparse matrix of ones, and the first column of every tree."""
        X = self._input(X)
        ends = np.cumsum([0] + [e.tree_.node_count for e in self.estimators_])
        return paths(self._predict(X, "path"), X.shape[0], ends[-1]), ends


class RandomForestClassifier(Forest, Votes):
    """Classification trees on random samples of the rows, with random features at every split.

    Parameters
    ----------
    n_estimators : default=100
        Number of trees or rounds.
    criterion : default='gini'
        What a split or a model is judged by.
    max_depth : default=None
        Most levels of a tree; None has no limit.
    min_samples_split : default=2
        Fewest rows of a node that may be split: a number or a share.
    min_samples_leaf : default=1
        Fewest rows of a leaf: a number or a share.
    min_weight_fraction_leaf : default=0.0
        Smallest share of the total weight in a leaf.
    max_features : default='sqrt'
        Features to look at for a split, or to give to a model: a number, a share, "sqrt", "log2" or all.
    max_leaf_nodes : default=None
        Most leaves of a tree, best splits first; None has no limit.
    min_impurity_decrease : default=0.0
        Split only if the weighted impurity falls by at least this.
    bootstrap : default=True
        Draw the rows of every tree with replacement; otherwise see `max_samples`.
    oob_score : default=False
        Score the model on the rows that a tree did not draw.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    verbose : default=0
        Has no effect: nothing is printed.
    warm_start : default=False
        Continue from the last fit.
    class_weight : default=None
        Weight of every class: a dict, None for equal ones, or "balanced" for weights against their frequency.
    ccp_alpha : default=0.0
        Prune subtrees that gain less than this for every leaf.
    max_samples : default=None
        Rows to draw for every tree: a number or a share; None for as many as there are.
    monotonic_cst : default=None
        For every feature 1 (predictions may only rise with it), -1 (only fall) or 0.
    categorical_features : default=None
        Features that hold categories: a mask, positions or column names; "from_dtype" takes the categorical columns of a table.
    """

    _parameter_constraints: dict = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "criterion": [StrOptions({"entropy", "gini", "log_loss"})],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_samples_split": [Interval(Integral, 2, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="neither")],
        "min_weight_fraction_leaf": [Interval(Real, 0.0, 0.5, closed="both")],
        "max_features": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right"), StrOptions({"log2", "sqrt"}), None],
        "max_leaf_nodes": [Interval(Integral, 2, None, closed="left"), None],
        "min_impurity_decrease": [Interval(Real, 0.0, None, closed="left")],
        "bootstrap": ["boolean"],
        "oob_score": ["boolean", callable],
        "n_jobs": [Integral, None],
        "random_state": ["random_state"],
        "verbose": ["verbose"],
        "warm_start": ["boolean"],
        "class_weight": [StrOptions({"balanced", "balanced_subsample"}), dict, list, None],
        "ccp_alpha": [Interval(Real, 0.0, None, closed="left")],
        "max_samples": [None, Interval(RealNotInt, 0.0, None, closed="neither"), Interval(Integral, 1, None, closed="left")],
        "monotonic_cst": ["array-like", None],
        "categorical_features": ["array-like", StrOptions({"from_dtype"}), None],
    }

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        criterion: Literal["entropy", "gini", "log_loss"] = "gini",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["log2", "sqrt"] | None = "sqrt",
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        oob_score: bool | Callable = False,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int | bool = 0,
        warm_start: bool = False,
        class_weight: Literal["balanced", "balanced_subsample"] | dict | list | None = None,
        ccp_alpha: float = 0.0,
        max_samples: float | int | None = None,
        monotonic_cst: ArrayLike | None = None,
        categorical_features: ArrayLike | Literal["from_dtype"] | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.warm_start = warm_start
        self.class_weight = class_weight
        self.ccp_alpha = ccp_alpha
        self.max_samples = max_samples
        self.monotonic_cst = monotonic_cst
        self.categorical_features = categorical_features

    _tree = tree.DecisionTreeClassifier


class RandomForestRegressor(OldName, Forest, Values):
    """Regression trees on random samples of the rows, with random features at every split.

    Parameters
    ----------
    n_estimators : default=100
        Number of trees or rounds.
    criterion : default='squared_error'
        What a split or a model is judged by.
    max_depth : default=None
        Most levels of a tree; None has no limit.
    min_samples_split : default=2
        Fewest rows of a node that may be split: a number or a share.
    min_samples_leaf : default=1
        Fewest rows of a leaf: a number or a share.
    min_weight_fraction_leaf : default=0.0
        Smallest share of the total weight in a leaf.
    max_features : default=1.0
        Features to look at for a split, or to give to a model: a number, a share, "sqrt", "log2" or all.
    max_leaf_nodes : default=None
        Most leaves of a tree, best splits first; None has no limit.
    min_impurity_decrease : default=0.0
        Split only if the weighted impurity falls by at least this.
    bootstrap : default=True
        Draw the rows of every tree with replacement; otherwise see `max_samples`.
    oob_score : default=False
        Score the model on the rows that a tree did not draw.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    verbose : default=0
        Has no effect: nothing is printed.
    warm_start : default=False
        Continue from the last fit.
    ccp_alpha : default=0.0
        Prune subtrees that gain less than this for every leaf.
    max_samples : default=None
        Rows to draw for every tree: a number or a share; None for as many as there are.
    monotonic_cst : default=None
        For every feature 1 (predictions may only rise with it), -1 (only fall) or 0.
    categorical_features : default=None
        Features that hold categories: a mask, positions or column names; "from_dtype" takes the categorical columns of a table.
    """

    _parameter_constraints: dict = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "criterion": [StrOptions({"absolute_error", "poisson", "squared_error"})],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_samples_split": [Interval(Integral, 2, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="neither")],
        "min_weight_fraction_leaf": [Interval(Real, 0.0, 0.5, closed="both")],
        "max_features": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right"), StrOptions({"log2", "sqrt"}), None],
        "max_leaf_nodes": [Interval(Integral, 2, None, closed="left"), None],
        "min_impurity_decrease": [Interval(Real, 0.0, None, closed="left")],
        "bootstrap": ["boolean"],
        "oob_score": ["boolean", callable],
        "n_jobs": [Integral, None],
        "random_state": ["random_state"],
        "verbose": ["verbose"],
        "warm_start": ["boolean"],
        "ccp_alpha": [Interval(Real, 0.0, None, closed="left")],
        "max_samples": [None, Interval(RealNotInt, 0.0, None, closed="neither"), Interval(Integral, 1, None, closed="left")],
        "monotonic_cst": ["array-like", None],
        "categorical_features": ["array-like", StrOptions({"from_dtype"}), None],
    }

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        criterion: Literal["absolute_error", "poisson", "squared_error"] = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["log2", "sqrt"] | None = 1.0,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = True,
        oob_score: bool | Callable = False,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int | bool = 0,
        warm_start: bool = False,
        ccp_alpha: float = 0.0,
        max_samples: float | int | None = None,
        monotonic_cst: ArrayLike | None = None,
        categorical_features: ArrayLike | Literal["from_dtype"] | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.warm_start = warm_start
        self.ccp_alpha = ccp_alpha
        self.max_samples = max_samples
        self.monotonic_cst = monotonic_cst
        self.categorical_features = categorical_features
        self._new_name()

    _tree = tree.DecisionTreeRegressor


class ExtraTreesClassifier(Forest, Votes):
    """Classification trees with random thresholds.

    Parameters
    ----------
    n_estimators : default=100
        Number of trees or rounds.
    criterion : default='gini'
        What a split or a model is judged by.
    max_depth : default=None
        Most levels of a tree; None has no limit.
    min_samples_split : default=2
        Fewest rows of a node that may be split: a number or a share.
    min_samples_leaf : default=1
        Fewest rows of a leaf: a number or a share.
    min_weight_fraction_leaf : default=0.0
        Smallest share of the total weight in a leaf.
    max_features : default='sqrt'
        Features to look at for a split, or to give to a model: a number, a share, "sqrt", "log2" or all.
    max_leaf_nodes : default=None
        Most leaves of a tree, best splits first; None has no limit.
    min_impurity_decrease : default=0.0
        Split only if the weighted impurity falls by at least this.
    bootstrap : default=False
        Draw the rows of every tree with replacement; otherwise see `max_samples`.
    oob_score : default=False
        Score the model on the rows that a tree did not draw.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    verbose : default=0
        Has no effect: nothing is printed.
    warm_start : default=False
        Continue from the last fit.
    class_weight : default=None
        Weight of every class: a dict, None for equal ones, or "balanced" for weights against their frequency.
    ccp_alpha : default=0.0
        Prune subtrees that gain less than this for every leaf.
    max_samples : default=None
        Rows to draw for every tree: a number or a share; None for as many as there are.
    monotonic_cst : default=None
        For every feature 1 (predictions may only rise with it), -1 (only fall) or 0.
    categorical_features : default=None
        Features that hold categories: a mask, positions or column names; "from_dtype" takes the categorical columns of a table.
    """

    _parameter_constraints: dict = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "criterion": [StrOptions({"entropy", "gini", "log_loss"})],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_samples_split": [Interval(Integral, 2, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="neither")],
        "min_weight_fraction_leaf": [Interval(Real, 0.0, 0.5, closed="both")],
        "max_features": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right"), StrOptions({"log2", "sqrt"}), None],
        "max_leaf_nodes": [Interval(Integral, 2, None, closed="left"), None],
        "min_impurity_decrease": [Interval(Real, 0.0, None, closed="left")],
        "bootstrap": ["boolean"],
        "oob_score": ["boolean", callable],
        "n_jobs": [Integral, None],
        "random_state": ["random_state"],
        "verbose": ["verbose"],
        "warm_start": ["boolean"],
        "class_weight": [StrOptions({"balanced", "balanced_subsample"}), dict, list, None],
        "ccp_alpha": [Interval(Real, 0.0, None, closed="left")],
        "max_samples": [None, Interval(RealNotInt, 0.0, None, closed="neither"), Interval(Integral, 1, None, closed="left")],
        "monotonic_cst": ["array-like", None],
        "categorical_features": ["array-like", StrOptions({"from_dtype"}), None],
    }

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        criterion: Literal["entropy", "gini", "log_loss"] = "gini",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["log2", "sqrt"] | None = "sqrt",
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = False,
        oob_score: bool | Callable = False,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int | bool = 0,
        warm_start: bool = False,
        class_weight: Literal["balanced", "balanced_subsample"] | dict | list | None = None,
        ccp_alpha: float = 0.0,
        max_samples: float | int | None = None,
        monotonic_cst: ArrayLike | None = None,
        categorical_features: ArrayLike | Literal["from_dtype"] | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.warm_start = warm_start
        self.class_weight = class_weight
        self.ccp_alpha = ccp_alpha
        self.max_samples = max_samples
        self.monotonic_cst = monotonic_cst
        self.categorical_features = categorical_features

    _tree = tree.ExtraTreeClassifier


class ExtraTreesRegressor(OldName, Forest, Values):
    """Regression trees with random thresholds.

    Parameters
    ----------
    n_estimators : default=100
        Number of trees or rounds.
    criterion : default='squared_error'
        What a split or a model is judged by.
    max_depth : default=None
        Most levels of a tree; None has no limit.
    min_samples_split : default=2
        Fewest rows of a node that may be split: a number or a share.
    min_samples_leaf : default=1
        Fewest rows of a leaf: a number or a share.
    min_weight_fraction_leaf : default=0.0
        Smallest share of the total weight in a leaf.
    max_features : default=1.0
        Features to look at for a split, or to give to a model: a number, a share, "sqrt", "log2" or all.
    max_leaf_nodes : default=None
        Most leaves of a tree, best splits first; None has no limit.
    min_impurity_decrease : default=0.0
        Split only if the weighted impurity falls by at least this.
    bootstrap : default=False
        Draw the rows of every tree with replacement; otherwise see `max_samples`.
    oob_score : default=False
        Score the model on the rows that a tree did not draw.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    verbose : default=0
        Has no effect: nothing is printed.
    warm_start : default=False
        Continue from the last fit.
    ccp_alpha : default=0.0
        Prune subtrees that gain less than this for every leaf.
    max_samples : default=None
        Rows to draw for every tree: a number or a share; None for as many as there are.
    monotonic_cst : default=None
        For every feature 1 (predictions may only rise with it), -1 (only fall) or 0.
    categorical_features : default=None
        Features that hold categories: a mask, positions or column names; "from_dtype" takes the categorical columns of a table.
    """

    _parameter_constraints: dict = {
        "n_estimators": [Interval(Integral, 1, None, closed="left")],
        "criterion": [StrOptions({"absolute_error", "poisson", "squared_error"})],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_samples_split": [Interval(Integral, 2, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="neither")],
        "min_weight_fraction_leaf": [Interval(Real, 0.0, 0.5, closed="both")],
        "max_features": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right"), StrOptions({"log2", "sqrt"}), None],
        "max_leaf_nodes": [Interval(Integral, 2, None, closed="left"), None],
        "min_impurity_decrease": [Interval(Real, 0.0, None, closed="left")],
        "bootstrap": ["boolean"],
        "oob_score": ["boolean", callable],
        "n_jobs": [Integral, None],
        "random_state": ["random_state"],
        "verbose": ["verbose"],
        "warm_start": ["boolean"],
        "ccp_alpha": [Interval(Real, 0.0, None, closed="left")],
        "max_samples": [None, Interval(RealNotInt, 0.0, None, closed="neither"), Interval(Integral, 1, None, closed="left")],
        "monotonic_cst": ["array-like", None],
        "categorical_features": ["array-like", StrOptions({"from_dtype"}), None],
    }

    def __init__(
        self,
        n_estimators: int = 100,
        *,
        criterion: Literal["absolute_error", "poisson", "squared_error"] = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["log2", "sqrt"] | None = 1.0,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        bootstrap: bool = False,
        oob_score: bool | Callable = False,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        verbose: int | bool = 0,
        warm_start: bool = False,
        ccp_alpha: float = 0.0,
        max_samples: float | int | None = None,
        monotonic_cst: ArrayLike | None = None,
        categorical_features: ArrayLike | Literal["from_dtype"] | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.warm_start = warm_start
        self.ccp_alpha = ccp_alpha
        self.max_samples = max_samples
        self.monotonic_cst = monotonic_cst
        self.categorical_features = categorical_features
        self._new_name()

    _tree = tree.ExtraTreeRegressor
