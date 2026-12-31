"""One decision tree. `tree_` only shows the arrays that Blood gives."""

from __future__ import annotations

import warnings
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import scipy.sparse as sp
from sklearn.base import clone, is_classifier
from sklearn.utils import Bunch, check_array
from sklearn.utils._param_validation import Interval, RealNotInt, StrOptions
from sklearn.utils.validation import _check_n_features, _check_sample_weight, check_is_fitted, validate_data

from .. import _compat, _learn
from .._categories import Codes, categorical_columns
from .._estimator import FLOATS, Classifier, Estimator, Regressor

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike


class Tree:
    """The nodes of a fitted tree under the names of scikit-learn's `tree_`. The arrays are read-only: to change them would not change a prediction."""

    _INTS = frozenset({"children_left", "children_right", "feature", "n_node_samples"})
    _NAMES = _INTS | {"threshold", "impurity", "weighted_n_node_samples", "value", "missing_go_to_left", "split_kind", "max_depth"}

    def __init__(self, model, n_features, class_counts, n_outputs, category_counts=None):
        self._model, self.n_features, self.n_outputs = model, n_features, n_outputs
        self.n_classes = np.asarray(class_counts or [1] * n_outputs, dtype=np.intp)
        self.max_n_classes = int(self.n_classes.max())
        self._n_categories = np.full(n_features, -1, dtype=np.intp) if category_counts is None else category_counts
        self._kept = {}

    def __getattr__(self, name):
        if name not in Tree._NAMES:
            raise AttributeError(f"'Tree' object has no attribute '{name}'")
        if name not in self._kept:
            v = self._model.fact("tree_." + name)
            if name == "value":  # nodes x targets x classes
                ends = np.cumsum(self.n_classes)[:-1]
                v = np.stack([np.pad(c, ((0, 0), (0, self.max_n_classes - c.shape[1]))) for c in np.split(v, ends, axis=1)], axis=1)
            elif name == "max_depth":
                v = int(v)
            elif name in Tree._INTS:
                v = v.astype(np.int64)
            elif name in ("missing_go_to_left", "split_kind"):
                v = v.astype(np.uint8 if name[0] == "m" else np.int8)
            if isinstance(v, np.ndarray):
                v.flags.writeable = False
            self._kept[name] = v
        return self._kept[name]

    def __getstate__(self):
        return {**self.__dict__, "_kept": {}}

    @property
    def node_count(self) -> int:
        return len(self.children_left)

    capacity = node_count

    @property
    def n_leaves(self) -> int:
        return int(np.sum(self.children_left == -1))

    def compute_feature_importances(self, normalize: bool = True) -> np.ndarray:
        """How much every feature lowers the impurity."""
        return self._model.fact("feature_importances_" if normalize else "tree_.importances")

    def _data(self, X):
        if not (isinstance(X, np.ndarray) or sp.issparse(X)):
            raise TypeError("X should be in np.ndarray or sparse format, got %s" % type(X))
        if X.dtype != np.float32:
            raise ValueError("X.dtype should be np.float32, got %s" % X.dtype)
        return X

    def apply(self, X) -> np.ndarray:
        """The leaf of every row."""
        return self._model.predict(self._data(X), "apply")[:, 0].astype(np.int64)

    def decision_path(self, X):
        """The nodes that every row passes, as a sparse matrix of ones."""
        return paths(self._model.predict(self._data(X), "path"), X.shape[0], self.node_count)

    def predict(self, X) -> np.ndarray:
        """The value of the leaf of every row."""
        out = self.value[self.apply(X)]
        return out[:, 0] if self.n_outputs == 1 else out


def paths(pairs, rows, nodes):
    p = pairs.astype(np.int64)
    return _compat.align_sparse(sp.csr_matrix((np.ones(len(p), dtype=np.int64), (p[:, 0], p[:, 1])), shape=(rows, nodes)))


class Trees(Estimator):
    """What single trees and ensembles of trees share."""

    _takes = frozenset({"sparse", "nan", "outputs", "labels"})
    _dtypes = np.float32
    _codes: Codes | None = None

    def _params(self):
        out = super()._params()
        if "oob_score" in out:
            out["oob_score"] = str(bool(self.oob_score))
        if "categorical_features" in out:
            out["categorical_features"] = "None" if self._codes is None else ",".join(str(i) for i in np.flatnonzero(self._codes.mask))
        return out

    def _check(self, X, y, **more):
        mask = categorical_columns(X, getattr(self, "categorical_features", None))
        if mask is None:
            self._codes = None
            X, y = validate_data(self, X, y, multi_output=True, accept_sparse="csc", dtype=np.float32, ensure_all_finite=False)
        else:
            self._refuse_sparse(X)
            validate_data(self, X, y, multi_output=True, reset=True, skip_check_array=True)
            self._codes = Codes(X, mask, np.float32)
            X = self._codes.take_first()
            y = check_array(y, ensure_2d=False, dtype=None, input_name="y", estimator=self)
        self._finite(X)
        return X, y

    def _refuse_sparse(self, X):
        if sp.issparse(X):
            raise NotImplementedError("Categorical features not supported with sparse inputs")

    def _finite(self, X):
        check_array(X, accept_sparse=True, dtype=np.float32, ensure_all_finite=True if sp.issparse(X) else "allow-nan", input_name="X", estimator=self)

    def _targets(self, X, y):
        if sp.issparse(y):
            raise TypeError("sparse targets are not supported")
        return np.atleast_1d(y) if is_classifier(self) else np.atleast_1d(y).astype(np.float64)

    def _send(self, X, y, sample_weight=None, init=None, folds=()):
        super()._send(X, self._targets(X, y), sample_weight, init, folds)

    def _receive(self):
        super()._receive()
        self.n_outputs_ = len(self._class_lists) if is_classifier(self) else self._outputs
        self._describe()

    def _describe(self):
        self._counts = [len(c) for c in self._class_lists] if is_classifier(self) else None
        if self._counts:
            self.n_classes_ = self._counts[0] if self._flat else self._class_counts(self._counts)

    @staticmethod
    def _class_counts(v):
        return list(v)

    def _ready(self, X, y, sample_weight):
        """The checked input."""
        self._validate_params()
        X, y = self._check(X, y)
        self._flat = y.ndim == 1 or y.shape[1] == 1
        self._outputs = 1 if y.ndim == 1 else y.shape[1]
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X)
        return X, y, sample_weight

    def _fit(self, X, y, sample_weight=None, init=None, split=None):
        X, y, sample_weight = self._ready(X, y, sample_weight)
        self._send(X, y, sample_weight, init)
        return self

    def _input(self, X, check_input=True):
        check_is_fitted(self)
        if not check_input:
            _check_n_features(self, X, reset=False)
            return X if self._codes is None else self._codes(X)
        if self._codes is not None:
            self._refuse_sparse(X)
            validate_data(self, X, reset=False, skip_check_array=True)
            X = self._codes(X)
        else:
            X = validate_data(self, X, dtype=FLOATS, accept_sparse="csr", reset=False, ensure_all_finite=False)
        if sp.issparse(X) and (X.indices.dtype != np.intc or X.indptr.dtype != np.intc):
            raise ValueError("No support for np.int64 index based sparse matrices")
        return X

    def _ask(self, X, kind, check_input=True):
        return self._predict(self._input(X, check_input), kind)

    @property
    def feature_importances_(self) -> np.ndarray:
        """How much every feature lowers the impurity, as shares of 1."""
        check_is_fitted(self)
        return self._model.fact("feature_importances_")

    def _store(self, name, v):
        if name != "feature_importances_":
            super()._store(name, int(v) if name == "max_features_" else v)


class Values(Trees, Regressor):
    pass


class Votes(Trees, Classifier):
    def _split(self, p):
        """One array per target."""
        parts = np.split(p, np.cumsum(self._counts)[:-1], axis=1)
        return parts[0] if self._flat else parts

    def predict_proba(self, X: MatrixLike) -> np.ndarray | list[np.ndarray]:
        """Shares of the classes, one column each; for several targets a list."""
        return self._split(self._ask(X, "proba"))

    def predict_log_proba(self, X: MatrixLike) -> np.ndarray | list[np.ndarray]:
        """Logarithms of the shares."""
        return self._split(self._ask(X, "log_proba"))


class BaseDecisionTree(Trees):
    """What all single trees share, for `isinstance`."""

    _mask = None  # of a tree in an ensemble, which gets the codes from there

    @property
    def is_categorical_(self):
        """The mask of the columns with categories, or None."""
        check_is_fitted(self)
        return self._codes.mask if self._codes else self._mask

    @staticmethod
    def _class_counts(v):
        return np.array(v, dtype=np.intp)

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None, check_input: bool = True) -> Self:
        """Grows the tree for one or more targets y."""
        return self._fit(X, y, sample_weight)

    def _describe(self):
        super()._describe()
        self.tree_ = Tree(self._model, self.n_features_in_, self._counts, self.n_outputs_, self._codes and self._codes.counts)

    def _check(self, X, y, **more):
        if sp.issparse(X) and (X.tocsc().indices.dtype != np.intc or X.tocsc().indptr.dtype != np.intc):
            raise ValueError("No support for np.int64 index based sparse matrices")
        return super()._check(X, y)

    def apply(self, X: MatrixLike, check_input: bool = True) -> np.ndarray:
        """The leaf of every row."""
        return self._ask(X, "apply", check_input)[:, 0].astype(np.int64)

    def decision_path(self, X: MatrixLike, check_input: bool = True):
        """The nodes that every row passes, as a sparse matrix of ones."""
        X = self._input(X, check_input)
        return paths(self._predict(X, "path"), X.shape[0], self.tree_.node_count)

    def get_depth(self) -> int:
        """Levels below the root."""
        check_is_fitted(self)
        return self.tree_.max_depth

    def get_n_leaves(self) -> int:
        """Number of leaves."""
        check_is_fitted(self)
        return self.tree_.n_leaves

    def cost_complexity_pruning_path(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Bunch:
        """The values of `ccp_alpha` at which the pruned tree changes, and its impurity for each."""
        self = clone(self).set_params(ccp_alpha=0.0)
        X, y, sample_weight = self._ready(X, y, sample_weight)
        d = self._data(X, self._targets(X, y), sample_weight)
        alphas, impurities = _learn.ask("pruning_path", self._name, self._params(), d)
        return Bunch(ccp_alphas=alphas, impurities=impurities)


class SingleRegressor(BaseDecisionTree, Values):
    def predict(self, X: MatrixLike, check_input: bool = True) -> np.ndarray:
        """Predicted values, one row per row of X."""
        out = self._ask(X, "predict", check_input)
        return out[:, 0] if self._flat else out


class SingleClassifier(BaseDecisionTree, Votes):
    def predict(self, X: MatrixLike, check_input: bool = True) -> np.ndarray:
        """Predicted classes, one row per row of X."""
        return self._labels(self._ask(X, "predict", check_input))

    def predict_proba(self, X: MatrixLike, check_input: bool = True) -> np.ndarray | list[np.ndarray]:
        """Shares of the classes, one column each; for several targets a list."""
        return self._split(self._ask(X, "proba", check_input))


class OldName:
    def _new_name(self):
        if isinstance(self.criterion, str) and self.criterion == "friedman_mse":
            self.criterion = "squared_error"
            _compat.deprecated(
                'Value `"friedman_mse"` for `criterion` is deprecated and will be removed in 1.11. It maps to `"squared_error"` as both were always equivalent. '
                'Use `criterion="squared_error"` to remove this warning.', since=(1, 9)
            )


class DecisionTreeClassifier(SingleClassifier):
    """A tree of questions about single features that ends in a class.

    Parameters
    ----------
    criterion : default='gini'
        What a split or a model is judged by.
    splitter : default='best'
        Best split of every feature, or the best of random ones.
    max_depth : default=None
        Most levels of a tree; None has no limit.
    min_samples_split : default=2
        Fewest rows of a node that may be split: a number or a share.
    min_samples_leaf : default=1
        Fewest rows of a leaf: a number or a share.
    min_weight_fraction_leaf : default=0.0
        Smallest share of the total weight in a leaf.
    max_features : default=None
        Features to look at for a split, or to give to a model: a number, a share, "sqrt", "log2" or all.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    max_leaf_nodes : default=None
        Most leaves of a tree, best splits first; None has no limit.
    min_impurity_decrease : default=0.0
        Split only if the weighted impurity falls by at least this.
    class_weight : default=None
        Weight of every class: a dict, None for equal ones, or "balanced" for weights against their frequency.
    ccp_alpha : default=0.0
        Prune subtrees that gain less than this for every leaf.
    monotonic_cst : default=None
        For every feature 1 (predictions may only rise with it), -1 (only fall) or 0.
    categorical_features : default=None
        Features that hold categories: a mask, positions or column names; "from_dtype" takes the categorical columns of a table.
    """

    _parameter_constraints: dict = {
        "criterion": [StrOptions({"entropy", "gini", "log_loss"})],
        "splitter": [StrOptions({"best", "random"})],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_samples_split": [Interval(Integral, 2, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="neither")],
        "min_weight_fraction_leaf": [Interval(Real, 0.0, 0.5, closed="both")],
        "max_features": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right"), StrOptions({"log2", "sqrt"}), None],
        "random_state": ["random_state"],
        "max_leaf_nodes": [Interval(Integral, 2, None, closed="left"), None],
        "min_impurity_decrease": [Interval(Real, 0.0, None, closed="left")],
        "class_weight": [dict, list, StrOptions({"balanced"}), None],
        "ccp_alpha": [Interval(Real, 0.0, None, closed="left")],
        "monotonic_cst": ["array-like", None],
        "categorical_features": ["array-like", StrOptions({"from_dtype"}), None],
    }

    def __init__(
        self,
        *,
        criterion: Literal["entropy", "gini", "log_loss"] = "gini",
        splitter: Literal["best", "random"] = "best",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["log2", "sqrt"] | None = None,
        random_state: int | np.random.RandomState | None = None,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        class_weight: dict | list | Literal["balanced"] | None = None,
        ccp_alpha: float = 0.0,
        monotonic_cst: ArrayLike | None = None,
        categorical_features: ArrayLike | Literal["from_dtype"] | None = None,
    ) -> None:
        self.criterion = criterion
        self.splitter = splitter
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.class_weight = class_weight
        self.ccp_alpha = ccp_alpha
        self.monotonic_cst = monotonic_cst
        self.categorical_features = categorical_features


class DecisionTreeRegressor(OldName, SingleRegressor):
    """A tree of questions about single features that ends in a value.

    Parameters
    ----------
    criterion : default='squared_error'
        What a split or a model is judged by.
    splitter : default='best'
        Best split of every feature, or the best of random ones.
    max_depth : default=None
        Most levels of a tree; None has no limit.
    min_samples_split : default=2
        Fewest rows of a node that may be split: a number or a share.
    min_samples_leaf : default=1
        Fewest rows of a leaf: a number or a share.
    min_weight_fraction_leaf : default=0.0
        Smallest share of the total weight in a leaf.
    max_features : default=None
        Features to look at for a split, or to give to a model: a number, a share, "sqrt", "log2" or all.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    max_leaf_nodes : default=None
        Most leaves of a tree, best splits first; None has no limit.
    min_impurity_decrease : default=0.0
        Split only if the weighted impurity falls by at least this.
    ccp_alpha : default=0.0
        Prune subtrees that gain less than this for every leaf.
    monotonic_cst : default=None
        For every feature 1 (predictions may only rise with it), -1 (only fall) or 0.
    categorical_features : default=None
        Features that hold categories: a mask, positions or column names; "from_dtype" takes the categorical columns of a table.
    """

    _parameter_constraints: dict = {
        "criterion": [StrOptions({"absolute_error", "poisson", "squared_error"})],
        "splitter": [StrOptions({"best", "random"})],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_samples_split": [Interval(Integral, 2, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="neither")],
        "min_weight_fraction_leaf": [Interval(Real, 0.0, 0.5, closed="both")],
        "max_features": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right"), StrOptions({"log2", "sqrt"}), None],
        "random_state": ["random_state"],
        "max_leaf_nodes": [Interval(Integral, 2, None, closed="left"), None],
        "min_impurity_decrease": [Interval(Real, 0.0, None, closed="left")],
        "ccp_alpha": [Interval(Real, 0.0, None, closed="left")],
        "monotonic_cst": ["array-like", None],
        "categorical_features": ["array-like", StrOptions({"from_dtype"}), None],
    }

    def __init__(
        self,
        *,
        criterion: Literal["absolute_error", "poisson", "squared_error"] = "squared_error",
        splitter: Literal["best", "random"] = "best",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["log2", "sqrt"] | None = None,
        random_state: int | np.random.RandomState | None = None,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        ccp_alpha: float = 0.0,
        monotonic_cst: ArrayLike | None = None,
        categorical_features: ArrayLike | Literal["from_dtype"] | None = None,
    ) -> None:
        self.criterion = criterion
        self.splitter = splitter
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.ccp_alpha = ccp_alpha
        self.monotonic_cst = monotonic_cst
        self.categorical_features = categorical_features
        self._new_name()


class ExtraTreeClassifier(SingleClassifier):
    """A classification tree with random thresholds, made for ensembles.

    Parameters
    ----------
    criterion : default='gini'
        What a split or a model is judged by.
    splitter : default='random'
        Best split of every feature, or the best of random ones.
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
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    max_leaf_nodes : default=None
        Most leaves of a tree, best splits first; None has no limit.
    min_impurity_decrease : default=0.0
        Split only if the weighted impurity falls by at least this.
    class_weight : default=None
        Weight of every class: a dict, None for equal ones, or "balanced" for weights against their frequency.
    ccp_alpha : default=0.0
        Prune subtrees that gain less than this for every leaf.
    monotonic_cst : default=None
        For every feature 1 (predictions may only rise with it), -1 (only fall) or 0.
    categorical_features : default=None
        Features that hold categories: a mask, positions or column names; "from_dtype" takes the categorical columns of a table.
    """

    _parameter_constraints: dict = {
        "criterion": [StrOptions({"entropy", "gini", "log_loss"})],
        "splitter": [StrOptions({"best", "random"})],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_samples_split": [Interval(Integral, 2, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="neither")],
        "min_weight_fraction_leaf": [Interval(Real, 0.0, 0.5, closed="both")],
        "max_features": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right"), StrOptions({"log2", "sqrt"}), None],
        "random_state": ["random_state"],
        "max_leaf_nodes": [Interval(Integral, 2, None, closed="left"), None],
        "min_impurity_decrease": [Interval(Real, 0.0, None, closed="left")],
        "class_weight": [dict, list, StrOptions({"balanced"}), None],
        "ccp_alpha": [Interval(Real, 0.0, None, closed="left")],
        "monotonic_cst": ["array-like", None],
        "categorical_features": ["array-like", StrOptions({"from_dtype"}), None],
    }

    def __init__(
        self,
        *,
        criterion: Literal["entropy", "gini", "log_loss"] = "gini",
        splitter: Literal["best", "random"] = "random",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["log2", "sqrt"] | None = "sqrt",
        random_state: int | np.random.RandomState | None = None,
        max_leaf_nodes: int | None = None,
        min_impurity_decrease: float = 0.0,
        class_weight: dict | list | Literal["balanced"] | None = None,
        ccp_alpha: float = 0.0,
        monotonic_cst: ArrayLike | None = None,
        categorical_features: ArrayLike | Literal["from_dtype"] | None = None,
    ) -> None:
        self.criterion = criterion
        self.splitter = splitter
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.max_leaf_nodes = max_leaf_nodes
        self.min_impurity_decrease = min_impurity_decrease
        self.class_weight = class_weight
        self.ccp_alpha = ccp_alpha
        self.monotonic_cst = monotonic_cst
        self.categorical_features = categorical_features


class ExtraTreeRegressor(OldName, SingleRegressor):
    """A regression tree with random thresholds, made for ensembles.

    Parameters
    ----------
    criterion : default='squared_error'
        What a split or a model is judged by.
    splitter : default='random'
        Best split of every feature, or the best of random ones.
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
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    min_impurity_decrease : default=0.0
        Split only if the weighted impurity falls by at least this.
    max_leaf_nodes : default=None
        Most leaves of a tree, best splits first; None has no limit.
    ccp_alpha : default=0.0
        Prune subtrees that gain less than this for every leaf.
    monotonic_cst : default=None
        For every feature 1 (predictions may only rise with it), -1 (only fall) or 0.
    categorical_features : default=None
        Features that hold categories: a mask, positions or column names; "from_dtype" takes the categorical columns of a table.
    """

    _parameter_constraints: dict = {
        "criterion": [StrOptions({"absolute_error", "poisson", "squared_error"})],
        "splitter": [StrOptions({"best", "random"})],
        "max_depth": [Interval(Integral, 1, None, closed="left"), None],
        "min_samples_split": [Interval(Integral, 2, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right")],
        "min_samples_leaf": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="neither")],
        "min_weight_fraction_leaf": [Interval(Real, 0.0, 0.5, closed="both")],
        "max_features": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0.0, 1.0, closed="right"), StrOptions({"log2", "sqrt"}), None],
        "random_state": ["random_state"],
        "min_impurity_decrease": [Interval(Real, 0.0, None, closed="left")],
        "max_leaf_nodes": [Interval(Integral, 2, None, closed="left"), None],
        "ccp_alpha": [Interval(Real, 0.0, None, closed="left")],
        "monotonic_cst": ["array-like", None],
        "categorical_features": ["array-like", StrOptions({"from_dtype"}), None],
    }

    def __init__(
        self,
        *,
        criterion: Literal["absolute_error", "poisson", "squared_error"] = "squared_error",
        splitter: Literal["best", "random"] = "random",
        max_depth: int | None = None,
        min_samples_split: int | float = 2,
        min_samples_leaf: int | float = 1,
        min_weight_fraction_leaf: float = 0.0,
        max_features: int | float | Literal["log2", "sqrt"] | None = 1.0,
        random_state: int | np.random.RandomState | None = None,
        min_impurity_decrease: float = 0.0,
        max_leaf_nodes: int | None = None,
        ccp_alpha: float = 0.0,
        monotonic_cst: ArrayLike | None = None,
        categorical_features: ArrayLike | Literal["from_dtype"] | None = None,
    ) -> None:
        self.criterion = criterion
        self.splitter = splitter
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_weight_fraction_leaf = min_weight_fraction_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.min_impurity_decrease = min_impurity_decrease
        self.max_leaf_nodes = max_leaf_nodes
        self.ccp_alpha = ccp_alpha
        self.monotonic_cst = monotonic_cst
        self.categorical_features = categorical_features
        self._new_name()
