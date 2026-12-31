"""What all estimators share: from numpy, scipy and pandas to Blood and back.

Input is checked with scikit-learn's own helpers, and its exceptions and warnings are raised. Nothing here computes a result or calls a solver of scikit-learn.
"""

from __future__ import annotations

import functools
import inspect
import numbers
import warnings
from typing import TYPE_CHECKING, Any, Callable, TypeAlias

import numpy as np
import scipy.sparse as sp
from scipy.linalg import LinAlgWarning
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, is_classifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import get_scorer, get_scorer_names
from sklearn.model_selection import check_cv
from sklearn.utils import check_array
from sklearn.utils.metadata_routing import MetadataRouter, MethodMapping, process_routing
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import _check_sample_weight, check_is_fitted, column_or_1d, validate_data

from . import _backend, _learn, _threads

try:
    from sklearn.utils._metadata_requests import _raise_for_params, _routing_enabled
except ImportError:  # pragma: no cover
    from sklearn.utils.metadata_routing import _raise_for_params, _routing_enabled

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    MatrixLike: TypeAlias = ArrayLike | sp.sparray | sp.spmatrix

PACKAGE = __name__.partition(".")[0]
FLOATS = [np.float64, np.float32]
# Parameters that do not reach Blood, because they cannot change a result.
QUIET = {"copy_X", "copy", "n_jobs", "verbose", "warm_start"}
# What Blood says when an iteration ended before its goal.
EARLY = ("converge", "Regressors in active set degenerate", "ended prematurely")
# How its messages about NaN, infinity and too large numbers in X begin.
NOT_FINITE = ("the data contains ", "Input X contains", "missing values are not")


def text(v) -> str:
    """A parameter value as Blood reads it."""
    if isinstance(v, (np.ndarray, list, tuple)):
        # Numbers in a list get a point, so that a list with one number is not a count.
        return ",".join(text(float(x) if isinstance(x, numbers.Real) else x) for x in np.ravel(v))
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, numbers.Integral):
        return str(int(v))
    if isinstance(v, numbers.Real):
        return repr(float(v))
    return str(v)


def seed_of(random_state) -> int:
    if isinstance(random_state, numbers.Integral):
        return int(random_state)
    rs = np.random.mtrand._rand if random_state is None else random_state
    return int(rs.randint(2**31 - 1))


def refuse(name: str, parameter: str, value, why: str = "") -> NotImplementedError:
    """The error for something that only scikit-learn's class can do."""
    value = value if isinstance(value, str) else getattr(value, "__qualname__", None) or repr(value)
    return NotImplementedError(f"{PACKAGE}'s {name} does not support {parameter}={value}{why and ': ' + why}. scikit-learn's {name} does.")


def only_ours(name: str, parameter: str, inner, kind: type) -> None:
    """Refuses an estimator that Blood does not know: one of another library, or a subclass that may have been changed."""
    if not isinstance(inner, kind) or public_class(type(inner))[0] is not type(inner):
        cls = type(inner)
        which = {"BaseDecisionTree": "trees", "LinearRegressor": "linear regressors"}.get(kind.__name__, "estimators")
        raise refuse(name, parameter, f"{cls.__module__}.{cls.__qualname__}", f"it takes only the {which} of {PACKAGE}, not even subclasses of them")


def scorer_name(estimator: str, v) -> str | None:
    """The name of a scorer. scikit-learn's own metrics have one; other functions cannot reach Blood."""
    if v is None or isinstance(v, str):
        return v
    if hasattr(v, "_score_func") and not getattr(v, "_kwargs", None):
        for name in get_scorer_names():
            known = get_scorer(name)
            if known._score_func is v._score_func and known._sign == v._sign and not known._kwargs and type(known) is type(v):
                return name
    raise refuse(estimator, "scoring", v, "a Python function cannot run inside the fit, only a named scorer can")


def warn_all(model: _learn.Model) -> None:
    for w in model.text("warnings"):
        kind = LinAlgWarning if "ill-conditioned" in w else ConvergenceWarning if any(part in w for part in EARLY) else UserWarning
        warnings.warn(w, kind)


@functools.lru_cache(maxsize=None)
def _public_class(cls: type) -> tuple[type, tuple[str, ...]]:
    """The class of this package that a class is or comes from, and the names of its parameters. Subclasses of users can have others."""
    ours = next(c for c in cls.__mro__ if c.__module__.partition(".")[0] == PACKAGE)
    return ours, tuple(p for p in inspect.signature(ours).parameters)


# mypy takes no class for hashable.
public_class: Callable[[type], tuple[type, tuple[str, ...]]] = _public_class


class Estimator(BaseEstimator):
    # What it takes, for scikit-learn's tags: "sparse", "nan", "positive" (targets), "outputs" (several targets), "only outputs", "labels" (several labels per row).
    _takes: frozenset[str] = frozenset()
    # Parameters that a class translates itself.
    _apart: tuple[str, ...] = ()
    _dtypes: Any = FLOATS

    def __sklearn_is_fitted__(self) -> bool:
        return "_model" in self.__dict__

    def _tagged(self, tags):
        takes = self._takes
        tags.input_tags.sparse = "sparse" in takes
        tags.input_tags.allow_nan = "nan" in takes
        tags.target_tags.required = True
        tags.target_tags.positive_only = "positive" in takes
        tags.target_tags.multi_output = "outputs" in takes or "only outputs" in takes
        tags.target_tags.single_output = "only outputs" not in takes
        if tags.classifier_tags is not None:
            tags.classifier_tags.multi_label = "labels" in takes
        return tags

    @property
    def _name(self) -> str:
        return public_class(type(self))[0].__name__

    # ---- to Blood ----

    def _params(self) -> dict[str, str]:
        """The parameters as Blood reads them."""
        out = {}
        if getattr(self, "verbose", False):
            warnings.warn("`verbose` has no effect: nothing is printed", UserWarning)
        for k in public_class(type(self))[1]:
            v = getattr(self, k)
            if k in QUIET or k in self._apart or isinstance(v, str) and v in ("deprecated", "warn"):
                continue
            if k == "random_state":
                v = self._seed = seed_of(v)
            elif k == "class_weight":
                v = self._class_weight(v)
            elif k == "scoring":
                v = scorer_name(self._name, v)
            elif k == "cv" and not (v is None or isinstance(v, numbers.Integral)):
                v = None  # the folds go with the data
            out[k] = text(v)
        return out

    def _class_weight(self, v):
        if v is None or isinstance(v, str):
            return v
        parts = []
        for w, classes in zip(v if isinstance(v, (list, tuple)) else [v], self._class_lists):
            codes = {c: i for i, c in enumerate(classes)}
            # Labels that do not occur get codes that do not occur.
            parts.append(",".join(f"{codes.get(c, 10**6 + i)}:{text(x)}" for i, (c, x) in enumerate(w.items())))
        return ";".join(parts)

    def _checks(self) -> dict:
        """How `validate_data` is to look at X."""
        tags = self.__sklearn_tags__().input_tags
        return dict(accept_sparse=["csr", "csc", "coo"] if tags.sparse else False, dtype=self._dtypes, ensure_all_finite="allow-nan" if tags.allow_nan else True)

    def _check(self, X, y, **more):
        return validate_data(self, X, y, multi_output=self._several(), y_numeric=not is_classifier(self), **self._checks(), **more)

    def _several(self) -> bool:
        """Whether y may have two dimensions."""
        return bool(self._takes & {"outputs", "only outputs", "labels"})

    def _encode(self, y):
        """Class numbers for labels, one column per target."""
        check_classification_targets(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = column_or_1d(y, warn=True)
        columns = [y] if y.ndim == 1 else list(y.T)
        self._class_lists, codes = zip(*(np.unique(c, return_inverse=True) for c in columns))
        return np.column_stack([c.ravel() for c in codes])

    def _fit(self, X, y, sample_weight=None, init=None, split=None) -> Self:
        self._validate_params()
        X, y = self._check(X, y)
        self._flat = y.ndim == 1
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X, dtype=X.dtype)
        self._send(X, y, sample_weight, init, self._folds(X, y, split))
        return self

    def _data(self, X, y, sample_weight=None, init=None, folds=()) -> _learn.Data:
        """The data as Blood takes them; classes get numbers."""
        if is_classifier(self):
            y = self._encode(y)
            self._flat = y.shape[1] == 1
        elif y.ndim == 1:
            y = y[:, None]
        d = _learn.Data(X)
        d.set("y", y, y.shape[1])
        if sample_weight is not None:
            d.set("weight", sample_weight)
        if init is not None:
            d.set("init", init)
        for train, test in folds:
            d.set("fold", np.concatenate([train, test]), len(train))
        return d

    def _send(self, X, y, sample_weight=None, init=None, folds=()) -> None:
        """Fits checked data."""
        d = self._data(X, y, sample_weight, init, folds)
        self._dtype = X.dtype
        self._model = _learn.Model(self._name, self._params(), d, self._old(), _threads.count(getattr(self, "n_jobs", None)), self._blas())
        self._receive()

    def _old(self):
        """The model that `warm_start` continues."""

    def _folds(self, X, y, split=None):
        cv = getattr(self, "cv", None)
        if cv is None or isinstance(cv, numbers.Integral):
            return []
        return list(cv.split(X, y, **(split or {}))) if hasattr(cv, "split") else list(cv)

    # ---- from Blood ----

    def _receive(self) -> None:
        warn_all(self._model)
        for name in self._model.text("facts"):
            self._store(name, self._model.fact(name))
        if is_classifier(self):
            self.classes_ = self._class_lists[0] if self._flat else list(self._class_lists)
        if "coef_" in self.__dict__:
            self._seen = (np.array(self.coef_), np.array(self.intercept_))

    def _store(self, name: str, v) -> None:
        """Keeps a fitted attribute with scikit-learn's type and shape."""
        if name.startswith("solver_"):
            name, v = "solver_", name[7:]
        elif np.ndim(v) == 0 and isinstance(v, np.ndarray):
            v = v[()]
        setattr(self, name, v)

    def _input(self, X):
        """X for a prediction. Blood looks for NaN and infinity where it reads the values anyway, see `_heard`."""
        check_is_fitted(self)
        return validate_data(self, X, reset=False, **{**self._checks(), "dtype": FLOATS, "ensure_all_finite": False})

    def _finite(self, X):
        """Raises scikit-learn's error if X has values that the model does not take."""
        check_array(X, accept_sparse=True, dtype=None if self._dtypes is FLOATS else self._dtypes, input_name="X", estimator=self)

    def _heard(self, X, call, *arguments):
        """Calls Blood. Its complaint about values in X becomes scikit-learn's."""
        try:
            return call(X, *arguments)
        except ValueError as e:
            if str(e).startswith(NOT_FINITE):
                self._finite(X)
            raise

    def _predict(self, X, kind):
        """An answer of the model for X as `_input` gives it."""
        if X.shape[0] * X.shape[1] < 10000:
            return self._heard(X, self._model.predict, kind)
        return self._heard(X, self._model.predict, kind, _threads.count(getattr(self, "n_jobs", None)), self._blas())

    def _blas(self):
        """Who multiplies matrices. Trees have none to multiply."""
        return _backend.OURS

    def _ask(self, X, kind):
        X = self._input(X)
        self._write_back()
        out = self._predict(X, kind)
        if X.dtype == np.float32 and "coef_" in self.__dict__:
            out = out.astype(np.result_type(X.dtype, self.coef_.dtype, getattr(self.intercept_, "dtype", X.dtype)))
        return out

    def _write_back(self) -> None:
        """Tells Blood about coefficients that the caller has replaced or changed."""
        if "coef_" not in self.__dict__:
            return
        coef = self.coef_.toarray() if sp.issparse(self.coef_) else np.asarray(self.coef_)
        intercept = np.asarray(self.intercept_)
        seen = self.__dict__.get("_seen")
        if seen is not None and np.array_equal(coef, seen[0]) and np.array_equal(intercept, seen[1]):
            return
        rows = np.atleast_2d(coef)
        self._model = self._model.with_coefficients(rows, np.broadcast_to(np.ravel(intercept), len(rows)))
        self._seen = (np.array(coef), np.array(intercept))

    def _labels(self, codes):
        out = [self._class_lists[t][codes[:, t].astype(np.intp)] for t in range(codes.shape[1])]
        return out[0] if self._flat else np.column_stack(out)


class Regressor(RegressorMixin, Estimator):
    def __sklearn_tags__(self):
        return self._tagged(super().__sklearn_tags__())

    def predict(self, X: MatrixLike) -> np.ndarray:
        """Predicted values, one row per row of X."""
        out = self._ask(X, "predict")
        return out[:, 0] if self._flat else out


class Classifier(ClassifierMixin, Estimator):
    def __sklearn_tags__(self):
        return self._tagged(super().__sklearn_tags__())

    def predict(self, X: MatrixLike) -> np.ndarray:
        """Predicted classes, one per row of X."""
        return self._labels(self._ask(X, "predict"))


class WithFolds(Estimator):
    """For estimators with `cv`: with metadata routing, the splitter gets what `fit` is given for it, such as `groups`."""

    def get_metadata_routing(self):
        """The metadata that this estimator and its splitter take."""
        mapping = MethodMapping().add(caller="fit", callee="split")
        return MetadataRouter(owner=self).add_self_request(self).add(splitter=check_cv(self.cv), method_mapping=mapping)

    def _split_params(self, params, **own):
        _raise_for_params(params, self, "fit")
        return process_routing(self, "fit", **own, **params).splitter.split if _routing_enabled() else None


class Linear(Estimator):
    def _blas(self):
        return _backend.current()


class LinearRegressor(Linear, Regressor):
    _integers: frozenset[str] = frozenset({"n_iter_", "rank_"})
    # Attributes that have 32 bits if X has.
    _narrow: frozenset[str] = frozenset({"coef_", "intercept_", "cv_results_"})

    def _input(self, X):
        """Predictions take sparse rows even where `fit` wants dense ones, as in scikit-learn."""
        check_is_fitted(self)
        return validate_data(self, X, reset=False, accept_sparse=["csr", "csc", "coo"], dtype=FLOATS, ensure_all_finite=False)

    def _store(self, name, v):
        if name == "coef_":
            v = v[0] if self._flat else v
        if name == "intercept_":
            if not getattr(self, "fit_intercept", True):
                v = 0.0
            elif self._flat:
                v = v[0]
        if name in self._narrow and self._dtype == np.float32 and type(v) is not float:
            v = v.astype(np.float32)
        if name in self._integers:
            v = v.astype(np.int32) if np.ndim(v) else int(v)
        super()._store(name, v)


class LinearClassifier(Linear, Classifier):
    def _store(self, name, v):
        if name == "intercept_" and not self.fit_intercept:
            v = self._no_intercept(v)
        if name in ("coef_", "intercept_") and self._dtype == np.float32:
            v = np.asarray(v, dtype=np.float32)
        if name == "n_iter_":
            v = v.astype(np.int32)
        super()._store(name, v)

    @staticmethod
    def _no_intercept(v):
        return v

    def decision_function(self, X: MatrixLike) -> np.ndarray:
        """Signed distances from the separating planes: one per row with two classes, otherwise one per class."""
        out = self._ask(X, "decision")
        return out[:, 0] if out.shape[1] == 1 else out


class Sparsify(Estimator):
    """Classifiers whose `coef_` may be stored as a sparse matrix."""

    coef_: Any

    def sparsify(self) -> Self:
        """Turns `coef_` into a sparse matrix."""
        check_is_fitted(self)
        self.coef_ = sp.csr_matrix(self.coef_)
        return self

    def densify(self) -> Self:
        """Turns `coef_` back into an array."""
        check_is_fitted(self)
        if sp.issparse(self.coef_):
            self.coef_ = self.coef_.toarray()
        return self
