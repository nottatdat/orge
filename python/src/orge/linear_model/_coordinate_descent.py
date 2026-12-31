"""Lasso, elastic net, their multi-task and cross-validated forms, and the path functions."""

from __future__ import annotations

import numbers
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import scipy.sparse as sp
from sklearn.utils import check_array, check_consistent_length, check_scalar
from sklearn.utils._param_validation import Hidden, Interval, StrOptions
from sklearn.utils.validation import _check_sample_weight, column_or_1d, validate_data

from .. import _backend, _compat, _learn, _threads
from .._compat import align_sparse
from .._estimator import FLOATS, LinearRegressor, WithFolds, seed_of, text, warn_all

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike


def alphas_text(v):
    """A count stays a whole number; penalties are written with a point."""
    return text(v) if isinstance(v, numbers.Integral) else ",".join(repr(float(a)) for a in np.ravel(v))


class Descent(LinearRegressor):
    _together = False  # whether all targets choose the same features

    def _fit(self, X, y, sample_weight=None, init=None, split=None):
        self._validate_params()
        X, y = self._check(X, y)
        self._flat = y.ndim == 1 or (y.shape[1] == 1 and not self._together)
        if isinstance(sample_weight, numbers.Number):
            sample_weight = None
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X, dtype=X.dtype)
        if getattr(self, "warm_start", False) and hasattr(self, "coef_"):
            init = np.ravel(self.coef_)
        self._send(X, y, sample_weight, init, self._folds(X, y, split))
        if not self._together and not self._flat:
            self.n_iter_ = [int(k) for k in self.n_iter_]
        return self


class OnePenalty(Descent):
    _takes = frozenset({"sparse", "outputs"})

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | float | None = None, check_input: bool = True) -> Self:
        """Fits the model to X and one or more targets y."""
        return self._fit(X, y, sample_weight)

    @property
    def sparse_coef_(self):
        """The coefficients as a sparse matrix."""
        return align_sparse(sp.csr_array(np.atleast_2d(self.coef_)))


class Lasso(OnePenalty):
    """Least squares with an L1 penalty, which sets coefficients to zero.

    Parameters
    ----------
    alpha : default=1.0
        Strength of the penalty; 0 means none.
    fit_intercept : default=True
        Fit a constant term.
    precompute : default=False
        Work on the Gram matrix; it may be given.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    max_iter : default=1000
        Most iterations, passes over the data or rounds.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    warm_start : default=False
        Continue from the last fit.
    positive : default=False
        Allow no negative coefficients.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    selection : default='cyclic'
        Order of the coefficients in a pass: "cyclic" or "random".
    """

    _parameter_constraints: dict = {
        "alpha": [Interval(Real, 0, None, closed="left")],
        "fit_intercept": ["boolean"],
        "precompute": ["boolean", "array-like"],
        "copy_X": ["boolean"],
        "max_iter": [Interval(Integral, 1, None, closed="left"), None],
        "tol": [Interval(Real, 0, None, closed="left")],
        "warm_start": ["boolean"],
        "positive": ["boolean"],
        "random_state": ["random_state"],
        "selection": [StrOptions({"cyclic", "random"})],
    }

    def __init__(
        self,
        alpha: float = 1.0,
        *,
        fit_intercept: bool = True,
        precompute: bool | ArrayLike = False,
        copy_X: bool = True,
        max_iter: int | None = 1000,
        tol: float = 0.0001,
        warm_start: bool = False,
        positive: bool = False,
        random_state: int | np.random.RandomState | None = None,
        selection: Literal["cyclic", "random"] = "cyclic",
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.precompute = precompute
        self.copy_X = copy_X
        self.max_iter = max_iter
        self.tol = tol
        self.warm_start = warm_start
        self.positive = positive
        self.random_state = random_state
        self.selection = selection


class ElasticNet(OnePenalty):
    """Least squares with a mixture of L1 and L2 penalties.

    Parameters
    ----------
    alpha : default=1.0
        Strength of the penalty; 0 means none.
    l1_ratio : default=0.5
        Share of the L1 penalty: 0 is ridge, 1 is lasso.
    fit_intercept : default=True
        Fit a constant term.
    precompute : default=False
        Work on the Gram matrix; it may be given.
    max_iter : default=1000
        Most iterations, passes over the data or rounds.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    warm_start : default=False
        Continue from the last fit.
    positive : default=False
        Allow no negative coefficients.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    selection : default='cyclic'
        Order of the coefficients in a pass: "cyclic" or "random".
    """

    _parameter_constraints: dict = {
        "alpha": [Interval(Real, 0, None, closed="left")],
        "l1_ratio": [Interval(Real, 0, 1, closed="both")],
        "fit_intercept": ["boolean"],
        "precompute": ["boolean", "array-like"],
        "max_iter": [Interval(Integral, 1, None, closed="left"), None],
        "copy_X": ["boolean"],
        "tol": [Interval(Real, 0, None, closed="left")],
        "warm_start": ["boolean"],
        "positive": ["boolean"],
        "random_state": ["random_state"],
        "selection": [StrOptions({"cyclic", "random"})],
    }

    def __init__(
        self,
        alpha: float = 1.0,
        *,
        l1_ratio: float = 0.5,
        fit_intercept: bool = True,
        precompute: bool | ArrayLike = False,
        max_iter: int | None = 1000,
        copy_X: bool = True,
        tol: float = 0.0001,
        warm_start: bool = False,
        positive: bool = False,
        random_state: int | np.random.RandomState | None = None,
        selection: Literal["cyclic", "random"] = "cyclic",
    ) -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.precompute = precompute
        self.max_iter = max_iter
        self.copy_X = copy_X
        self.tol = tol
        self.warm_start = warm_start
        self.positive = positive
        self.random_state = random_state
        self.selection = selection


def check_apart(estimator, X, y):
    X, y = validate_data(estimator, X, y, validate_separately=(dict(accept_sparse="csr", dtype=FLOATS, accept_large_sparse=False), dict(dtype=FLOATS, ensure_2d=False)))
    check_consistent_length(X, y)
    return X, y


class Together(Descent):
    """Several targets that share their features."""

    _takes = frozenset({"sparse", "only outputs"})
    _together = True
    _single = "ElasticNet"

    def _check(self, X, y, **more):
        X, y = check_apart(self, X, y)
        if y.ndim == 1:
            raise ValueError("For mono-task outputs, use " + self._single)
        return X, y


class OnePenaltyTogether(Together):
    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """Fits the model to X and the targets y, one column each."""
        return self._fit(X, y, sample_weight)

    @property
    def sparse_coef_(self):
        """The coefficients as a sparse matrix."""
        return align_sparse(sp.csr_array(self.coef_))


class MultiTaskLasso(OnePenaltyTogether):
    """Lasso for several targets that share their features: a feature counts for all of them or for none.

    Parameters
    ----------
    alpha : default=1.0
        Strength of the penalty; 0 means none.
    fit_intercept : default=True
        Fit a constant term.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    max_iter : default=1000
        Most iterations, passes over the data or rounds.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    warm_start : default=False
        Continue from the last fit.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    selection : default='cyclic'
        Order of the coefficients in a pass: "cyclic" or "random".
    """

    _parameter_constraints: dict = {
        "alpha": [Interval(Real, 0, None, closed="left")],
        "fit_intercept": ["boolean"],
        "copy_X": ["boolean"],
        "max_iter": [Interval(Integral, 1, None, closed="left"), None],
        "tol": [Interval(Real, 0, None, closed="left")],
        "warm_start": ["boolean"],
        "random_state": ["random_state"],
        "selection": [StrOptions({"cyclic", "random"})],
    }

    def __init__(
        self,
        alpha: float = 1.0,
        *,
        fit_intercept: bool = True,
        copy_X: bool = True,
        max_iter: int | None = 1000,
        tol: float = 0.0001,
        warm_start: bool = False,
        random_state: int | np.random.RandomState | None = None,
        selection: Literal["cyclic", "random"] = "cyclic",
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.max_iter = max_iter
        self.tol = tol
        self.warm_start = warm_start
        self.random_state = random_state
        self.selection = selection


class MultiTaskElasticNet(OnePenaltyTogether):
    """Elastic net for several targets that share their features.

    Parameters
    ----------
    alpha : default=1.0
        Strength of the penalty; 0 means none.
    l1_ratio : default=0.5
        Share of the L1 penalty: 0 is ridge, 1 is lasso.
    fit_intercept : default=True
        Fit a constant term.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    max_iter : default=1000
        Most iterations, passes over the data or rounds.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    warm_start : default=False
        Continue from the last fit.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    selection : default='cyclic'
        Order of the coefficients in a pass: "cyclic" or "random".
    """

    _parameter_constraints: dict = {
        "alpha": [Interval(Real, 0, None, closed="left")],
        "l1_ratio": [Interval(Real, 0, 1, closed="both")],
        "fit_intercept": ["boolean"],
        "copy_X": ["boolean"],
        "max_iter": [Interval(Integral, 1, None, closed="left"), None],
        "tol": [Interval(Real, 0, None, closed="left")],
        "warm_start": ["boolean"],
        "random_state": ["random_state"],
        "selection": [StrOptions({"cyclic", "random"})],
    }

    def __init__(
        self,
        alpha: float = 1.0,
        *,
        l1_ratio: float = 0.5,
        fit_intercept: bool = True,
        copy_X: bool = True,
        max_iter: int | None = 1000,
        tol: float = 0.0001,
        warm_start: bool = False,
        random_state: int | np.random.RandomState | None = None,
        selection: Literal["cyclic", "random"] = "cyclic",
    ) -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.max_iter = max_iter
        self.tol = tol
        self.warm_start = warm_start
        self.random_state = random_state
        self.selection = selection


class Chosen(WithFolds):
    """The penalty is chosen by cross-validation."""

    def _params(self):
        alphas, n = self.alphas, self.n_alphas
        if _compat.is_set(n):
            _compat.old((1, 7), f"n_alphas={n}", f"use alphas={n}")
            if alphas is None or isinstance(alphas, numbers.Integral) and alphas == 100:
                alphas = n
            elif n != (alphas if isinstance(alphas, numbers.Integral) else len(alphas)):
                raise _compat.contradiction(f"n_alphas={n}", "alphas", alphas)
        elif alphas is None:
            _compat.old((1, 7), "alphas=None", "use alphas=100")
            alphas = 100
        p = super()._params()
        p.pop("n_alphas", None)
        return {**p, "alphas": alphas_text(alphas)}

    def _check(self, X, y, **more):
        X, y = super()._check(X, y)
        if not (self.alphas is None or isinstance(self.alphas, numbers.Integral)):
            for i, a in enumerate(self.alphas):
                check_scalar(a, f"alphas[{i}]", target_type=numbers.Real, min_val=0.0, include_boundaries="left")
        return X, y


class ChosenAlone(Chosen, Descent):
    _takes = frozenset({"sparse"})

    def _check(self, X, y, **more):
        X, y = super()._check(X, y)
        return X, column_or_1d(y, warn=True)

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None, **params) -> Self:
        """Chooses the penalty and fits the model. With metadata routing, `params` go to the splitter."""
        return self._fit(X, y, sample_weight, split=self._split_params(params, sample_weight=sample_weight))


class LassoCV(ChosenAlone):
    """Lasso that chooses its penalty by cross-validation along a path.

    Parameters
    ----------
    eps : default=0.001
        Length of the path as smallest / largest penalty; for least angle regression, the least pivot of the Cholesky factor.
    alphas : default=100
        Penalties to try: a list, or how many to place along the path where a number is allowed.
    fit_intercept : default=True
        Fit a constant term.
    precompute : default='auto'
        Work on the Gram matrix; it may be given.
    max_iter : default=1000
        Most iterations, passes over the data or rounds.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    cv : default=None
        Folds: a number, a splitter, or an iterable of (train, test) indices.
    verbose : default=False
        Has no effect: nothing is printed.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    positive : default=False
        Allow no negative coefficients.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    selection : default='cyclic'
        Order of the coefficients in a pass: "cyclic" or "random".
    n_alphas : default='deprecated'
        Old name for a number in `alphas`.
    """

    _parameter_constraints: dict = {
        "eps": [Interval(Real, 0, None, closed="neither")],
        "alphas": [Interval(Integral, 1, None, closed="left"), "array-like", None],
        "fit_intercept": ["boolean"],
        "precompute": [StrOptions({"auto"}), "array-like", "boolean"],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
        "copy_X": ["boolean"],
        "cv": ["cv_object"],
        "verbose": ["verbose"],
        "n_jobs": [Integral, None],
        "positive": ["boolean"],
        "random_state": ["random_state"],
        "selection": [StrOptions({"cyclic", "random"})],
        "n_alphas": [Interval(Integral, 1, None, closed="left"), Hidden(StrOptions({"deprecated"}))],
    }

    def __init__(
        self,
        *,
        eps: float = 0.001,
        alphas: int | ArrayLike | None = 100,
        fit_intercept: bool = True,
        precompute: Literal["auto"] | ArrayLike | bool = "auto",
        max_iter: int = 1000,
        tol: float = 0.0001,
        copy_X: bool = True,
        cv: Any = None,
        verbose: int | bool = False,
        n_jobs: int | None = None,
        positive: bool = False,
        random_state: int | np.random.RandomState | None = None,
        selection: Literal["cyclic", "random"] = "cyclic",
        n_alphas: int | Literal["deprecated"] = "deprecated",
    ) -> None:
        self.eps = eps
        self.alphas = alphas
        self.fit_intercept = fit_intercept
        self.precompute = precompute
        self.max_iter = max_iter
        self.tol = tol
        self.copy_X = copy_X
        self.cv = cv
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.positive = positive
        self.random_state = random_state
        self.selection = selection
        self.n_alphas = n_alphas


class ElasticNetCV(ChosenAlone):
    """Elastic net that chooses its penalties by cross-validation along a path.

    Parameters
    ----------
    l1_ratio : default=0.5
        Share of the L1 penalty: 0 is ridge, 1 is lasso.
    eps : default=0.001
        Length of the path as smallest / largest penalty; for least angle regression, the least pivot of the Cholesky factor.
    alphas : default=100
        Penalties to try: a list, or how many to place along the path where a number is allowed.
    fit_intercept : default=True
        Fit a constant term.
    precompute : default='auto'
        Work on the Gram matrix; it may be given.
    max_iter : default=1000
        Most iterations, passes over the data or rounds.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    cv : default=None
        Folds: a number, a splitter, or an iterable of (train, test) indices.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    verbose : default=0
        Has no effect: nothing is printed.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    positive : default=False
        Allow no negative coefficients.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    selection : default='cyclic'
        Order of the coefficients in a pass: "cyclic" or "random".
    n_alphas : default='deprecated'
        Old name for a number in `alphas`.
    """

    _parameter_constraints: dict = {
        "l1_ratio": [Interval(Real, 0, 1, closed="both"), "array-like"],
        "eps": [Interval(Real, 0, None, closed="neither")],
        "alphas": [Interval(Integral, 1, None, closed="left"), "array-like", None],
        "fit_intercept": ["boolean"],
        "precompute": [StrOptions({"auto"}), "array-like", "boolean"],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
        "cv": ["cv_object"],
        "copy_X": ["boolean"],
        "verbose": ["verbose"],
        "n_jobs": [Integral, None],
        "positive": ["boolean"],
        "random_state": ["random_state"],
        "selection": [StrOptions({"cyclic", "random"})],
        "n_alphas": [Interval(Integral, 1, None, closed="left"), Hidden(StrOptions({"deprecated"}))],
    }

    def __init__(
        self,
        *,
        l1_ratio: float | ArrayLike = 0.5,
        eps: float = 0.001,
        alphas: int | ArrayLike | None = 100,
        fit_intercept: bool = True,
        precompute: Literal["auto"] | ArrayLike | bool = "auto",
        max_iter: int = 1000,
        tol: float = 0.0001,
        cv: Any = None,
        copy_X: bool = True,
        verbose: int | bool = 0,
        n_jobs: int | None = None,
        positive: bool = False,
        random_state: int | np.random.RandomState | None = None,
        selection: Literal["cyclic", "random"] = "cyclic",
        n_alphas: int | Literal["deprecated"] = "deprecated",
    ) -> None:
        self.l1_ratio = l1_ratio
        self.eps = eps
        self.alphas = alphas
        self.fit_intercept = fit_intercept
        self.precompute = precompute
        self.max_iter = max_iter
        self.tol = tol
        self.cv = cv
        self.copy_X = copy_X
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.positive = positive
        self.random_state = random_state
        self.selection = selection
        self.n_alphas = n_alphas


class ChosenTogether(Chosen, Together):
    _single = "ElasticNetCV or LassoCV"

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None, **params) -> Self:
        """Chooses the penalty and fits the model. With metadata routing, `params` go to the splitter."""
        return self._fit(X, y, sample_weight, split=self._split_params(params, sample_weight=sample_weight))


class MultiTaskLassoCV(ChosenTogether):
    """Multi-task lasso that chooses its penalty by cross-validation along a path.

    Parameters
    ----------
    eps : default=0.001
        Length of the path as smallest / largest penalty; for least angle regression, the least pivot of the Cholesky factor.
    alphas : default=100
        Penalties to try: a list, or how many to place along the path where a number is allowed.
    fit_intercept : default=True
        Fit a constant term.
    max_iter : default=1000
        Most iterations, passes over the data or rounds.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    cv : default=None
        Folds: a number, a splitter, or an iterable of (train, test) indices.
    verbose : default=False
        Has no effect: nothing is printed.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    selection : default='cyclic'
        Order of the coefficients in a pass: "cyclic" or "random".
    n_alphas : default='deprecated'
        Old name for a number in `alphas`.
    """

    _parameter_constraints: dict = {
        "eps": [Interval(Real, 0, None, closed="neither")],
        "alphas": [Interval(Integral, 1, None, closed="left"), "array-like", None],
        "fit_intercept": ["boolean"],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
        "copy_X": ["boolean"],
        "cv": ["cv_object"],
        "verbose": ["verbose"],
        "n_jobs": [Integral, None],
        "random_state": ["random_state"],
        "selection": [StrOptions({"cyclic", "random"})],
        "n_alphas": [Interval(Integral, 1, None, closed="left"), Hidden(StrOptions({"deprecated"}))],
    }

    def __init__(
        self,
        *,
        eps: float = 0.001,
        alphas: int | ArrayLike | None = 100,
        fit_intercept: bool = True,
        max_iter: int = 1000,
        tol: float = 0.0001,
        copy_X: bool = True,
        cv: Any = None,
        verbose: int | bool = False,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        selection: Literal["cyclic", "random"] = "cyclic",
        n_alphas: int | Literal["deprecated"] = "deprecated",
    ) -> None:
        self.eps = eps
        self.alphas = alphas
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.copy_X = copy_X
        self.cv = cv
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.selection = selection
        self.n_alphas = n_alphas


class MultiTaskElasticNetCV(ChosenTogether):
    """Multi-task elastic net that chooses its penalties by cross-validation along a path.

    Parameters
    ----------
    l1_ratio : default=0.5
        Share of the L1 penalty: 0 is ridge, 1 is lasso.
    eps : default=0.001
        Length of the path as smallest / largest penalty; for least angle regression, the least pivot of the Cholesky factor.
    alphas : default=100
        Penalties to try: a list, or how many to place along the path where a number is allowed.
    fit_intercept : default=True
        Fit a constant term.
    max_iter : default=1000
        Most iterations, passes over the data or rounds.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    cv : default=None
        Folds: a number, a splitter, or an iterable of (train, test) indices.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    verbose : default=0
        Has no effect: nothing is printed.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    selection : default='cyclic'
        Order of the coefficients in a pass: "cyclic" or "random".
    n_alphas : default='deprecated'
        Old name for a number in `alphas`.
    """

    _parameter_constraints: dict = {
        "l1_ratio": [Interval(Real, 0, 1, closed="both"), "array-like"],
        "eps": [Interval(Real, 0, None, closed="neither")],
        "alphas": [Interval(Integral, 1, None, closed="left"), "array-like", None],
        "fit_intercept": ["boolean"],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
        "cv": ["cv_object"],
        "copy_X": ["boolean"],
        "verbose": ["verbose"],
        "n_jobs": [Integral, None],
        "random_state": ["random_state"],
        "selection": [StrOptions({"cyclic", "random"})],
        "n_alphas": [Interval(Integral, 1, None, closed="left"), Hidden(StrOptions({"deprecated"}))],
    }

    def __init__(
        self,
        *,
        l1_ratio: float | ArrayLike = 0.5,
        eps: float = 0.001,
        alphas: int | ArrayLike | None = 100,
        fit_intercept: bool = True,
        max_iter: int = 1000,
        tol: float = 0.0001,
        cv: Any = None,
        copy_X: bool = True,
        verbose: int | bool = 0,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        selection: Literal["cyclic", "random"] = "cyclic",
        n_alphas: int | Literal["deprecated"] = "deprecated",
    ) -> None:
        self.l1_ratio = l1_ratio
        self.eps = eps
        self.alphas = alphas
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.cv = cv
        self.copy_X = copy_X
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.selection = selection
        self.n_alphas = n_alphas


KNOWN = {"tol", "max_iter", "random_state", "selection", "do_screening", "early_stopping"}


def _path(name, X, y, eps, n_alphas, alphas, precompute, coef_init, return_n_iter, positive, params):
    if n_alphas != "deprecated":
        _compat.deprecated(
            "'n_alphas' was deprecated in 1.9 and will be removed in 1.11. 'alphas' now accepts an integer value which removes the need to pass 'n_alphas'. "
            "The default value of 'alphas' will change from None to 100 in 1.11.",
            since=(1, 9),
        )
    else:
        n_alphas = 100
    if alphas is None:
        _compat.deprecated("'alphas=None' is deprecated and will be removed in 1.11, at which point the default value will be set to 100. Set 'alphas=100' to silence this warning.", since=(1, 9))
    if alphas is None or isinstance(alphas, str):
        alphas = n_alphas
    unknown = set(params) - KNOWN - {"l1_ratio"}
    if unknown:
        raise ValueError("Unexpected parameters in params", unknown)
    X = check_array(X, accept_sparse="csr", dtype=FLOATS)
    y = check_array(y, dtype=X.dtype.type, ensure_2d=False)
    if positive and y.ndim != 1:
        raise ValueError("positive=True is not allowed for multi-output (y.ndim != 1)")
    d = _learn.Data(X)
    d.set("y", y, 1 if y.ndim == 1 else y.shape[1])
    if coef_init is not None:
        d.set("init", np.ravel(coef_init))
    params["random_state"] = seed_of(params.get("random_state"))
    given = {"eps": eps, "precompute": precompute, "positive": positive, **params}
    m = _learn.Model(name, {"alphas": alphas_text(alphas), **{k: text(v) for k, v in given.items()}}, d, threads=_threads.count(), backend=_backend.current())
    warn_all(m)
    coefs = m.fact("coefs").astype(X.dtype)
    out = (m.fact("alphas"), coefs[0] if y.ndim == 1 else coefs, m.fact("dual_gaps"))
    return out + ([int(k) for k in m.fact("n_iters")],) if return_n_iter else out


def lasso_path(X, y, *, eps=1e-3, n_alphas="deprecated", alphas="warn", precompute="auto", Xy=None, copy_X=True, coef_init=None, verbose=False, return_n_iter=False, positive=False, **params):
    """The lasso for many penalties: returns (alphas, coefs, dual_gaps) and, if asked for, the iterations of each. `Xy` is computed again from X and y."""
    if "l1_ratio" in params:
        raise ValueError("Unexpected parameters in params", {"l1_ratio"})
    return _path("lasso_path", X, y, eps, n_alphas, alphas, precompute, coef_init, return_n_iter, positive, params)


def enet_path(
    X, y, *, l1_ratio=0.5, eps=1e-3, n_alphas="deprecated", alphas="warn", precompute="auto", Xy=None, copy_X=True, coef_init=None, verbose=False, return_n_iter=False, positive=False,
    check_input=True, **params
):
    """The elastic net for many penalties: returns (alphas, coefs, dual_gaps) and, if asked for, the iterations of each. `Xy` is computed again from X and y."""
    return _path("enet_path", X, y, eps, n_alphas, alphas, precompute, coef_init, return_n_iter, positive, {"l1_ratio": l1_ratio, **params})
