"""Robust regressors."""

from __future__ import annotations

import warnings
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Callable, Literal

import numpy as np
from sklearn.base import MetaEstimatorMixin, clone
from sklearn.utils import assert_all_finite, check_consistent_length, get_tags
from sklearn.utils._param_validation import HasMethods, Hidden, Interval, Options, RealNotInt, StrOptions
from sklearn.utils.validation import check_is_fitted, has_fit_parameter, validate_data

from .. import _compat
from .._estimator import LinearRegressor, Regressor, only_ours, refuse
from ._ridge import LinearRegression

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike


class HuberRegressor(LinearRegressor):
    """Regression with a loss that grows only linearly for large errors.

    Parameters
    ----------
    epsilon : default=1.35
        Size of an error from which on the loss is linear or counts at all.
    max_iter : default=100
        Most iterations, passes over the data or rounds.
    alpha : default=0.0001
        Strength of the penalty; 0 means none.
    warm_start : default=False
        Continue from the last fit.
    fit_intercept : default=True
        Fit a constant term.
    tol : default=1e-05
        When to stop: the change or error that is small enough.
    """

    _parameter_constraints: dict = {
        "epsilon": [Interval(Real, 1.0, None, closed="left")],
        "max_iter": [Interval(Integral, 0, None, closed="left")],
        "alpha": [Interval(Real, 0, None, closed="left")],
        "warm_start": ["boolean"],
        "fit_intercept": ["boolean"],
        "tol": [Interval(Real, 0.0, None, closed="left")],
    }

    def __init__(
        self,
        *,
        epsilon: float = 1.35,
        max_iter: int = 100,
        alpha: float = 0.0001,
        warm_start: bool = False,
        fit_intercept: bool = True,
        tol: float = 1e-05,
    ) -> None:
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.alpha = alpha
        self.warm_start = warm_start
        self.fit_intercept = fit_intercept
        self.tol = tol

    _takes = frozenset({"sparse"})
    _narrow = frozenset()

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """Fits the model to X and y."""
        init = None
        if self.warm_start and hasattr(self, "coef_"):
            init = np.concatenate((self.coef_, [self.intercept_, self.scale_]))
        return self._fit(X, y, sample_weight, init)

    def _store(self, name, v):
        super()._store(name, v.astype(bool) if name == "outliers_" else v)


class QuantileRegressor(LinearRegressor):
    """Regression for a quantile of the target, with an L1 penalty.

    Parameters
    ----------
    quantile : default=0.5
        The quantile to predict.
    alpha : default=1.0
        Strength of the penalty; 0 means none.
    fit_intercept : default=True
        Fit a constant term.
    solver : default='highs'
        The method. All reach the same optimum within `tol`.
    solver_options : default=None
        Has no effect: there is no scipy solver to configure.
    """

    _parameter_constraints: dict = {
        "quantile": [Interval(Real, 0, 1, closed="neither")],
        "alpha": [Interval(Real, 0, None, closed="left")],
        "fit_intercept": ["boolean"],
        "solver": [StrOptions({"highs", "highs-ds", "highs-ipm", "revised simplex"})],
        "solver_options": [dict, None],
    }

    def __init__(
        self,
        *,
        quantile: float = 0.5,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        solver: Literal["highs", "highs-ds", "highs-ipm", "revised simplex"] = "highs",
        solver_options: dict | None = None,
    ) -> None:
        self.quantile = quantile
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.solver_options = solver_options

    _takes = frozenset({"sparse"})
    _narrow = frozenset()

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """Fits the model to X and y."""
        if self.solver_options:
            warnings.warn("`solver_options` has no effect: there is no scipy solver to configure", UserWarning)
        return self._fit(X, y, sample_weight)


class TheilSenRegressor(LinearRegressor):
    """The spatial median of the least squares fits to many small subsets of the rows.

    Parameters
    ----------
    fit_intercept : default=True
        Fit a constant term.
    max_subpopulation : default=10000.0
        Most subsets of rows to look at.
    n_subsamples : default=None
        Rows of every subset; None for the number of coefficients.
    max_iter : default=300
        Most iterations, passes over the data or rounds.
    tol : default=0.001
        When to stop: the change or error that is small enough.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    verbose : default=False
        Has no effect: nothing is printed.
    copy_X : default='deprecated'
        Old parameter without effect.
    """

    _parameter_constraints: dict = {
        "fit_intercept": ["boolean"],
        "max_subpopulation": [Interval(Real, 1, None, closed="left")],
        "n_subsamples": [None, Integral],
        "max_iter": [Interval(Integral, 0, None, closed="left")],
        "tol": [Interval(Real, 0.0, None, closed="left")],
        "random_state": ["random_state"],
        "n_jobs": [None, Integral],
        "verbose": ["verbose"],
        "copy_X": ["boolean", Hidden(StrOptions({"deprecated"}))],
    }

    def __init__(
        self,
        *,
        fit_intercept: bool = True,
        max_subpopulation: float = 10000.0,
        n_subsamples: int | None = None,
        max_iter: int = 300,
        tol: float = 0.001,
        random_state: int | np.random.RandomState | None = None,
        n_jobs: int | None = None,
        verbose: int | bool = False,
        copy_X: bool | Literal["deprecated"] = "deprecated",
    ) -> None:
        self.fit_intercept = fit_intercept
        self.max_subpopulation = max_subpopulation
        self.n_subsamples = n_subsamples
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.copy_X = copy_X

    _integers = frozenset({"n_iter_", "n_subpopulation_"})
    _narrow = frozenset()

    def fit(self, X: MatrixLike, y: ArrayLike) -> Self:
        """Fits the model to X and y."""
        if _compat.is_set(self.copy_X):
            _compat.old((1, 6), f"copy_X={self.copy_X}", "leave it out, it has no effect")
        return self._fit(X, y)


class RANSACRegressor(MetaEstimatorMixin, Regressor):
    """Fits a model to small random samples, and at last to all rows that agree with the best of them.

    Parameters
    ----------
    estimator : default=None
        The model to fit repeatedly. Only estimators of this package; None takes the usual one.
    min_samples : default=None
        Rows of a sample: a number or a share.
    residual_threshold : default=None
        Largest error of an inlier; None for the median absolute deviation of y.
    is_data_valid : default=None
        Not supported: Python functions cannot run inside the fit.
    is_model_valid : default=None
        Not supported: Python functions cannot run inside the fit.
    max_trials : default=100
        Most samples to draw.
    max_skips : default=np.inf
        Most samples that may be skipped because no model fits them.
    stop_n_inliers : default=np.inf
        Stop as soon as a sample has this many inliers.
    stop_score : default=np.inf
        Stop as soon as the score on the inliers reaches this.
    stop_probability : default=0.99
        Stop when a sample without outliers has been drawn with this probability.
    loss : default='absolute_error'
        The loss to minimize.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    """

    _parameter_constraints: dict = {
        "estimator": [HasMethods(["fit", "score", "predict"]), None],
        "min_samples": [Interval(Integral, 1, None, closed="left"), Interval(RealNotInt, 0, 1, closed="both"), None],
        "residual_threshold": [Interval(Real, 0, None, closed="left"), None],
        "is_data_valid": [callable, None],
        "is_model_valid": [callable, None],
        "max_trials": [Interval(Integral, 0, None, closed="left"), Options(Real, {np.inf})],
        "max_skips": [Interval(Integral, 0, None, closed="left"), Options(Real, {np.inf})],
        "stop_n_inliers": [Interval(Integral, 0, None, closed="left"), Options(Real, {np.inf})],
        "stop_score": [Interval(Real, None, None, closed="both")],
        "stop_probability": [Interval(Real, 0, 1, closed="both")],
        "loss": [StrOptions({"absolute_error", "squared_error"}), callable],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        estimator: Any = None,
        *,
        min_samples: int | float | None = None,
        residual_threshold: float | None = None,
        is_data_valid: Callable | None = None,
        is_model_valid: Callable | None = None,
        max_trials: int = 100,
        max_skips: float = np.inf,
        stop_n_inliers: float = np.inf,
        stop_score: float = np.inf,
        stop_probability: float = 0.99,
        loss: Literal["absolute_error", "squared_error"] | Callable = "absolute_error",
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.estimator = estimator
        self.min_samples = min_samples
        self.residual_threshold = residual_threshold
        self.is_data_valid = is_data_valid
        self.is_model_valid = is_model_valid
        self.max_trials = max_trials
        self.max_skips = max_skips
        self.stop_n_inliers = stop_n_inliers
        self.stop_score = stop_score
        self.stop_probability = stop_probability
        self.loss = loss
        self.random_state = random_state

    _takes = frozenset({"sparse", "outputs"})
    _counts = frozenset({"n_trials_", "n_skips_no_inliers_", "n_skips_invalid_data_", "n_skips_invalid_model_"})

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = self.estimator is None or get_tags(self.estimator).input_tags.sparse
        return tags

    def _inner(self):
        """An unfitted copy of the estimator to fit."""
        inner = LinearRegression() if self.estimator is None else self.estimator
        only_ours("RANSACRegressor", "estimator", inner, LinearRegressor)
        return clone(inner)

    def _params(self):
        for name in ("is_data_valid", "is_model_valid"):
            if getattr(self, name) is not None:
                raise refuse("RANSACRegressor", name, getattr(self, name), "a Python function cannot run inside the fit")
        if callable(self.loss):
            raise refuse("RANSACRegressor", "loss", self.loss, 'only "absolute_error" and "squared_error" can run inside the fit')
        out = super()._params()
        del out["is_data_valid"], out["is_model_valid"]
        inner = self._inner()
        return {**out, "estimator": inner._name, **{f"estimator__{k}": v for k, v in inner._params().items()}}

    def _check(self, X, y, **more):
        X, y = validate_data(self, X, y, validate_separately=(dict(accept_sparse="csr", ensure_all_finite=False), dict(ensure_2d=False)))
        check_consistent_length(X, y)
        assert_all_finite(X, estimator_name=self._inner()._name, input_name="X")
        return X, y

    def _input(self, X):
        check_is_fitted(self)
        return validate_data(self, X, ensure_all_finite=False, accept_sparse="csr", reset=False)

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """Finds the rows that agree and fits the model to them."""
        inner = self._inner()
        if sample_weight is not None and not has_fit_parameter(inner, "sample_weight"):
            raise ValueError(f"{type(inner).__name__} does not support sample_weight. Sample weights are only used for the calibration itself.")
        return self._fit(X, y, sample_weight)

    def predict(self, X: MatrixLike) -> np.ndarray:
        """Predictions of the final model."""
        X = self._input(X)
        return self.estimator_.predict(X)

    def score(self, X: MatrixLike, y: ArrayLike) -> float:
        """R² of the final model."""
        X = self._input(X)
        return self.estimator_.score(X, y)

    def _receive(self):
        inner = self._inner()
        inner._flat, inner._dtype, inner._model, inner.n_features_in_ = self._flat, np.dtype("f4" if self._dtype == np.float32 else "f8"), self._model, self.n_features_in_
        self.estimator_ = inner
        super()._receive()

    def _store(self, name, v):
        if name == "inlier_mask_":
            self.inlier_mask_ = v.astype(bool)
        elif name in self._counts:
            setattr(self, name, int(v))
        else:
            self.estimator_._store(name, v)
