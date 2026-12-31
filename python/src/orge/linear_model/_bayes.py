"""Bayesian regressors."""

from __future__ import annotations

from numbers import Integral, Real
from typing import TYPE_CHECKING

import numpy as np
from sklearn.utils._param_validation import Interval

from .._estimator import LinearRegressor

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike


class Bayes(LinearRegressor):
    _integers = frozenset({"n_iter_"})

    def _store(self, name, v):
        if name == "scores_" and not self.compute_score:
            v = []
        elif name not in ("coef_", "intercept_", "n_iter_") and self._dtype == np.float32:
            v = v.astype(np.float32)
        super()._store(name, v)

    def predict(self, X: MatrixLike, return_std: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:  # type: ignore[override]
        """Means of the predictions, and their standard deviations if `return_std` is set."""
        out = super().predict(X)
        return (out, self._ask(X, "std")) if return_std else out


class BayesianRidge(Bayes):
    """Ridge regression whose penalty comes from the data: normal priors with gamma priors over their precisions.

    Parameters
    ----------
    max_iter : default=300
        Most iterations, passes over the data or rounds.
    tol : default=0.001
        When to stop: the change or error that is small enough.
    alpha_1 : default=1e-06
        Shape of the gamma prior over the precision of the noise.
    alpha_2 : default=1e-06
        Rate of the gamma prior over the precision of the noise.
    lambda_1 : default=1e-06
        Shape of the gamma prior over the precision of the coefficients.
    lambda_2 : default=1e-06
        Rate of the gamma prior over the precision of the coefficients.
    alpha_init : default=None
        First value for the precision of the noise; None takes it from the variance of y.
    lambda_init : default=None
        First value for the precision of the coefficients.
    compute_score : default=False
        Keep the log marginal likelihood of every iteration in `scores_`.
    fit_intercept : default=True
        Fit a constant term.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    verbose : default=False
        Has no effect: nothing is printed.
    """

    _parameter_constraints: dict = {
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="neither")],
        "alpha_1": [Interval(Real, 0, None, closed="left")],
        "alpha_2": [Interval(Real, 0, None, closed="left")],
        "lambda_1": [Interval(Real, 0, None, closed="left")],
        "lambda_2": [Interval(Real, 0, None, closed="left")],
        "alpha_init": [None, Interval(Real, 0, None, closed="left")],
        "lambda_init": [None, Interval(Real, 0, None, closed="left")],
        "compute_score": ["boolean"],
        "fit_intercept": ["boolean"],
        "copy_X": ["boolean"],
        "verbose": ["verbose"],
    }

    def __init__(
        self,
        *,
        max_iter: int = 300,
        tol: float = 0.001,
        alpha_1: float = 1e-06,
        alpha_2: float = 1e-06,
        lambda_1: float = 1e-06,
        lambda_2: float = 1e-06,
        alpha_init: float | None = None,
        lambda_init: float | None = None,
        compute_score: bool = False,
        fit_intercept: bool = True,
        copy_X: bool = True,
        verbose: int | bool = False,
    ) -> None:
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.alpha_init = alpha_init
        self.lambda_init = lambda_init
        self.compute_score = compute_score
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.verbose = verbose

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """Fits the model to X and y."""
        return self._fit(X, y, sample_weight)


class ARDRegression(Bayes):
    """Bayesian regression with a precision for every coefficient, which removes those without influence.

    Parameters
    ----------
    max_iter : default=300
        Most iterations, passes over the data or rounds.
    tol : default=0.001
        When to stop: the change or error that is small enough.
    alpha_1 : default=1e-06
        Shape of the gamma prior over the precision of the noise.
    alpha_2 : default=1e-06
        Rate of the gamma prior over the precision of the noise.
    lambda_1 : default=1e-06
        Shape of the gamma prior over the precision of the coefficients.
    lambda_2 : default=1e-06
        Rate of the gamma prior over the precision of the coefficients.
    compute_score : default=False
        Keep the log marginal likelihood of every iteration in `scores_`.
    threshold_lambda : default=10000.0
        Drop coefficients whose precision is above this.
    fit_intercept : default=True
        Fit a constant term.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    verbose : default=False
        Has no effect: nothing is printed.
    """

    _parameter_constraints: dict = {
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
        "alpha_1": [Interval(Real, 0, None, closed="left")],
        "alpha_2": [Interval(Real, 0, None, closed="left")],
        "lambda_1": [Interval(Real, 0, None, closed="left")],
        "lambda_2": [Interval(Real, 0, None, closed="left")],
        "compute_score": ["boolean"],
        "threshold_lambda": [Interval(Real, 0, None, closed="left")],
        "fit_intercept": ["boolean"],
        "copy_X": ["boolean"],
        "verbose": ["verbose"],
    }

    def __init__(
        self,
        *,
        max_iter: int = 300,
        tol: float = 0.001,
        alpha_1: float = 1e-06,
        alpha_2: float = 1e-06,
        lambda_1: float = 1e-06,
        lambda_2: float = 1e-06,
        compute_score: bool = False,
        threshold_lambda: float = 10000.0,
        fit_intercept: bool = True,
        copy_X: bool = True,
        verbose: int | bool = False,
    ) -> None:
        self.max_iter = max_iter
        self.tol = tol
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.compute_score = compute_score
        self.threshold_lambda = threshold_lambda
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.verbose = verbose

    def _check(self, X, y, **more):
        return super()._check(X, y, ensure_min_samples=2, **more)

    def fit(self, X: MatrixLike, y: ArrayLike) -> Self:
        """Fits the model to X and y."""
        return self._fit(X, y)
