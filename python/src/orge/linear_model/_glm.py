"""Regression with Poisson, gamma and Tweedie losses."""

from __future__ import annotations

from numbers import Integral, Real
from typing import TYPE_CHECKING, Literal

import numpy as np
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import _check_sample_weight

from .._estimator import LinearRegressor

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike


class GeneralizedRegressor(LinearRegressor):
    _takes = frozenset({"sparse", "positive"})

    def _check(self, X, y, **more):
        if self.l1_ratio > 0 and self.solver not in ("auto", "newton-cd", "newton-cd-gram"):
            raise ValueError(f"The solver '{self.solver}' does not support l1_ratio > 0; got l1_ratio={self.l1_ratio}.")
        X, y = super()._check(X, y, **more)
        return X, y.astype(X.dtype)

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """Fits the model to X and y."""
        init = None
        if self.warm_start and hasattr(self, "coef_"):
            init = np.append(self.coef_, self.intercept_) if self.fit_intercept else self.coef_
        return self._fit(X, y, sample_weight, init)

    def score(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        """D², the share of the deviance that the model explains."""
        X = self._input(X)
        self._write_back()
        if sample_weight is not None:
            sample_weight = _check_sample_weight(sample_weight, X)
        return self._heard(X, self._model.score, np.asarray(y, dtype=float), sample_weight)


class PoissonRegressor(GeneralizedRegressor):
    """Regression for counts: the Poisson loss with a log link.

    Parameters
    ----------
    alpha : default=1.0
        Strength of the penalty; 0 means none.
    l1_ratio : default=0.0
        Share of the L1 penalty: 0 is ridge, 1 is lasso.
    fit_intercept : default=True
        Fit a constant term.
    solver : default='auto'
        The method. All reach the same optimum within `tol`.
    max_iter : default=100
        Most iterations, passes over the data or rounds.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    warm_start : default=False
        Continue from the last fit.
    verbose : default=0
        Has no effect: nothing is printed.
    """

    _parameter_constraints: dict = {
        "alpha": [Interval(Real, 0.0, None, closed="left")],
        "l1_ratio": [Interval(Real, 0, 1, closed="both")],
        "fit_intercept": ["boolean"],
        "solver": [StrOptions({"auto", "lbfgs", "newton-cd", "newton-cd-gram", "newton-cg", "newton-cholesky"})],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0.0, None, closed="neither")],
        "warm_start": ["boolean"],
        "verbose": ["verbose"],
    }

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        l1_ratio: float = 0.0,
        fit_intercept: bool = True,
        solver: Literal["auto", "lbfgs", "newton-cd", "newton-cd-gram", "newton-cg", "newton-cholesky"] = "auto",
        max_iter: int = 100,
        tol: float = 0.0001,
        warm_start: bool = False,
        verbose: int | bool = 0,
    ) -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.max_iter = max_iter
        self.tol = tol
        self.warm_start = warm_start
        self.verbose = verbose


class GammaRegressor(GeneralizedRegressor):
    """Regression for positive values: the gamma loss with a log link.

    Parameters
    ----------
    alpha : default=1.0
        Strength of the penalty; 0 means none.
    l1_ratio : default=0.0
        Share of the L1 penalty: 0 is ridge, 1 is lasso.
    fit_intercept : default=True
        Fit a constant term.
    solver : default='auto'
        The method. All reach the same optimum within `tol`.
    max_iter : default=100
        Most iterations, passes over the data or rounds.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    warm_start : default=False
        Continue from the last fit.
    verbose : default=0
        Has no effect: nothing is printed.
    """

    _parameter_constraints: dict = {
        "alpha": [Interval(Real, 0.0, None, closed="left")],
        "l1_ratio": [Interval(Real, 0, 1, closed="both")],
        "fit_intercept": ["boolean"],
        "solver": [StrOptions({"auto", "lbfgs", "newton-cd", "newton-cd-gram", "newton-cg", "newton-cholesky"})],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0.0, None, closed="neither")],
        "warm_start": ["boolean"],
        "verbose": ["verbose"],
    }

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        l1_ratio: float = 0.0,
        fit_intercept: bool = True,
        solver: Literal["auto", "lbfgs", "newton-cd", "newton-cd-gram", "newton-cg", "newton-cholesky"] = "auto",
        max_iter: int = 100,
        tol: float = 0.0001,
        warm_start: bool = False,
        verbose: int | bool = 0,
    ) -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.solver = solver
        self.max_iter = max_iter
        self.tol = tol
        self.warm_start = warm_start
        self.verbose = verbose


class TweedieRegressor(GeneralizedRegressor):
    """Regression with the loss of a Tweedie distribution, whose variance is a power of the mean.

    Parameters
    ----------
    power : default=0.0
        Power of the mean in the variance: 0 normal, 1 Poisson, 2 gamma, 3 inverse Gaussian.
    alpha : default=1.0
        Strength of the penalty; 0 means none.
    l1_ratio : default=0.0
        Share of the L1 penalty: 0 is ridge, 1 is lasso.
    fit_intercept : default=True
        Fit a constant term.
    link : default='auto'
        Link between the linear part and the mean; "auto" follows from `power`.
    solver : default='auto'
        The method. All reach the same optimum within `tol`.
    max_iter : default=100
        Most iterations, passes over the data or rounds.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    warm_start : default=False
        Continue from the last fit.
    verbose : default=0
        Has no effect: nothing is printed.
    """

    _parameter_constraints: dict = {
        "power": [Interval(Real, None, None, closed="neither")],
        "alpha": [Interval(Real, 0.0, None, closed="left")],
        "l1_ratio": [Interval(Real, 0, 1, closed="both")],
        "fit_intercept": ["boolean"],
        "link": [StrOptions({"auto", "identity", "log"})],
        "solver": [StrOptions({"auto", "lbfgs", "newton-cd", "newton-cd-gram", "newton-cg", "newton-cholesky"})],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0.0, None, closed="neither")],
        "warm_start": ["boolean"],
        "verbose": ["verbose"],
    }

    def __init__(
        self,
        *,
        power: float = 0.0,
        alpha: float = 1.0,
        l1_ratio: float = 0.0,
        fit_intercept: bool = True,
        link: Literal["auto", "identity", "log"] = "auto",
        solver: Literal["auto", "lbfgs", "newton-cd", "newton-cd-gram", "newton-cg", "newton-cholesky"] = "auto",
        max_iter: int = 100,
        tol: float = 0.0001,
        warm_start: bool = False,
        verbose: int | bool = 0,
    ) -> None:
        self.power = power
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.link = link
        self.solver = solver
        self.max_iter = max_iter
        self.tol = tol
        self.warm_start = warm_start
        self.verbose = verbose

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.positive_only = self.power >= 1
        return tags
