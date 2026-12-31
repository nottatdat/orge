"""Least squares and ridge."""

from __future__ import annotations

import numbers
import warnings
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Callable, Literal

import numpy as np
import scipy.sparse as sp
from sklearn.utils import check_array, check_scalar
from sklearn.utils._param_validation import Hidden, Interval, StrOptions

from .. import _compat
from .._estimator import LinearClassifier, LinearRegressor, WithFolds, text

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike


class LinearRegression(LinearRegressor):
    """Least squares: the line, plane or hyperplane with the least sum of squared errors.

    Parameters
    ----------
    fit_intercept : default=True
        Fit a constant term.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    tol : default=1e-06
        When to stop: the change or error that is small enough.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    positive : default=False
        Allow no negative coefficients.
    """

    _parameter_constraints: dict = {
        "fit_intercept": ["boolean"],
        "copy_X": ["boolean"],
        "tol": [Interval(Real, 0, None, closed="left")],
        "n_jobs": [None, Integral],
        "positive": ["boolean"],
    }

    def __init__(
        self,
        *,
        fit_intercept: bool = True,
        copy_X: bool = True,
        tol: float = 1e-06,
        n_jobs: int | None = None,
        positive: bool = False,
    ) -> None:
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.tol = tol
        self.n_jobs = n_jobs
        self.positive = positive

    _takes = frozenset({"sparse", "outputs"})
    _narrow = frozenset({"coef_", "intercept_", "singular_"})

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = not self.positive
        return tags

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """Fits the model to X and one or more targets y."""
        return self._fit(X, y, sample_weight)


def check_alphas(alphas, zero):
    for i, a in enumerate(alphas):
        check_scalar(a, f"alphas[{i}]" if len(alphas) > 1 else "alphas", target_type=numbers.Real, min_val=0.0, include_boundaries="left" if zero else "neither")


class RidgeRegressor(LinearRegressor):
    _takes = frozenset({"sparse", "outputs"})

    def _store(self, name, v):
        if name == "coef_" and len(v) == 1 and not self._flat:
            v = v[0]  # also for one target in two dimensions
        super()._store(name, v)


class Ridge(RidgeRegressor):
    """Least squares with a penalty on the squared size of the coefficients.

    Parameters
    ----------
    alpha : default=1.0
        Strength of the penalty; 0 means none.
    fit_intercept : default=True
        Fit a constant term.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    max_iter : default=None
        Most iterations, passes over the data or rounds.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    solver : default='auto'
        The method. All reach the same optimum within `tol`.
    positive : default=False
        Allow no negative coefficients.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    """

    _parameter_constraints: dict = {
        "alpha": [Interval(Real, 0, None, closed="left"), "array-like"],
        "fit_intercept": ["boolean"],
        "copy_X": ["boolean"],
        "max_iter": [Interval(Integral, 1, None, closed="left"), None],
        "tol": [Interval(Real, 0, None, closed="left")],
        "solver": [StrOptions({"auto", "cholesky", "lbfgs", "lsqr", "sag", "saga", "sparse_cg", "svd"})],
        "positive": ["boolean"],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        alpha: float | ArrayLike = 1.0,
        *,
        fit_intercept: bool = True,
        copy_X: bool = True,
        max_iter: int | None = None,
        tol: float = 0.0001,
        solver: Literal["auto", "cholesky", "lbfgs", "lsqr", "sag", "saga", "sparse_cg", "svd"] = "auto",
        positive: bool = False,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.max_iter = max_iter
        self.tol = tol
        self.solver = solver
        self.positive = positive
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = self.solver != "svd" and (self.solver != "cholesky" or not self.fit_intercept)
        return tags

    def _checks(self):
        # Blood says which solver cannot do what.
        return {**super()._checks(), "accept_sparse": ["csr", "csc", "coo"]}

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | float | None = None) -> Self:
        """Fits the model to X and one or more targets y."""
        self.n_iter_ = None
        return self._fit(X, y, sample_weight)


class ManyAlphas(WithFolds):
    def _params(self):
        p, keep = super()._params(), self.store_cv_values
        p.pop("store_cv_values", None)
        if _compat.is_set(keep):
            _compat.old((1, 5), f"store_cv_values={keep}", f"use store_cv_results={keep}, and cv_results_ for cv_values_")
            if self.store_cv_results and not keep:
                raise _compat.contradiction("store_cv_values=False", "store_cv_results", True)
            p["store_cv_results"] = text(keep)
        return p

    @property
    def cv_values_(self):
        """The old name of `cv_results_`, for models with `store_cv_values`."""
        if self.store_cv_values is not True:
            raise AttributeError("cv_values_: the attribute is called cv_results_")
        return self.cv_results_

    def _check(self, X, y, **more):
        if sp.issparse(X) and getattr(self, "gcv_mode", None) == "svd":
            warnings.warn("The 'svd' mode is not supported for sparse X", FutureWarning)
        check_alphas(self.alphas if np.ndim(self.alphas) else [self.alphas], zero=self.cv is not None)
        return super()._check(X, y, **more)

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | float | None = None, **params) -> Self:
        """Chooses the penalty and fits the model. With metadata routing, `params` go to the splitter."""
        return self._fit(X, y, sample_weight, split=self._split_params(params, sample_weight=sample_weight))


class RidgeCV(ManyAlphas, RidgeRegressor):
    """Ridge regression that chooses its penalty by leaving out one row at a time, or by cross-validation.

    Parameters
    ----------
    alphas : default=(0.1, 1.0, 10.0)
        Penalties to try: a list, or how many to place along the path where a number is allowed.
    fit_intercept : default=True
        Fit a constant term.
    scoring : default=None
        Name of the score to choose by. Python functions are not supported.
    cv : default=None
        Folds: a number, a splitter, or an iterable of (train, test) indices.
    gcv_mode : default=None
        How to compute the errors with one row left out.
    store_cv_results : default=False
        Keep the errors or predictions of every row and penalty in `cv_results_`.
    alpha_per_target : default=False
        Choose a penalty for every target instead of one for all.
    store_cv_values : default='deprecated'
        Old name for `store_cv_results`, with `cv_values_` for `cv_results_`.
    """

    _parameter_constraints: dict = {
        "alphas": ["array-like", Interval(Real, 0, None, closed="neither")],
        "fit_intercept": ["boolean"],
        "scoring": [StrOptions({"accuracy", "adjusted_mutual_info_score", "adjusted_rand_score", "average_precision", "balanced_accuracy", "completeness_score", "d2_absolute_error_score", "d2_brier_score", "d2_log_loss_score", "explained_variance", "f1", "f1_macro", "f1_micro", "f1_samples", "f1_weighted", "fowlkes_mallows_score", "homogeneity_score", "jaccard", "jaccard_macro", "jaccard_micro", "jaccard_samples", "jaccard_weighted", "matthews_corrcoef", "mutual_info_score", "neg_brier_score", "neg_log_loss", "neg_max_error", "neg_mean_absolute_error", "neg_mean_absolute_percentage_error", "neg_mean_gamma_deviance", "neg_mean_poisson_deviance", "neg_mean_squared_error", "neg_mean_squared_log_error", "neg_median_absolute_error", "neg_negative_likelihood_ratio", "neg_root_mean_squared_error", "neg_root_mean_squared_log_error", "normalized_mutual_info_score", "positive_likelihood_ratio", "precision", "precision_macro", "precision_micro", "precision_samples", "precision_weighted", "r2", "rand_score", "recall", "recall_macro", "recall_micro", "recall_samples", "recall_weighted", "roc_auc", "roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr", "roc_auc_ovr_weighted", "top_k_accuracy", "v_measure_score"}), callable, None],
        "cv": ["cv_object"],
        "gcv_mode": [StrOptions({"auto", "eigen", "svd"}), None],
        "store_cv_results": ["boolean"],
        "alpha_per_target": ["boolean"],
        "store_cv_values": ["boolean", Hidden(StrOptions({"deprecated"}))],
    }

    def __init__(
        self,
        alphas: ArrayLike | float = (0.1, 1.0, 10.0),
        *,
        fit_intercept: bool = True,
        scoring: Literal["accuracy", "adjusted_mutual_info_score", "adjusted_rand_score", "average_precision", "balanced_accuracy", "completeness_score", "d2_absolute_error_score", "d2_brier_score", "d2_log_loss_score", "explained_variance", "f1", "f1_macro", "f1_micro", "f1_samples", "f1_weighted", "fowlkes_mallows_score", "homogeneity_score", "jaccard", "jaccard_macro", "jaccard_micro", "jaccard_samples", "jaccard_weighted", "matthews_corrcoef", "mutual_info_score", "neg_brier_score", "neg_log_loss", "neg_max_error", "neg_mean_absolute_error", "neg_mean_absolute_percentage_error", "neg_mean_gamma_deviance", "neg_mean_poisson_deviance", "neg_mean_squared_error", "neg_mean_squared_log_error", "neg_median_absolute_error", "neg_negative_likelihood_ratio", "neg_root_mean_squared_error", "neg_root_mean_squared_log_error", "normalized_mutual_info_score", "positive_likelihood_ratio", "precision", "precision_macro", "precision_micro", "precision_samples", "precision_weighted", "r2", "rand_score", "recall", "recall_macro", "recall_micro", "recall_samples", "recall_weighted", "roc_auc", "roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr", "roc_auc_ovr_weighted", "top_k_accuracy", "v_measure_score"] | Callable | None = None,
        cv: Any = None,
        gcv_mode: Literal["auto", "eigen", "svd"] | None = None,
        store_cv_results: bool = False,
        alpha_per_target: bool = False,
        store_cv_values: bool | Literal["deprecated"] = "deprecated",
    ) -> None:
        self.alphas = alphas
        self.fit_intercept = fit_intercept
        self.scoring = scoring
        self.cv = cv
        self.gcv_mode = gcv_mode
        self.store_cv_results = store_cv_results
        self.alpha_per_target = alpha_per_target
        self.store_cv_values = store_cv_values

    def _store(self, name, v):
        if name == "cv_results_" and self._flat:
            v = v[:, 0]
        if name in ("alpha_", "best_score_") and v.size == 1:
            v = v.reshape(())
        super()._store(name, v)


class RidgeLabels(LinearClassifier):
    _takes = frozenset({"sparse", "labels"})

    @staticmethod
    def _no_intercept(v):
        return 0.0

    def _store(self, name, v):
        if name == "coef_" and len(v) == 1 and not (hasattr(self, "cv") and self.cv is not None):
            v = v[0]  # the shape that scikit-learn 1.10 gives here
        super()._store(name, v)

    def _receive(self):
        super()._receive()
        if not self._flat:
            self.classes_ = np.arange(len(self._class_lists))


class RidgeClassifier(RidgeLabels):
    """Ridge regression on targets of -1 and 1 for every class; the largest prediction wins.

    Parameters
    ----------
    alpha : default=1.0
        Strength of the penalty; 0 means none.
    fit_intercept : default=True
        Fit a constant term.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    max_iter : default=None
        Most iterations, passes over the data or rounds.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    class_weight : default=None
        Weight of every class: a dict, None for equal ones, or "balanced" for weights against their frequency.
    solver : default='auto'
        The method. All reach the same optimum within `tol`.
    positive : default=False
        Allow no negative coefficients.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    """

    _parameter_constraints: dict = {
        "alpha": [Interval(Real, 0, None, closed="left"), "array-like"],
        "fit_intercept": ["boolean"],
        "copy_X": ["boolean"],
        "max_iter": [Interval(Integral, 1, None, closed="left"), None],
        "tol": [Interval(Real, 0, None, closed="left")],
        "class_weight": [dict, StrOptions({"balanced"}), None],
        "solver": [StrOptions({"auto", "cholesky", "lbfgs", "lsqr", "sag", "saga", "sparse_cg", "svd"})],
        "positive": ["boolean"],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        alpha: float | ArrayLike = 1.0,
        *,
        fit_intercept: bool = True,
        copy_X: bool = True,
        max_iter: int | None = None,
        tol: float = 0.0001,
        class_weight: dict | Literal["balanced"] | None = None,
        solver: Literal["auto", "cholesky", "lbfgs", "lsqr", "sag", "saga", "sparse_cg", "svd"] = "auto",
        positive: bool = False,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.copy_X = copy_X
        self.max_iter = max_iter
        self.tol = tol
        self.class_weight = class_weight
        self.solver = solver
        self.positive = positive
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = self.solver != "svd" and (self.solver != "cholesky" or not self.fit_intercept)
        return tags

    def _checks(self):
        return {**super()._checks(), "accept_sparse": ["csr", "csc", "coo"]}

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | float | None = None) -> Self:
        """Fits the model to X and the classes y."""
        self.n_iter_ = None
        return self._fit(X, y, sample_weight)


class RidgeClassifierCV(ManyAlphas, RidgeLabels):
    """Ridge classifier that chooses its penalty by leaving out one row at a time, or by cross-validation.

    Parameters
    ----------
    alphas : default=(0.1, 1.0, 10.0)
        Penalties to try: a list, or how many to place along the path where a number is allowed.
    fit_intercept : default=True
        Fit a constant term.
    scoring : default=None
        Name of the score to choose by. Python functions are not supported.
    cv : default=None
        Folds: a number, a splitter, or an iterable of (train, test) indices.
    class_weight : default=None
        Weight of every class: a dict, None for equal ones, or "balanced" for weights against their frequency.
    store_cv_results : default=False
        Keep the errors or predictions of every row and penalty in `cv_results_`.
    store_cv_values : default='deprecated'
        Old name for `store_cv_results`, with `cv_values_` for `cv_results_`.
    """

    _parameter_constraints: dict = {
        "alphas": ["array-like", Interval(Real, 0, None, closed="neither")],
        "fit_intercept": ["boolean"],
        "scoring": [StrOptions({"accuracy", "adjusted_mutual_info_score", "adjusted_rand_score", "average_precision", "balanced_accuracy", "completeness_score", "d2_absolute_error_score", "d2_brier_score", "d2_log_loss_score", "explained_variance", "f1", "f1_macro", "f1_micro", "f1_samples", "f1_weighted", "fowlkes_mallows_score", "homogeneity_score", "jaccard", "jaccard_macro", "jaccard_micro", "jaccard_samples", "jaccard_weighted", "matthews_corrcoef", "mutual_info_score", "neg_brier_score", "neg_log_loss", "neg_max_error", "neg_mean_absolute_error", "neg_mean_absolute_percentage_error", "neg_mean_gamma_deviance", "neg_mean_poisson_deviance", "neg_mean_squared_error", "neg_mean_squared_log_error", "neg_median_absolute_error", "neg_negative_likelihood_ratio", "neg_root_mean_squared_error", "neg_root_mean_squared_log_error", "normalized_mutual_info_score", "positive_likelihood_ratio", "precision", "precision_macro", "precision_micro", "precision_samples", "precision_weighted", "r2", "rand_score", "recall", "recall_macro", "recall_micro", "recall_samples", "recall_weighted", "roc_auc", "roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr", "roc_auc_ovr_weighted", "top_k_accuracy", "v_measure_score"}), callable, None],
        "cv": ["cv_object"],
        "class_weight": [dict, StrOptions({"balanced"}), None],
        "store_cv_results": ["boolean"],
        "store_cv_values": ["boolean", Hidden(StrOptions({"deprecated"}))],
    }

    def __init__(
        self,
        alphas: ArrayLike | float = (0.1, 1.0, 10.0),
        *,
        fit_intercept: bool = True,
        scoring: Literal["accuracy", "adjusted_mutual_info_score", "adjusted_rand_score", "average_precision", "balanced_accuracy", "completeness_score", "d2_absolute_error_score", "d2_brier_score", "d2_log_loss_score", "explained_variance", "f1", "f1_macro", "f1_micro", "f1_samples", "f1_weighted", "fowlkes_mallows_score", "homogeneity_score", "jaccard", "jaccard_macro", "jaccard_micro", "jaccard_samples", "jaccard_weighted", "matthews_corrcoef", "mutual_info_score", "neg_brier_score", "neg_log_loss", "neg_max_error", "neg_mean_absolute_error", "neg_mean_absolute_percentage_error", "neg_mean_gamma_deviance", "neg_mean_poisson_deviance", "neg_mean_squared_error", "neg_mean_squared_log_error", "neg_median_absolute_error", "neg_negative_likelihood_ratio", "neg_root_mean_squared_error", "neg_root_mean_squared_log_error", "normalized_mutual_info_score", "positive_likelihood_ratio", "precision", "precision_macro", "precision_micro", "precision_samples", "precision_weighted", "r2", "rand_score", "recall", "recall_macro", "recall_micro", "recall_samples", "recall_weighted", "roc_auc", "roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr", "roc_auc_ovr_weighted", "top_k_accuracy", "v_measure_score"] | Callable | None = None,
        cv: Any = None,
        class_weight: dict | Literal["balanced"] | None = None,
        store_cv_results: bool = False,
        store_cv_values: bool | Literal["deprecated"] = "deprecated",
    ) -> None:
        self.alphas = alphas
        self.fit_intercept = fit_intercept
        self.scoring = scoring
        self.cv = cv
        self.class_weight = class_weight
        self.store_cv_results = store_cv_results
        self.store_cv_values = store_cv_values


def ridge_regression(
    X, y, alpha, *, sample_weight=None, solver="auto", max_iter=None, tol=1e-4, verbose=0, positive=False, random_state=None, return_n_iter=False, return_intercept=False,
    check_input=True
):
    """The coefficients of a ridge regression without a constant term, or with one if `return_intercept` is set."""
    if positive and solver not in ("auto", "lbfgs"):
        raise ValueError(f"When positive=True, only 'lbfgs' solver can be used. Please change solver {solver} to 'lbfgs' or set positive=False.")
    if return_intercept and solver not in ("sag", "auto"):
        raise ValueError("In Ridge, only 'sag' solver can directly fit the intercept. Please change solver to 'sag' or set return_intercept=False.")
    X = check_array(X, accept_sparse=["csr", "csc", "coo"], dtype=[np.float64, np.float32])
    m = Ridge(alpha, fit_intercept=return_intercept, solver="sag" if return_intercept else solver, max_iter=max_iter, tol=tol, positive=positive, random_state=random_state)
    m.fit(X, y, sample_weight)
    out = (m.coef_,) + ((m.n_iter_,) if return_n_iter else ()) + ((m.intercept_,) if return_intercept else ())
    return out if len(out) > 1 else out[0]
