"""Logistic regression."""

from __future__ import annotations

import numbers
import warnings
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Callable, Literal

import numpy as np
from sklearn.utils._param_validation import Hidden, Interval, StrOptions

from .. import _compat
from .._compat import is_set
from .._estimator import LinearClassifier, Sparsify, WithFolds, scorer_name, text

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike

OLD = ("C", "Cs", "dual", "intercept_scaling", "multi_class", "penalty", "use_legacy_attributes")


class Logistic(Sparsify, LinearClassifier):
    _takes = frozenset({"sparse"})
    # The parameter for the penalty, its default, the old one with the inverse, and the parameter for the share of L1.
    _penalty: tuple = ("alpha", 1.0, "C", "l1_ratio")

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = self.solver != "liblinear"
        return tags

    def _params(self):
        p = super()._params()
        new, usual, old, share = self._penalty
        given = getattr(self, old)
        if is_set(given):
            if getattr(self, new) != usual:
                raise ValueError(f"You must set either '{new}' or the deprecated '{old}', but not both.")
            _compat.deprecated(f"'{old}' was deprecated in version 1.10 and will be removed in 1.14.")
            p[new] = str(given) if old == "Cs" and isinstance(given, numbers.Integral) else ",".join(repr(1 / float(c)) for c in np.ravel(given))
        if is_set(self.penalty) or getattr(self, share) is None:
            p[share] = text(self._old_penalty(share))
        if self.penalty is None:
            p[new] = "0.0"
        if is_set(self.multi_class):
            self._old_multi_class()
        for name in OLD:
            p.pop(name, None)
        if hasattr(self, "scoring"):
            p.setdefault("scoring", "None")
        return p

    def _old_penalty(self, name):
        """The value of `name`, the share of L1, that older parameters mean."""
        kind, v = self.penalty, getattr(self, name)
        if not is_set(kind):
            _compat.old((1, 8), f"{name}=None", f"leave {name} out")
            return 0.0
        what = f"penalty={kind!r}"
        if kind is None:
            if hasattr(self, "cv"):
                raise ValueError("LogisticRegressionCV has nothing to choose with penalty=None: use LogisticRegression(alpha=0).")
            _compat.old((1, 8), what, "use alpha=0")
            if self.alpha not in (0, 1):
                raise _compat.contradiction(what, "alpha", self.alpha)
            if is_set(self.C) and self.C not in (1, np.inf):
                warnings.warn("Setting penalty=None will ignore the C and l1_ratio parameters")
            return 0.0
        if kind == "elasticnet":
            if v is None:
                raise ValueError(f"{name} must be specified when penalty is elasticnet.")
            _compat.old((1, 8), what, f"leave it out, {name} says it all")
            return v
        want = float(kind == "l1")
        new = [want] if hasattr(self, "cv") else want
        _compat.old((1, 8), what, f"use {name}={new:g}" if new is want else f"use {name}={new}")
        given = np.ravel(0.0 if v is None else v).astype(float)
        if given.any() and (given != want).any():
            raise _compat.contradiction(what, name, v)
        return new

    def _old_multi_class(self):
        kind, n = self.multi_class, len(self._class_lists[0])
        if kind == "ovr" and n > 2:
            raise ValueError(f"{self._name}(multi_class='ovr') no longer exists for {n} classes: use sklearn.multiclass.OneVsRestClassifier({self._name}(...)).")
        if kind == "multinomial" and n == 2:
            raise ValueError(f"{self._name}(multi_class='multinomial') no longer exists for two classes: leave multi_class out. With an L2 penalty, half the alpha gives the same probabilities.")
        _compat.old((1, 5), f"multi_class={kind!r}", "leave it out, the model is the same")

    def _check(self, X, y, **more):
        if self.solver == "liblinear":
            _compat.deprecated("The solver 'liblinear' was deprecated in version 1.10 and will be removed in 1.12.")
        for name in ("dual", "intercept_scaling", "use_legacy_attributes"):
            if is_set(getattr(self, name, "deprecated")):
                _compat.deprecated(f"The parameter '{name}' was deprecated in version 1.10 and will be removed in 1.12.")
        X, y = super()._check(X, y, **more)
        if self.dual is True and self.solver not in ("auto", "liblinear"):
            raise ValueError(f"Solver {self.solver} supports only dual=False, got dual=True")
        return X, y

    def _store(self, name, v):
        if self.solver == "liblinear":
            self._dtype = np.dtype(np.float64)  # the type that scikit-learn gives here
        super()._store(name, v)

    def predict_proba(self, X: MatrixLike) -> np.ndarray:
        """Probabilities of the classes, one column each."""
        return self._ask(X, "proba")

    def predict_log_proba(self, X: MatrixLike) -> np.ndarray:
        """Logarithms of the probabilities."""
        return self._ask(X, "log_proba")


class LogisticRegression(Logistic):
    """Logistic regression with an L2, L1 or mixed penalty, for two or more classes.

    Parameters
    ----------
    alpha : default=1.0
        Strength of the penalty; 0 means none.
    C : default='deprecated'
        Old name for the inverse of `alpha`.
    l1_ratio : default=0.0
        Share of the L1 penalty: 0 is ridge, 1 is lasso.
    dual : default='deprecated'
        Old parameter of the liblinear solver; the optimum is the same.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    fit_intercept : default=True
        Fit a constant term.
    intercept_scaling : default='deprecated'
        Old parameter of the liblinear solver.
    class_weight : default=None
        Weight of every class: a dict, None for equal ones, or "balanced" for weights against their frequency.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    solver : default='auto'
        The method. All reach the same optimum within `tol`.
    max_iter : default=100
        Most iterations, passes over the data or rounds.
    verbose : default=0
        Has no effect: nothing is printed.
    warm_start : default=False
        Continue from the last fit.
    penalty : default='deprecated'
        Old name for the choice that `l1_ratio` and `alpha` make.
    multi_class : default='deprecated'
        Old parameter: an error where it would ask for another model than the usual one.
    n_jobs : default=None
        Old parameter: number of threads. It never changes a result.
    """

    _parameter_constraints: dict = {
        "alpha": [Interval(Real, 0.0, None, closed="left")],
        "C": [Interval(Real, 0, None, closed="right"), Hidden(StrOptions({"deprecated"}))],
        "l1_ratio": [Interval(Real, 0, 1, closed="both"), None],
        "dual": ["boolean", Hidden(StrOptions({"deprecated"}))],
        "tol": [Interval(Real, 0, None, closed="left")],
        "fit_intercept": ["boolean"],
        "intercept_scaling": [Interval(Real, 0, None, closed="neither"), Hidden(StrOptions({"deprecated"}))],
        "class_weight": [dict, StrOptions({"balanced"}), None],
        "random_state": ["random_state"],
        "solver": [StrOptions({"auto", "lbfgs", "liblinear", "newton-cd", "newton-cd-gram", "newton-cg", "newton-cholesky", "sag", "saga"})],
        "max_iter": [Interval(Integral, 0, None, closed="left")],
        "verbose": ["verbose"],
        "warm_start": ["boolean"],
        "penalty": [StrOptions({"elasticnet", "l1", "l2"}), None, Hidden(StrOptions({"deprecated"}))],
        "multi_class": [StrOptions({"auto", "multinomial", "ovr"}), Hidden(StrOptions({"deprecated"}))],
        "n_jobs": [None, Integral],
    }

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        C: float | Literal["deprecated"] = "deprecated",
        l1_ratio: float | None = 0.0,
        dual: bool | Literal["deprecated"] = "deprecated",
        tol: float = 0.0001,
        fit_intercept: bool = True,
        intercept_scaling: float | Literal["deprecated"] = "deprecated",
        class_weight: dict | Literal["balanced"] | None = None,
        random_state: int | np.random.RandomState | None = None,
        solver: Literal["auto", "lbfgs", "liblinear", "newton-cd", "newton-cd-gram", "newton-cg", "newton-cholesky", "sag", "saga"] = "auto",
        max_iter: int = 100,
        verbose: int | bool = 0,
        warm_start: bool = False,
        penalty: Literal["elasticnet", "l1", "l2", "deprecated"] | None = "deprecated",
        multi_class: Literal["auto", "multinomial", "ovr", "deprecated"] = "deprecated",
        n_jobs: int | None = None,
    ) -> None:
        self.alpha = alpha
        self.C = C
        self.l1_ratio = l1_ratio
        self.dual = dual
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.intercept_scaling = intercept_scaling
        self.class_weight = class_weight
        self.random_state = random_state
        self.solver = solver
        self.max_iter = max_iter
        self.verbose = verbose
        self.warm_start = warm_start
        self.penalty = penalty
        self.multi_class = multi_class
        self.n_jobs = n_jobs

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """Fits the model to X and the classes y."""
        if self.n_jobs is not None:
            _compat.old((1, 8), f"n_jobs={self.n_jobs}", "leave it out, `threadpoolctl.threadpool_limits` or OMP_NUM_THREADS set the threads")
        init = None
        if self.warm_start and hasattr(self, "coef_"):
            coef = self.coef_.toarray() if hasattr(self.coef_, "toarray") else self.coef_
            init = np.concatenate([coef.ravel(), self.intercept_] if self.fit_intercept else [coef.ravel()])
        return self._fit(X, y, sample_weight, init)


class LogisticRegressionCV(WithFolds, Logistic):
    """Logistic regression that chooses its penalties by cross-validation.

    Parameters
    ----------
    alphas : default=10
        Penalties to try: a list, or how many to place along the path where a number is allowed.
    Cs : default='deprecated'
        Old name for the inverses of `alphas`.
    l1_ratios : default=(0.0,)
        Shares of the L1 penalty to try.
    fit_intercept : default=True
        Fit a constant term.
    cv : default=None
        Folds: a number, a splitter, or an iterable of (train, test) indices.
    dual : default='deprecated'
        Old parameter of the liblinear solver; the optimum is the same.
    scoring : default='warn'
        Name of the score to choose by. Python functions are not supported.
    solver : default='auto'
        The method. All reach the same optimum within `tol`.
    tol : default=0.0001
        When to stop: the change or error that is small enough.
    max_iter : default=100
        Most iterations, passes over the data or rounds.
    class_weight : default=None
        Weight of every class: a dict, None for equal ones, or "balanced" for weights against their frequency.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    verbose : default=0
        Has no effect: nothing is printed.
    refit : default=True
        Fit all rows with the best penalty; otherwise average the coefficients of the folds.
    intercept_scaling : default='deprecated'
        Old parameter of the liblinear solver.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    use_legacy_attributes : default='deprecated'
        Old layout of the fitted attributes: one entry per class.
    penalty : default='deprecated'
        Old name for the choice that `l1_ratios` makes.
    multi_class : default='deprecated'
        Old parameter: an error where it would ask for another model than the usual one.
    """

    _parameter_constraints: dict = {
        "alphas": [Interval(Integral, 1, None, closed="left"), "array-like"],
        "Cs": [Interval(Integral, 1, None, closed="left"), "array-like", Hidden(StrOptions({"deprecated"}))],
        "l1_ratios": ["array-like", None],
        "fit_intercept": ["boolean"],
        "cv": ["cv_object"],
        "dual": ["boolean", Hidden(StrOptions({"deprecated"}))],
        "scoring": [StrOptions({"accuracy", "adjusted_mutual_info_score", "adjusted_rand_score", "average_precision", "balanced_accuracy", "completeness_score", "d2_absolute_error_score", "d2_brier_score", "d2_log_loss_score", "explained_variance", "f1", "f1_macro", "f1_micro", "f1_samples", "f1_weighted", "fowlkes_mallows_score", "homogeneity_score", "jaccard", "jaccard_macro", "jaccard_micro", "jaccard_samples", "jaccard_weighted", "matthews_corrcoef", "mutual_info_score", "neg_brier_score", "neg_log_loss", "neg_max_error", "neg_mean_absolute_error", "neg_mean_absolute_percentage_error", "neg_mean_gamma_deviance", "neg_mean_poisson_deviance", "neg_mean_squared_error", "neg_mean_squared_log_error", "neg_median_absolute_error", "neg_negative_likelihood_ratio", "neg_root_mean_squared_error", "neg_root_mean_squared_log_error", "normalized_mutual_info_score", "positive_likelihood_ratio", "precision", "precision_macro", "precision_micro", "precision_samples", "precision_weighted", "r2", "rand_score", "recall", "recall_macro", "recall_micro", "recall_samples", "recall_weighted", "roc_auc", "roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr", "roc_auc_ovr_weighted", "top_k_accuracy", "v_measure_score"}), callable, None, Hidden(StrOptions({"warn"}))],
        "solver": [StrOptions({"auto", "lbfgs", "liblinear", "newton-cd", "newton-cd-gram", "newton-cg", "newton-cholesky", "sag", "saga"})],
        "tol": [Interval(Real, 0, None, closed="left")],
        "max_iter": [Interval(Integral, 0, None, closed="left")],
        "class_weight": [dict, StrOptions({"balanced"}), None],
        "n_jobs": [None, Integral],
        "verbose": ["verbose"],
        "refit": ["boolean"],
        "intercept_scaling": [Interval(Real, 0, None, closed="neither"), Hidden(StrOptions({"deprecated"}))],
        "random_state": ["random_state"],
        "use_legacy_attributes": ["boolean", Hidden(StrOptions({"deprecated"}))],
        "penalty": [StrOptions({"elasticnet", "l1", "l2"}), None, Hidden(StrOptions({"deprecated"}))],
        "multi_class": [StrOptions({"auto", "multinomial", "ovr"}), Hidden(StrOptions({"deprecated"}))],
    }

    def __init__(
        self,
        *,
        alphas: int | ArrayLike = 10,
        Cs: int | ArrayLike | Literal["deprecated"] = "deprecated",
        l1_ratios: ArrayLike | None = (0.0,),
        fit_intercept: bool = True,
        cv: Any = None,
        dual: bool | Literal["deprecated"] = "deprecated",
        scoring: Literal["accuracy", "adjusted_mutual_info_score", "adjusted_rand_score", "average_precision", "balanced_accuracy", "completeness_score", "d2_absolute_error_score", "d2_brier_score", "d2_log_loss_score", "explained_variance", "f1", "f1_macro", "f1_micro", "f1_samples", "f1_weighted", "fowlkes_mallows_score", "homogeneity_score", "jaccard", "jaccard_macro", "jaccard_micro", "jaccard_samples", "jaccard_weighted", "matthews_corrcoef", "mutual_info_score", "neg_brier_score", "neg_log_loss", "neg_max_error", "neg_mean_absolute_error", "neg_mean_absolute_percentage_error", "neg_mean_gamma_deviance", "neg_mean_poisson_deviance", "neg_mean_squared_error", "neg_mean_squared_log_error", "neg_median_absolute_error", "neg_negative_likelihood_ratio", "neg_root_mean_squared_error", "neg_root_mean_squared_log_error", "normalized_mutual_info_score", "positive_likelihood_ratio", "precision", "precision_macro", "precision_micro", "precision_samples", "precision_weighted", "r2", "rand_score", "recall", "recall_macro", "recall_micro", "recall_samples", "recall_weighted", "roc_auc", "roc_auc_ovo", "roc_auc_ovo_weighted", "roc_auc_ovr", "roc_auc_ovr_weighted", "top_k_accuracy", "v_measure_score"] | Callable | Literal["warn"] | None = "warn",
        solver: Literal["auto", "lbfgs", "liblinear", "newton-cd", "newton-cd-gram", "newton-cg", "newton-cholesky", "sag", "saga"] = "auto",
        tol: float = 0.0001,
        max_iter: int = 100,
        class_weight: dict | Literal["balanced"] | None = None,
        n_jobs: int | None = None,
        verbose: int | bool = 0,
        refit: bool = True,
        intercept_scaling: float | Literal["deprecated"] = "deprecated",
        random_state: int | np.random.RandomState | None = None,
        use_legacy_attributes: bool | Literal["deprecated"] = "deprecated",
        penalty: Literal["elasticnet", "l1", "l2", "deprecated"] | None = "deprecated",
        multi_class: Literal["auto", "multinomial", "ovr", "deprecated"] = "deprecated",
    ) -> None:
        self.alphas = alphas
        self.Cs = Cs
        self.l1_ratios = l1_ratios
        self.fit_intercept = fit_intercept
        self.cv = cv
        self.dual = dual
        self.scoring = scoring
        self.solver = solver
        self.tol = tol
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.refit = refit
        self.intercept_scaling = intercept_scaling
        self.random_state = random_state
        self.use_legacy_attributes = use_legacy_attributes
        self.penalty = penalty
        self.multi_class = multi_class

    _penalty = ("alphas", 10, "Cs", "l1_ratios")

    @property
    def C_(self):
        """The inverse of the best penalty."""
        return 1 / self.alpha_

    @property
    def Cs_(self):
        """The inverses of the penalties."""
        return 1 / self.alphas_

    def _check(self, X, y, **more):
        if isinstance(self.scoring, str) and self.scoring == "warn":
            _compat.deprecated("The default value of the parameter 'scoring' will change from None, i.e. accuracy, to 'neg_log_loss' in version 1.11.")
        return super()._check(X, y, **more)

    def _store(self, name, v):
        if name == "n_iter_":
            self.n_iter_ = v.astype(np.int32)
        elif name in ("coefs_paths_", "scores_", "alphas_", "l1_ratios_"):
            super()._store(name, v.astype(self._dtype))
        elif name in ("alpha_", "l1_ratio_"):
            super()._store(name, float(v))
        else:
            super()._store(name, v)

    def _receive(self):
        super()._receive()
        if is_set(self.Cs) and not self.refit:
            # The mean over the folds is that of C, not of alpha.
            best = [np.unravel_index(s.T.argmax(), s.T.shape)[0] for s in self.scores_]
            self.alpha_ = float(1 / np.mean(self.Cs_[best]))
        if self.use_legacy_attributes is True:
            keys = self.classes_[-self.coefs_paths_.shape[3]:]
            self.alpha_, self.l1_ratio_ = (np.full(len(keys), v) for v in (self.alpha_, self.l1_ratio_))
            self.coefs_paths_ = {k: self.coefs_paths_[:, :, :, i].swapaxes(1, 2) for i, k in enumerate(keys)}
            self.scores_ = {k: self.scores_.swapaxes(1, 2).copy() for k in keys}
            self.n_iter_ = self.n_iter_.swapaxes(1, 2)[None]

    def fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None, **params) -> Self:
        """Chooses the penalties and fits the model. With metadata routing, `params` go to the splitter."""
        return self._fit(X, y, sample_weight, split=self._split_params(params, sample_weight=sample_weight))

    def score(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None, **unused) -> float:
        """The score that `scoring` names, or the accuracy."""
        X = self._input(X)
        self._write_back()
        codes = np.searchsorted(self.classes_, y)
        scoring = None if self.scoring == "warn" else scorer_name("LogisticRegressionCV", self.scoring)
        return self._heard(X, self._model.score, codes, sample_weight, scoring or "accuracy")
