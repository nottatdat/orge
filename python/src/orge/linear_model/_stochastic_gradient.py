"""Stochastic gradient descent. What `partial_fit` needs to go on goes to Blood as numbers to start from."""

from __future__ import annotations

from numbers import Integral, Real
from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.sparse as sp
from sklearn.utils._param_validation import Interval, Options, StrOptions
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import _check_partial_fit_first_call

from .. import _compat
from .._estimator import Estimator, LinearClassifier, Regressor, Sparsify

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike

HIDDEN = {"standard_coef_": "_standard_coef", "standard_intercept_": "_standard_intercept", "average_coef_": "_average_coef", "average_intercept_": "_average_intercept"}


def full(v):
    return v.toarray() if sp.issparse(v) else np.asarray(v, dtype=np.float64)


class Descent(Estimator):
    _takes = frozenset({"sparse"})
    _extra: dict = {}

    def _params(self):
        p = super()._params()
        if self.eta0 == 0:
            if self.learning_rate != "optimal":
                raise ValueError("eta0 must be > 0")
            _compat.old((1, 8), "eta0=0", 'leave it out, learning_rate="optimal" does not use it')
            del p["eta0"]
        if getattr(self, "power_t", 0) < 0:
            _compat.old((1, 8), f"power_t={self.power_t}", "a negative exponent makes the steps grow, use one of at least 0")
        if getattr(self, "average", True) == 0 and self.average is not False:
            _compat.old((1, 7), "average=0", "use average=False")
            p["average"] = "False"
        return {**p, **self._extra}

    def _rows(self):
        """How many rows of coefficients there are."""
        return 1

    def _start(self, coef, intercept, p):
        """Coefficients to start from, in full, as Blood takes them."""
        k = self._rows()
        if coef is None and intercept is None:
            return None
        coef = np.zeros((k, p)) if coef is None else full(coef)
        intercept = np.zeros(k) if intercept is None else full(intercept)
        if coef.size != k * p or (k > 1 and coef.shape != (k, p)):
            raise ValueError("Provided coef_init does not match dataset.")
        if intercept.size != k or (k > 1 and intercept.shape != (k,)):
            raise ValueError("Provided intercept_init does not match dataset.")
        return np.concatenate([coef.ravel(), intercept.ravel()])

    def _weights(self, sample_weight, X):
        return None if sample_weight is None else _compat.check_sample_weight(sample_weight, X, dtype=X.dtype, allow_all_zero_weights=self.early_stopping)

    def fit(self, X: MatrixLike, y: ArrayLike, coef_init: ArrayLike | None = None, intercept_init: ArrayLike | None = None, sample_weight: ArrayLike | None = None) -> Self:
        """Fits the model to X and y, from the given coefficients if there are any."""
        self._validate_params()
        X, y = self._check(X, y)
        self._flat, self._extra = True, {}
        if self.warm_start and getattr(self, "coef_", None) is not None:
            coef_init = self.coef_ if coef_init is None else coef_init
            intercept_init = self.intercept_ if intercept_init is None else intercept_init
        self._learn_classes(y)
        self._send(X, y, self._weights(sample_weight, X), self._start(coef_init, intercept_init, X.shape[1]))
        return self

    def _learn_classes(self, y):
        pass

    def _go_on(self, X, y, sample_weight, first, **extra):
        X, y = self._check(X, y, reset=first)
        self._flat = True
        init = None
        if not first and getattr(self, "average", False):
            parts = [self._standard_coef, self._standard_intercept, self._average_coef, self._average_intercept]
            init = np.concatenate([full(v).ravel() for v in parts])
        elif not first:
            init = self._start(self.coef_, self.intercept_, X.shape[1])
        # One pass has nothing to compare with, so it needs no tolerance.
        self._extra = {"max_iter": "1", "tol": "None", "t": repr(float(getattr(self, "t_", 1.0))), **extra}
        self._send(X, y, self._weights(sample_weight, X), init)
        return self

    def _no_early_stopping(self):
        if self.early_stopping:
            raise ValueError("early_stopping should be False with partial_fit")

    def _store(self, name, v):
        name = HIDDEN.get(name, name)
        if name in ("n_iter_", "t_"):
            v = int(v) if name == "n_iter_" else float(v)
        elif "coef" in name:
            v = self._shape(v.astype(self._dtype))
        setattr(self, name, v)


class SGDRegressor(Sparsify, Descent, Regressor):
    """Linear regression by stochastic gradient descent, one row at a time.

    Parameters
    ----------
    loss : default='squared_error'
        The loss to minimize.
    penalty : default='l2'
        Kind of the penalty.
    alpha : default=0.0001
        Strength of the penalty; 0 means none.
    l1_ratio : default=0.15
        Share of the L1 penalty: 0 is ridge, 1 is lasso.
    fit_intercept : default=True
        Fit a constant term.
    max_iter : default=1000
        Most iterations, passes over the data or rounds.
    tol : default=0.001
        When to stop: the change or error that is small enough.
    shuffle : default=True
        Mix the rows before every pass.
    verbose : default=0
        Has no effect: nothing is printed.
    epsilon : default=0.1
        Size of an error from which on the loss is linear or counts at all.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    learning_rate : default='invscaling'
        Factor on the step of every round or row, or the name of its schedule.
    eta0 : default=0.01
        First learning rate.
    power_t : default=0.25
        Exponent of the "invscaling" learning rate.
    early_stopping : default=False
        Stop when the score on rows held out no longer improves.
    validation_fraction : default=0.1
        Share of the rows to hold out for early stopping.
    n_iter_no_change : default=5
        Rounds without improvement before stopping.
    warm_start : default=False
        Continue from the last fit.
    average : default=False
        Average the coefficients of all steps, or of those after this many rows.
    """

    _parameter_constraints: dict = {
        "loss": [StrOptions({"epsilon_insensitive", "huber", "squared_epsilon_insensitive", "squared_error"})],
        "penalty": [StrOptions({"elasticnet", "l1", "l2"}), None],
        "alpha": [Interval(Real, 0, None, closed="left")],
        "l1_ratio": [Interval(Real, 0, 1, closed="both"), None],
        "fit_intercept": ["boolean"],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left"), None],
        "shuffle": ["boolean"],
        "verbose": ["verbose"],
        "epsilon": [Interval(Real, 0, None, closed="left")],
        "random_state": ["random_state"],
        "learning_rate": [StrOptions({"adaptive", "constant", "invscaling", "optimal", "pa1", "pa2"})],
        "eta0": [Interval(Real, 0, None, closed="neither"), Options(Real, {0})],
        "power_t": [Interval(Real, 0, None, closed="left"), Interval(Real, None, 0, closed="neither")],
        "early_stopping": ["boolean"],
        "validation_fraction": [Interval(Real, 0, 1, closed="neither")],
        "n_iter_no_change": [Interval(Integral, 1, None, closed="left")],
        "warm_start": ["boolean"],
        "average": [Interval(Integral, 0, None, closed="neither"), "boolean", Options(Real, {0})],
    }

    def __init__(
        self,
        loss: Literal["epsilon_insensitive", "huber", "squared_epsilon_insensitive", "squared_error"] = "squared_error",
        *,
        penalty: Literal["elasticnet", "l1", "l2"] | None = "l2",
        alpha: float = 0.0001,
        l1_ratio: float | None = 0.15,
        fit_intercept: bool = True,
        max_iter: int = 1000,
        tol: float | None = 0.001,
        shuffle: bool = True,
        verbose: int | bool = 0,
        epsilon: float = 0.1,
        random_state: int | np.random.RandomState | None = None,
        learning_rate: Literal["adaptive", "constant", "invscaling", "optimal", "pa1", "pa2"] = "invscaling",
        eta0: float = 0.01,
        power_t: float = 0.25,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 5,
        warm_start: bool = False,
        average: int | bool = False,
    ) -> None:
        self.loss = loss
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.shuffle = shuffle
        self.verbose = verbose
        self.epsilon = epsilon
        self.random_state = random_state
        self.learning_rate = learning_rate
        self.eta0 = eta0
        self.power_t = power_t
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.warm_start = warm_start
        self.average = average

    def _shape(self, coef):
        return coef[0]

    def partial_fit(self, X: MatrixLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> Self:
        """One pass over the data from the current coefficients."""
        self._validate_params()
        first = getattr(self, "coef_", None) is None
        if first:
            self._no_early_stopping()
        return self._go_on(X, y, sample_weight, first)


class DescentClassifier(Sparsify, Descent, LinearClassifier):
    def _shape(self, coef):
        return coef

    def _rows(self):
        k = len(self._class_lists[0])
        return 1 if k == 2 else k

    def _learn_classes(self, y):
        self._known = None
        self._encode(y)

    def _encode(self, y):
        if self._known is None:
            return super()._encode(y)
        # Labels that are not among the known ones get a number that Blood refuses.
        codes = {c: i for i, c in enumerate(self._known)}
        return np.array([[codes.get(c, -1)] for c in y.tolist()], dtype=np.float64)

    def partial_fit(self, X: MatrixLike, y: ArrayLike, classes: ArrayLike | None = None, sample_weight: ArrayLike | None = None) -> Self:
        """One pass over the data from the current coefficients. The first call needs all `classes`."""
        self._validate_params()
        first = not hasattr(self, "classes_")
        if first:
            self._no_early_stopping()
        if first and self.class_weight == "balanced":
            raise ValueError(
                "class_weight 'balanced' is not supported for partial_fit. In order to use 'balanced' weights, use compute_class_weight('balanced', "
                "classes=classes, y=y). In place of y you can use a large enough sample of the full training set target to properly estimate the class "
                "frequency distributions. Pass the resulting weights as the class_weight parameter."
            )
        _check_partial_fit_first_call(self, classes)
        self._known = self.classes_
        self._class_lists = [self.classes_]
        return self._go_on(X, y, sample_weight, first, classes=",".join(str(i) for i in range(len(self.classes_))))


class Perceptron(DescentClassifier):
    """The perceptron: learns only from rows that it gets wrong.

    Parameters
    ----------
    penalty : default=None
        Kind of the penalty.
    alpha : default=0.0001
        Strength of the penalty; 0 means none.
    l1_ratio : default=0.15
        Share of the L1 penalty: 0 is ridge, 1 is lasso.
    fit_intercept : default=True
        Fit a constant term.
    max_iter : default=1000
        Most iterations, passes over the data or rounds.
    tol : default=0.001
        When to stop: the change or error that is small enough.
    shuffle : default=True
        Mix the rows before every pass.
    verbose : default=0
        Has no effect: nothing is printed.
    eta0 : default=1.0
        First learning rate.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    random_state : default=0
        Seed. The random numbers are not those of scikit-learn.
    early_stopping : default=False
        Stop when the score on rows held out no longer improves.
    validation_fraction : default=0.1
        Share of the rows to hold out for early stopping.
    n_iter_no_change : default=5
        Rounds without improvement before stopping.
    class_weight : default=None
        Weight of every class: a dict, None for equal ones, or "balanced" for weights against their frequency.
    warm_start : default=False
        Continue from the last fit.
    """

    _parameter_constraints: dict = {
        "penalty": [StrOptions({"elasticnet", "l1", "l2"}), None],
        "alpha": [Interval(Real, 0, None, closed="left")],
        "l1_ratio": [Interval(Real, 0, 1, closed="both")],
        "fit_intercept": ["boolean"],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left"), None],
        "shuffle": ["boolean"],
        "verbose": ["verbose"],
        "eta0": [Interval(Real, 0, None, closed="neither")],
        "n_jobs": [Integral, None],
        "random_state": ["random_state"],
        "early_stopping": ["boolean"],
        "validation_fraction": [Interval(Real, 0, 1, closed="neither")],
        "n_iter_no_change": [Interval(Integral, 1, None, closed="left")],
        "class_weight": [StrOptions({"balanced"}), dict, None],
        "warm_start": ["boolean"],
    }

    def __init__(
        self,
        *,
        penalty: Literal["elasticnet", "l1", "l2"] | None = None,
        alpha: float = 0.0001,
        l1_ratio: float = 0.15,
        fit_intercept: bool = True,
        max_iter: int = 1000,
        tol: float | None = 0.001,
        shuffle: bool = True,
        verbose: int | bool = 0,
        eta0: float = 1.0,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = 0,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 5,
        class_weight: Literal["balanced"] | dict | None = None,
        warm_start: bool = False,
    ) -> None:
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.shuffle = shuffle
        self.verbose = verbose
        self.eta0 = eta0
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.class_weight = class_weight
        self.warm_start = warm_start


class SGDClassifier(DescentClassifier):
    """Linear classifiers by stochastic gradient descent, one row at a time: support vector machine, logistic regression and others.

    Parameters
    ----------
    loss : default='hinge'
        The loss to minimize.
    penalty : default='l2'
        Kind of the penalty.
    alpha : default=0.0001
        Strength of the penalty; 0 means none.
    l1_ratio : default=0.15
        Share of the L1 penalty: 0 is ridge, 1 is lasso.
    fit_intercept : default=True
        Fit a constant term.
    max_iter : default=1000
        Most iterations, passes over the data or rounds.
    tol : default=0.001
        When to stop: the change or error that is small enough.
    shuffle : default=True
        Mix the rows before every pass.
    verbose : default=0
        Has no effect: nothing is printed.
    epsilon : default=0.1
        Size of an error from which on the loss is linear or counts at all.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    learning_rate : default='optimal'
        Factor on the step of every round or row, or the name of its schedule.
    eta0 : default=0.01
        First learning rate.
    power_t : default=0.5
        Exponent of the "invscaling" learning rate.
    early_stopping : default=False
        Stop when the score on rows held out no longer improves.
    validation_fraction : default=0.1
        Share of the rows to hold out for early stopping.
    n_iter_no_change : default=5
        Rounds without improvement before stopping.
    class_weight : default=None
        Weight of every class: a dict, None for equal ones, or "balanced" for weights against their frequency.
    warm_start : default=False
        Continue from the last fit.
    average : default=False
        Average the coefficients of all steps, or of those after this many rows.
    """

    _parameter_constraints: dict = {
        "loss": [StrOptions({"epsilon_insensitive", "hinge", "huber", "log_loss", "modified_huber", "perceptron", "squared_epsilon_insensitive", "squared_error", "squared_hinge"})],
        "penalty": [StrOptions({"elasticnet", "l1", "l2"}), None],
        "alpha": [Interval(Real, 0, None, closed="left")],
        "l1_ratio": [Interval(Real, 0, 1, closed="both"), None],
        "fit_intercept": ["boolean"],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left"), None],
        "shuffle": ["boolean"],
        "verbose": ["verbose"],
        "epsilon": [Interval(Real, 0, None, closed="left")],
        "n_jobs": [Integral, None],
        "random_state": ["random_state"],
        "learning_rate": [StrOptions({"adaptive", "constant", "invscaling", "optimal", "pa1", "pa2"})],
        "eta0": [Interval(Real, 0, None, closed="neither"), Options(Real, {0})],
        "power_t": [Interval(Real, 0, None, closed="left"), Interval(Real, None, 0, closed="neither")],
        "early_stopping": ["boolean"],
        "validation_fraction": [Interval(Real, 0, 1, closed="neither")],
        "n_iter_no_change": [Interval(Integral, 1, None, closed="left")],
        "class_weight": [StrOptions({"balanced"}), dict, None],
        "warm_start": ["boolean"],
        "average": [Interval(Integral, 0, None, closed="neither"), "boolean", Options(Real, {0})],
    }

    def __init__(
        self,
        loss: Literal["epsilon_insensitive", "hinge", "huber", "log_loss", "modified_huber", "perceptron", "squared_epsilon_insensitive", "squared_error", "squared_hinge"] = "hinge",
        *,
        penalty: Literal["elasticnet", "l1", "l2"] | None = "l2",
        alpha: float = 0.0001,
        l1_ratio: float | None = 0.15,
        fit_intercept: bool = True,
        max_iter: int = 1000,
        tol: float | None = 0.001,
        shuffle: bool = True,
        verbose: int | bool = 0,
        epsilon: float = 0.1,
        n_jobs: int | None = None,
        random_state: int | np.random.RandomState | None = None,
        learning_rate: Literal["adaptive", "constant", "invscaling", "optimal", "pa1", "pa2"] = "optimal",
        eta0: float = 0.01,
        power_t: float = 0.5,
        early_stopping: bool = False,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 5,
        class_weight: Literal["balanced"] | dict | None = None,
        warm_start: bool = False,
        average: int | bool = False,
    ) -> None:
        self.loss = loss
        self.penalty = penalty
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.shuffle = shuffle
        self.verbose = verbose
        self.epsilon = epsilon
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.learning_rate = learning_rate
        self.eta0 = eta0
        self.power_t = power_t
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.class_weight = class_weight
        self.warm_start = warm_start
        self.average = average

    def _has_probabilities(self):
        if self.loss not in ("log_loss", "modified_huber"):
            raise AttributeError("probability estimates are not available for loss=%r" % self.loss)
        return True

    @available_if(_has_probabilities)
    def predict_proba(self, X: MatrixLike) -> np.ndarray:
        """Probabilities of the classes, one column each."""
        return self._ask(X, "proba")

    @available_if(_has_probabilities)
    def predict_log_proba(self, X: MatrixLike) -> np.ndarray:
        """Logarithms of the probabilities."""
        return self._ask(X, "log_proba")
