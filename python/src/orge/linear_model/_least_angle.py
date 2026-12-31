"""Least angle regression, the lasso along its path, matching pursuit, and their path functions."""

from __future__ import annotations

from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from sklearn.utils import check_array, check_consistent_length
from sklearn.utils._param_validation import Hidden, Interval, StrOptions, validate_params
from sklearn.utils.validation import validate_data

from .. import _backend, _learn, _threads
from .._estimator import LinearRegressor, WithFolds, text, warn_all

if TYPE_CHECKING:
    from numpy.typing import ArrayLike
    from typing_extensions import Self

    from .._estimator import MatrixLike


class Angle(LinearRegressor):
    _takes = frozenset({"outputs"})
    _narrow = frozenset({"coef_", "intercept_", "alphas_", "coef_path_"})

    def _receive(self):
        # Several targets have facts with a number at the end, which become lists.
        self._lists = {}
        super()._receive()
        for name, parts in self._lists.items():
            setattr(self, name, [parts[t] for t in sorted(parts)])
        del self._lists
        if not self._flat and np.ndim(self.n_iter_):
            self.n_iter_ = [int(k) for k in self.n_iter_]

    def _store(self, name, v):
        name, _, target = name.partition(".")
        if name == "active_":
            v = [int(j) for j in v]
        if target:
            self._lists.setdefault(name, {})[int(target)] = v
        else:
            super()._store(name, v)

    def _check(self, X, y, **more):
        X, y = super()._check(X, y, **more)
        return X, y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y


class AnglePath(Angle):
    def fit(self, X: MatrixLike, y: ArrayLike, Xy: ArrayLike | None = None) -> Self:
        """Fits the model to X and one or more targets y. `Xy` is computed again from them."""
        return self._fit(X, y)


class Lars(AnglePath):
    """Least angle regression: features enter one by one, those with the largest correlation first.

    Parameters
    ----------
    fit_intercept : default=True
        Fit a constant term.
    verbose : default=False
        Has no effect: nothing is printed.
    precompute : default='auto'
        Work on the Gram matrix; it may be given.
    n_nonzero_coefs : default=500
        Most coefficients that may differ from zero.
    eps : default=np.finfo(float).eps
        Length of the path as smallest / largest penalty; for least angle regression, the least pivot of the Cholesky factor.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    fit_path : default=True
        Keep the whole path in `coef_path_`.
    jitter : default=None
        Largest random amount to add to y, against ties.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    """

    _parameter_constraints: dict = {
        "fit_intercept": ["boolean"],
        "verbose": ["verbose"],
        "precompute": ["boolean", StrOptions({"auto"}), np.ndarray, Hidden(None)],
        "n_nonzero_coefs": [Interval(Integral, 1, None, closed="left")],
        "eps": [Interval(Real, 0, None, closed="left")],
        "copy_X": ["boolean"],
        "fit_path": ["boolean"],
        "jitter": [Interval(Real, 0, None, closed="left"), None],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        *,
        fit_intercept: bool = True,
        verbose: int | bool = False,
        precompute: bool | Literal["auto"] | np.ndarray = "auto",
        n_nonzero_coefs: int = 500,
        eps: float = np.finfo(float).eps,
        copy_X: bool = True,
        fit_path: bool = True,
        jitter: float | None = None,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.fit_intercept = fit_intercept
        self.verbose = verbose
        self.precompute = precompute
        self.n_nonzero_coefs = n_nonzero_coefs
        self.eps = eps
        self.copy_X = copy_X
        self.fit_path = fit_path
        self.jitter = jitter
        self.random_state = random_state


class LassoLars(AnglePath):
    """The lasso, solved exactly along its path by least angle regression.

    Parameters
    ----------
    alpha : default=1.0
        Strength of the penalty; 0 means none.
    fit_intercept : default=True
        Fit a constant term.
    verbose : default=False
        Has no effect: nothing is printed.
    precompute : default='auto'
        Work on the Gram matrix; it may be given.
    max_iter : default=500
        Most iterations, passes over the data or rounds.
    eps : default=np.finfo(float).eps
        Length of the path as smallest / largest penalty; for least angle regression, the least pivot of the Cholesky factor.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    fit_path : default=True
        Keep the whole path in `coef_path_`.
    positive : default=False
        Allow no negative coefficients.
    jitter : default=None
        Largest random amount to add to y, against ties.
    random_state : default=None
        Seed. The random numbers are not those of scikit-learn.
    """

    _parameter_constraints: dict = {
        "alpha": [Interval(Real, 0, None, closed="left")],
        "fit_intercept": ["boolean"],
        "verbose": ["verbose"],
        "precompute": ["boolean", StrOptions({"auto"}), np.ndarray, Hidden(None)],
        "max_iter": [Interval(Integral, 0, None, closed="left")],
        "eps": [Interval(Real, 0, None, closed="left")],
        "copy_X": ["boolean"],
        "fit_path": ["boolean"],
        "positive": ["boolean"],
        "jitter": [Interval(Real, 0, None, closed="left"), None],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        alpha: float = 1.0,
        *,
        fit_intercept: bool = True,
        verbose: int | bool = False,
        precompute: bool | Literal["auto"] | np.ndarray = "auto",
        max_iter: int = 500,
        eps: float = np.finfo(float).eps,
        copy_X: bool = True,
        fit_path: bool = True,
        positive: bool = False,
        jitter: float | None = None,
        random_state: int | np.random.RandomState | None = None,
    ) -> None:
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.verbose = verbose
        self.precompute = precompute
        self.max_iter = max_iter
        self.eps = eps
        self.copy_X = copy_X
        self.fit_path = fit_path
        self.positive = positive
        self.jitter = jitter
        self.random_state = random_state


class AngleCV(WithFolds, Angle):
    _takes = frozenset()

    def fit(self, X: MatrixLike, y: ArrayLike, **params) -> Self:
        """Chooses the point of the path and fits the model. With metadata routing, `params` go to the splitter."""
        return self._fit(X, y, split=self._split_params(params))


class LarsCV(AngleCV):
    """Least angle regression that chooses the point of its path by cross-validation.

    Parameters
    ----------
    fit_intercept : default=True
        Fit a constant term.
    verbose : default=False
        Has no effect: nothing is printed.
    max_iter : default=500
        Most iterations, passes over the data or rounds.
    precompute : default='auto'
        Work on the Gram matrix; it may be given.
    cv : default=None
        Folds: a number, a splitter, or an iterable of (train, test) indices.
    max_n_alphas : default=1000
        Most points of the path at which to compare the folds.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    eps : default=np.finfo(float).eps
        Length of the path as smallest / largest penalty; for least angle regression, the least pivot of the Cholesky factor.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    """

    _parameter_constraints: dict = {
        "fit_intercept": ["boolean"],
        "verbose": ["verbose"],
        "max_iter": [Interval(Integral, 0, None, closed="left")],
        "precompute": ["boolean", StrOptions({"auto"}), np.ndarray, Hidden(None)],
        "cv": ["cv_object"],
        "max_n_alphas": [Interval(Integral, 1, None, closed="left")],
        "n_jobs": [Integral, None],
        "eps": [Interval(Real, 0, None, closed="left")],
        "copy_X": ["boolean"],
    }

    def __init__(
        self,
        *,
        fit_intercept: bool = True,
        verbose: int | bool = False,
        max_iter: int = 500,
        precompute: bool | Literal["auto"] | np.ndarray = "auto",
        cv: Any = None,
        max_n_alphas: int = 1000,
        n_jobs: int | None = None,
        eps: float = np.finfo(float).eps,
        copy_X: bool = True,
    ) -> None:
        self.fit_intercept = fit_intercept
        self.verbose = verbose
        self.max_iter = max_iter
        self.precompute = precompute
        self.cv = cv
        self.max_n_alphas = max_n_alphas
        self.n_jobs = n_jobs
        self.eps = eps
        self.copy_X = copy_X


class LassoLarsCV(AngleCV):
    """Lasso along its path, with the penalty chosen by cross-validation.

    Parameters
    ----------
    fit_intercept : default=True
        Fit a constant term.
    verbose : default=False
        Has no effect: nothing is printed.
    max_iter : default=500
        Most iterations, passes over the data or rounds.
    precompute : default='auto'
        Work on the Gram matrix; it may be given.
    cv : default=None
        Folds: a number, a splitter, or an iterable of (train, test) indices.
    max_n_alphas : default=1000
        Most points of the path at which to compare the folds.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    eps : default=np.finfo(float).eps
        Length of the path as smallest / largest penalty; for least angle regression, the least pivot of the Cholesky factor.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    positive : default=False
        Allow no negative coefficients.
    """

    _parameter_constraints: dict = {
        "fit_intercept": ["boolean"],
        "verbose": ["verbose"],
        "max_iter": [Interval(Integral, 0, None, closed="left")],
        "precompute": ["boolean", StrOptions({"auto"}), np.ndarray, Hidden(None)],
        "cv": ["cv_object"],
        "max_n_alphas": [Interval(Integral, 1, None, closed="left")],
        "n_jobs": [Integral, None],
        "eps": [Interval(Real, 0, None, closed="left")],
        "copy_X": ["boolean"],
        "positive": ["boolean"],
    }

    def __init__(
        self,
        *,
        fit_intercept: bool = True,
        verbose: int | bool = False,
        max_iter: int = 500,
        precompute: bool | Literal["auto"] | np.ndarray = "auto",
        cv: Any = None,
        max_n_alphas: int = 1000,
        n_jobs: int | None = None,
        eps: float = np.finfo(float).eps,
        copy_X: bool = True,
        positive: bool = False,
    ) -> None:
        self.fit_intercept = fit_intercept
        self.verbose = verbose
        self.max_iter = max_iter
        self.precompute = precompute
        self.cv = cv
        self.max_n_alphas = max_n_alphas
        self.n_jobs = n_jobs
        self.eps = eps
        self.copy_X = copy_X
        self.positive = positive


class LassoLarsIC(Angle):
    """Lasso along its path, with the penalty chosen by the Akaike or the Bayes information criterion.

    Parameters
    ----------
    criterion : default='aic'
        What a split or a model is judged by.
    fit_intercept : default=True
        Fit a constant term.
    verbose : default=False
        Has no effect: nothing is printed.
    precompute : default='auto'
        Work on the Gram matrix; it may be given.
    max_iter : default=500
        Most iterations, passes over the data or rounds.
    eps : default=np.finfo(float).eps
        Length of the path as smallest / largest penalty; for least angle regression, the least pivot of the Cholesky factor.
    copy_X : default=True
        Accepted for compatibility; X is never changed.
    positive : default=False
        Allow no negative coefficients.
    noise_variance : default=None
        Variance of the noise; None estimates it by least squares.
    """

    _parameter_constraints: dict = {
        "criterion": [StrOptions({"aic", "bic"})],
        "fit_intercept": ["boolean"],
        "verbose": ["verbose"],
        "precompute": ["boolean", StrOptions({"auto"}), np.ndarray, Hidden(None)],
        "max_iter": [Interval(Integral, 0, None, closed="left")],
        "eps": [Interval(Real, 0, None, closed="left")],
        "copy_X": ["boolean"],
        "positive": ["boolean"],
        "noise_variance": [Interval(Real, 0, None, closed="left"), None],
    }

    def __init__(
        self,
        criterion: Literal["aic", "bic"] = "aic",
        *,
        fit_intercept: bool = True,
        verbose: int | bool = False,
        precompute: bool | Literal["auto"] | np.ndarray = "auto",
        max_iter: int = 500,
        eps: float = np.finfo(float).eps,
        copy_X: bool = True,
        positive: bool = False,
        noise_variance: float | None = None,
    ) -> None:
        self.criterion = criterion
        self.fit_intercept = fit_intercept
        self.verbose = verbose
        self.precompute = precompute
        self.max_iter = max_iter
        self.eps = eps
        self.copy_X = copy_X
        self.positive = positive
        self.noise_variance = noise_variance

    _takes = frozenset()

    def fit(self, X: MatrixLike, y: ArrayLike, copy_X: bool | None = None) -> Self:
        """Fits the model to X and y."""
        return self._fit(X, y)


class OrthogonalMatchingPursuit(Angle):
    """Orthogonal matching pursuit: adds the feature that fits the rest best, and fits all chosen ones again.

    Parameters
    ----------
    n_nonzero_coefs : default=None
        Most coefficients that may differ from zero.
    tol : default=None
        When to stop: the change or error that is small enough.
    fit_intercept : default=True
        Fit a constant term.
    precompute : default='auto'
        Work on the Gram matrix; it may be given.
    """

    _parameter_constraints: dict = {
        "n_nonzero_coefs": [Interval(Integral, 1, None, closed="left"), None],
        "tol": [Interval(Real, 0, None, closed="left"), None],
        "fit_intercept": ["boolean"],
        "precompute": [StrOptions({"auto"}), "boolean"],
    }

    def __init__(
        self,
        *,
        n_nonzero_coefs: int | None = None,
        tol: float | None = None,
        fit_intercept: bool = True,
        precompute: Literal["auto"] | bool = "auto",
    ) -> None:
        self.n_nonzero_coefs = n_nonzero_coefs
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.precompute = precompute

    _integers = frozenset({"n_iter_", "n_nonzero_coefs_"})

    def fit(self, X: MatrixLike, y: ArrayLike) -> Self:
        """Fits the model to X and one or more targets y."""
        self.n_nonzero_coefs_ = None
        return self._fit(X, y)


class OrthogonalMatchingPursuitCV(AngleCV):
    """Orthogonal matching pursuit that chooses the number of features by cross-validation.

    Parameters
    ----------
    copy : default=True
        Accepted for compatibility; X is never changed.
    fit_intercept : default=True
        Fit a constant term.
    max_iter : default=None
        Most iterations, passes over the data or rounds.
    cv : default=None
        Folds: a number, a splitter, or an iterable of (train, test) indices.
    n_jobs : default=None
        Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.
    verbose : default=False
        Has no effect: nothing is printed.
    """

    _parameter_constraints: dict = {
        "copy": ["boolean"],
        "fit_intercept": ["boolean"],
        "max_iter": [Interval(Integral, 0, None, closed="left"), None],
        "cv": ["cv_object"],
        "n_jobs": [Integral, None],
        "verbose": ["verbose"],
    }

    def __init__(
        self,
        *,
        copy: bool = True,
        fit_intercept: bool = True,
        max_iter: int | None = None,
        cv: Any = None,
        n_jobs: int | None = None,
        verbose: int | bool = False,
    ) -> None:
        self.copy = copy
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.cv = cv
        self.n_jobs = n_jobs
        self.verbose = verbose

    _integers = frozenset({"n_iter_", "n_nonzero_coefs_"})

    def _check(self, X, y, **more):
        return validate_data(self, X, y, y_numeric=True, ensure_min_features=2)


def _solve(name, X, y, **params):
    d = _learn.Data(X)
    d.set("y", y, 1 if y.ndim == 1 else y.shape[1])
    m = _learn.Model(name, {k: text(v) for k, v in params.items()}, d, threads=_threads.count(), backend=_backend.current())
    warn_all(m)
    return m


def _corners(m, dtype, return_path, return_n_iter):
    alphas, coefs = m.fact("alphas").astype(dtype), m.fact("coefs").astype(dtype)
    n_iter = len(alphas) - 1
    if not return_path:
        alphas, coefs = alphas[-1:], coefs[:, -1]
    out = (alphas, [int(j) for j in m.fact("active")], coefs)
    return out + (n_iter,) if return_n_iter else out


def _common(*arrays):
    kinds = {a.dtype for a in arrays if isinstance(a, np.ndarray)}
    return kinds.pop() if len(kinds) == 1 else np.float64


_PATH: dict = {
    "max_iter": [Interval(Integral, 0, None, closed="left")],
    "alpha_min": [Interval(Real, 0, None, closed="left")],
    "method": [StrOptions({"lar", "lasso"})],
    "copy_X": ["boolean"],
    "eps": [Interval(Real, 0, None, closed="neither"), None],
    "copy_Gram": ["boolean"],
    "verbose": ["verbose"],
    "return_path": ["boolean"],
    "return_n_iter": ["boolean"],
    "positive": ["boolean"],
}


@validate_params(
    {"X": [np.ndarray, None], "y": [np.ndarray, None], "Xy": [np.ndarray, None], "Gram": [StrOptions({"auto"}), "boolean", np.ndarray, None], **_PATH},
    prefer_skip_nested_validation=True,
)
def lars_path(
    X, y, Xy=None, *, Gram=None, max_iter=500, alpha_min=0, method="lar", copy_X=True, eps=np.finfo(float).eps, copy_Gram=True, verbose=0, return_path=True, return_n_iter=False,
    positive=False
):
    """The path of least angle regression or the lasso: returns (alphas, active, coefs) and, if asked for, the number of steps. `Xy` is computed again from X and y."""
    if X is None and Gram is not None:
        raise ValueError("X cannot be None if Gram is not None. Use lars_path_gram to avoid passing X and y.")
    if X is None:
        raise ValueError("X and Gram cannot both be unspecified.")
    m = _solve("lars_path", X, y, precompute=Gram, max_iter=max_iter, alpha_min=alpha_min, method=method, eps=eps, positive=positive)
    return _corners(m, _common(X, y, Xy, Gram), return_path, return_n_iter)


@validate_params({"Xy": [np.ndarray], "Gram": [np.ndarray], "n_samples": [Interval(Integral, 0, None, closed="left")], **_PATH}, prefer_skip_nested_validation=True)
def lars_path_gram(
    Xy, Gram, *, n_samples, max_iter=500, alpha_min=0, method="lar", copy_X=True, eps=np.finfo(float).eps, copy_Gram=True, verbose=0, return_path=True, return_n_iter=False,
    positive=False
):
    """As `lars_path`, from the products X'y and X'X."""
    m = _solve("lars_path_gram", Gram, Xy, n_samples=n_samples, max_iter=max_iter, alpha_min=alpha_min, method=method, eps=eps, positive=positive)
    return _corners(m, _common(Xy, Gram), return_path, return_n_iter)


def _atoms(m, dtype, return_path, return_n_iter):
    coef = np.squeeze(np.moveaxis(m.fact("path"), 0, 1) if return_path else m.fact("coef_").T).astype(dtype)
    steps = m.fact("n_iter_")
    return (coef, [int(k) for k in steps] if np.ndim(steps) else int(steps)) if return_n_iter else coef


@validate_params(
    {
        "X": ["array-like"],
        "y": [np.ndarray],
        "n_nonzero_coefs": [Interval(Integral, 1, None, closed="left"), None],
        "tol": [Interval(Real, 0, None, closed="left"), None],
        "precompute": ["boolean", StrOptions({"auto"})],
        "copy_X": ["boolean"],
        "return_path": ["boolean"],
        "return_n_iter": ["boolean"],
    },
    prefer_skip_nested_validation=True,
)
def orthogonal_mp(X, y, *, n_nonzero_coefs=None, tol=None, precompute=False, copy_X=True, return_path=False, return_n_iter=False):
    """Coefficients of orthogonal matching pursuit for one or more targets, one column each."""
    X = check_array(X)
    y = check_array(y, ensure_2d=False)
    check_consistent_length(X, y)
    m = _solve("orthogonal_mp", X, y, n_nonzero_coefs=n_nonzero_coefs, tol=tol, precompute=precompute, return_path=return_path)
    return _atoms(m, np.float64, return_path, return_n_iter)


@validate_params(
    {
        "Gram": ["array-like"],
        "Xy": ["array-like"],
        "n_nonzero_coefs": [Interval(Integral, 0, None, closed="neither"), None],
        "tol": [Interval(Real, 0, None, closed="left"), None],
        "norms_squared": ["array-like", None],
        "copy_Gram": ["boolean"],
        "copy_Xy": ["boolean"],
        "return_path": ["boolean"],
        "return_n_iter": ["boolean"],
    },
    prefer_skip_nested_validation=True,
)
def orthogonal_mp_gram(Gram, Xy, *, n_nonzero_coefs=None, tol=None, norms_squared=None, copy_Gram=True, copy_Xy=True, return_path=False, return_n_iter=False):
    """As `orthogonal_mp`, from the products X'X and X'y."""
    Gram, Xy = check_array(Gram), np.asarray(Xy)
    m = _solve("orthogonal_mp_gram", Gram, Xy, n_nonzero_coefs=n_nonzero_coefs, tol=tol, norms_squared=norms_squared, return_path=return_path)
    return _atoms(m, Gram.dtype, return_path, return_n_iter)
