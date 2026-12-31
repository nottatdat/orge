"""Shows that the results of the adapter come from Blood: our estimators fit and predict while everything in scikit-learn that could compute an answer raises.

1. No class of ours inherits from one of scikit-learn's estimators or takes a method over from one, except for the listed conversions of input.
2. Compiled solvers, tree builders, losses, linear algebra solvers and every `fit` and `predict` of scikit-learn raise while each of our estimators is
   trained and used. The same traps stop scikit-learn's own estimators, so they do work.
3. The values are those that the library returns: they change with the data that Blood gets, and the C interface was called.
"""
import contextlib
import functools
import inspect
import sys
import types
import warnings

import numpy as np
import pytest
import scipy.linalg
import scipy.optimize
import scipy.sparse.linalg
import sklearn._loss.loss
import sklearn.base
import sklearn.ensemble
import sklearn.linear_model
import sklearn.tree

import adapter
import blood

warnings.filterwarnings("ignore")
adapter.load()

# Taken from scikit-learn: which columns hold categories, and their codes. No result depends on more than the codes.
CONVERSIONS = {"_encode_columns", "_check_categories", "_preprocess_X"}
# Called while an estimator computes; importing any of them again gives the trap.
COMPILED = ["sklearn.linear_model._cd_fast", "sklearn.linear_model._sag_fast", "sklearn.linear_model._sgd_fast", "sklearn.tree._tree", "sklearn.tree._splitter", "sklearn.tree._criterion",
            "sklearn.ensemble._gradient_boosting", "sklearn.ensemble._hist_gradient_boosting.splitting", "sklearn.ensemble._hist_gradient_boosting.histogram", "sklearn.svm._liblinear"]


class Trap(Exception):
    pass


def trap(name, old):
    def f(*a, **k):
        raise Trap(name)
    # scikit-learn asks for the parameters of some functions.
    return functools.wraps(old)(f) if inspect.isfunction(old) else f


@contextlib.contextmanager
def traps():
    undo = []

    def put(owner, name):
        old = owner.__dict__[name]
        undo.append((owner, name, old))
        setattr(owner, name, trap(f"{getattr(owner, '__name__', owner)}.{name}", old))

    # Compiled functions and classes, wherever a Python module has imported them.
    targets = []
    for name in COMPILED:
        module = sys.modules[name]
        targets += [v for k, v in vars(module).items() if not k.startswith("__") and getattr(v, "__module__", None) == name and callable(v)]
    targets += [getattr(scipy.linalg, n) for n in ("solve", "svd", "eigh", "lstsq", "pinvh", "pinv", "cho_solve", "qr", "solve_triangular", "cholesky")]
    targets += [getattr(np.linalg, n) for n in ("solve", "svd", "eigh", "lstsq", "pinv", "qr", "inv")]
    homes = [scipy.linalg, np.linalg, scipy.optimize, scipy.sparse.linalg] + [sys.modules[n] for n in COMPILED]
    targets += [scipy.optimize.minimize, scipy.optimize.linprog, scipy.optimize.nnls, scipy.sparse.linalg.cg, scipy.sparse.linalg.lsqr]
    ids = {id(t) for t in targets}
    for name, module in list(sys.modules.items()):
        if isinstance(module, types.ModuleType) and (module in homes or name.startswith("sklearn.") and (module.__dict__.get("__file__") or "").endswith(".py")):
            for key, value in list(vars(module).items()):
                if id(value) in ids:
                    put(module, key)
    # Loss objects may exist, because they tell which targets are allowed, but not compute.
    for key in ("loss", "loss_gradient", "gradient", "gradient_hessian", "gradient_proba", "fit_intercept_only", "__call__"):
        for owner in [sklearn._loss.loss.BaseLoss] + sklearn._loss.loss.BaseLoss.__subclasses__():
            if key in vars(owner):
                put(owner, key)
    # What scikit-learn's estimators do themselves.
    seen = set()
    for original in [c.ORIGINAL for c in adapter.CLASSES.values()]:
        for owner in original.__mro__:
            if owner in seen or owner in adapter.MIXINS or not owner.__module__.startswith("sklearn.") or owner is sklearn.base.BaseEstimator:
                continue
            seen.add(owner)
            for key in list(vars(owner)):
                if key in ("fit", "partial_fit", "predict", "predict_proba", "decision_function", "path", "apply", "_fit", "_raw_predict", "_decision_function", "_predict_proba_lr", "_partial_fit", "_boost", "staged_predict") \
                        and inspect.isfunction(vars(owner)[key]):
                    put(owner, key)
    try:
        yield len(undo)
    finally:
        for owner, name, old in reversed(undo):
            setattr(owner, name, old)


def rows(name):
    r = np.random.RandomState(1)
    X = r.rand(60, 4)
    y = (X[:, 0] + X[:, 1] > 1).astype(int) if "Class" in name or name in ("LogisticRegression", "LogisticRegressionCV", "Perceptron") else 1 + X @ [20.0, 40.0, 0.0, 20.0] + 0.1 * r.rand(60)
    return X, np.column_stack([y, 2 * y]) if name.startswith("MultiTask") else y


def test_nothing_is_inherited():
    originals = {c.ORIGINAL for c in adapter.CLASSES.values()}
    for name, cls in adapter.CLASSES.items():
        for owner in cls.__mro__:
            assert owner not in originals, (name, owner)
            home = owner.__module__
            if owner is cls or home.startswith("orge."):
                for key, value in vars(owner).items():
                    if inspect.isfunction(value) and (value.__module__ or "").startswith("sklearn"):
                        assert key in CONVERSIONS, (name, key, value)
            else:
                assert owner in adapter.MIXINS or owner is object or home in ("sklearn.base", "sklearn.utils._estimator_html_repr", "sklearn.utils._repr_html.base", "sklearn.utils._metadata_requests"), (name, owner)


@pytest.mark.parametrize("name", list(adapter.CLASSES))
def test_fits_without_scikit_learn(name):
    X, y = rows(name)
    # The usual penalty of quantile regression leaves no coefficients on these data.
    more = {"alpha": 0.01} if name == "QuantileRegressor" else {}
    m = adapter.CLASSES[name](**more)
    blood.CALLS.update(fit=0, predict=0, names=set())
    with traps():
        m.fit(X, y)
        one = m.predict(X)
        for kind in ("predict_proba", "decision_function", "apply", "staged_predict"):
            if hasattr(m, kind):
                out = getattr(m, kind)(X)
                assert len(list(out) if kind.startswith("staged") else out)
        if name not in ("RANSACRegressor", "TheilSenRegressor"):
            again = adapter.CLASSES[name](**more).fit(X, y[::-1].copy()).predict(X)
            assert not np.array_equal(one, again)
    assert blood.CALLS["fit"] >= 1 and blood.CALLS["predict"] >= 1


@pytest.mark.parametrize("name", list(adapter.CLASSES))
def test_the_traps_stop_scikit_learn(name):
    X, y = rows(name)
    with traps() as count:
        assert count > 50
        with pytest.raises(Trap):
            adapter.CLASSES[name].ORIGINAL().fit(X, y)


@pytest.mark.parametrize("name", list(adapter.CLASSES))
def test_the_inner_traps_stop_scikit_learn(name, monkeypatch):
    """Also without a trap on `fit` itself, for the estimators that need a compiled part or a solver."""
    X, y = rows(name)
    original = adapter.CLASSES[name].ORIGINAL
    fit = original.fit
    with traps():
        monkeypatch.setattr(original, "fit", fit)
        try:
            original().fit(X, y)
        except Trap:
            return
    pytest.skip(f"{name} computes in Python alone")


def test_functions_without_scikit_learn():
    X, y = rows("Lasso")
    X, y = X - X.mean(axis=0), y - y.mean()
    calls = {"enet_path": (X, y), "lasso_path": (X, y), "lars_path": (X, y), "lars_path_gram": (X.T @ y, X.T @ X), "orthogonal_mp": (X, y), "orthogonal_mp_gram": (X.T @ X, X.T @ y), "ridge_regression": (X, y, 1.0)}
    for original, ours in adapter.FUNCTIONS.items():
        if original.__name__ in ("plot_tree", "export_graphviz"):
            continue  # scikit-learn draws our trees
        name = original.__name__
        given = {"n_samples": len(X)} if name == "lars_path_gram" else {}
        with traps():
            blood.CALLS.update(fit=0)
            args = calls[name] if name != "export_text" else (adapter.CLASSES["DecisionTreeRegressor"]().fit(X, y),)
            ours(**dict(zip(("Xy", "Gram"), args)), **given) if name == "lars_path_gram" else ours(*args)
            assert blood.CALLS["fit"] >= 1, name
