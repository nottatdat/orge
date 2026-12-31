"""Our classes and functions have the parameters, defaults, tags and methods of the installed scikit-learn."""
import inspect

import numpy as np
import pytest
from estimators import FUNCTIONS, MODULES, OURS, THEIRS, VERSION, data, make

current = pytest.mark.skipif(VERSION != (1, 10), reason="our parameters are those of scikit-learn 1.10")


def parameters(f):
    return [(p.name, p.kind, "eps" if isinstance(p.default, float) and p.default == np.finfo(float).eps else repr(p.default)) for p in inspect.signature(f).parameters.values()]


# What our classes take beyond 1.10, for programs written for 1.6 to 1.9; always after the other parameters.
OLD = {
    "AdaBoostClassifier": {"algorithm": "'deprecated'"},
    "ElasticNetCV": {"n_alphas": "'deprecated'"},
    "LassoCV": {"n_alphas": "'deprecated'"},
    "LogisticRegression": {"penalty": "'deprecated'", "multi_class": "'deprecated'", "n_jobs": "None"},
    "LogisticRegressionCV": {"penalty": "'deprecated'", "multi_class": "'deprecated'"},
    "MultiTaskElasticNetCV": {"n_alphas": "'deprecated'"},
    "MultiTaskLassoCV": {"n_alphas": "'deprecated'"},
    "RidgeCV": {"store_cv_values": "'deprecated'"},
    "RidgeClassifierCV": {"store_cv_values": "'deprecated'"},
    "TheilSenRegressor": {"copy_X": "'deprecated'"},
}


@current
@pytest.mark.parametrize("name", OURS)
def test_parameters(name):
    old = OLD.get(name, {})
    assert parameters(OURS[name].__init__) == parameters(THEIRS[name].__init__) + [(k, inspect.Parameter.KEYWORD_ONLY, v) for k, v in old.items()]
    assert set(OURS[name]._parameter_constraints) == set(THEIRS[name]._parameter_constraints) | set(old)


@current
@pytest.mark.parametrize("name", FUNCTIONS)
def test_function_parameters(name):
    ours, theirs = FUNCTIONS[name]
    assert parameters(ours) == parameters(theirs)


@current
@pytest.mark.parametrize("name", OURS)
def test_methods(name):
    ours, theirs = ({k for k in dir(c) if not k.startswith("_") and callable(getattr(c, k, None))} for c in (OURS[name], THEIRS[name]))
    # `path` is a static method of lasso and elastic net: use `lasso_path` and `enet_path`. Their LarsCV inherits a request for `Xy` that it cannot use.
    known = {"path", "set_callbacks"} | ({"set_fit_request"} if name.endswith("LarsCV") else set()) | ({"decision_function"} if name == "BaggingClassifier" else set())
    assert theirs - ours <= known
    for k in ("fit", "partial_fit", "predict", "predict_proba", "decision_function", "apply", "decision_path", "staged_predict"):
        if hasattr(THEIRS[name], k) and hasattr(OURS[name], k):
            a, b = ([p.name for p in inspect.signature(getattr(c[name], k)).parameters.values() if p.kind != p.VAR_KEYWORD] for c in (OURS, THEIRS))
            assert a == b, k


@current
@pytest.mark.parametrize("name", OURS)
def test_tags(name):
    a, b = (c[name]().__sklearn_tags__() for c in (OURS, THEIRS))
    b.array_api_support = False
    assert a == b


def test_nothing_comes_from_their_estimators():
    for name, cls in OURS.items():
        for base in cls.__mro__:
            root = base.__module__.split(".")[0]
            assert root != "sklearn" or base.__module__ in ("sklearn.base", "sklearn.utils._metadata_requests") or base.__module__.startswith("sklearn.utils._"), (name, base)


@pytest.mark.parametrize("module", MODULES)
def test_missing_names_say_where_they_are(module):
    import sklearn

    theirs = set(getattr(sklearn, module).__all__) - set(MODULES[module].__all__)
    for name in theirs:
        with pytest.raises(ImportError, match=f"from sklearn.{module} import {name}"):
            exec(f"from orge.{module} import {name}")
    with pytest.raises(ImportError):
        exec(f"from orge.{module} import Nonsense")
    assert not hasattr(MODULES[module], "Nonsense")


def kind(v):
    """What a program can notice of a fitted attribute: container, type of the numbers, shape."""
    if isinstance(v, (list, tuple)):
        return type(v).__name__, len(v)
    if isinstance(v, np.ndarray):
        return "array", v.dtype, v.shape
    if isinstance(v, (bool, np.bool_)):
        return "bool"
    if isinstance(v, (int, np.integer)):
        return "int"
    if isinstance(v, (float, np.floating)):
        return "float"
    return "None" if v is None else type(v).__name__


# `init_` is a DummyClassifier or DummyRegressor of scikit-learn; `eps_` is `tol` on the scale of the objective.
ABSENT = {"init_", "eps_"}


@current
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("name", OURS)
def test_fitted_attributes(name, dtype):
    X, y = data(name)
    a, b = (make(c[name]).fit(X.astype(dtype), y) for c in (OURS, THEIRS))
    for k in dir(b):
        if not k.endswith("_") or k.startswith("_") or not hasattr(b, k) or k in ABSENT:
            continue
        assert hasattr(a, k), k
        x, z = kind(getattr(a, k)), kind(getattr(b, k))
        if x[0] == "array" and any(w in name for w in ("Forest", "ExtraTree", "Bagging", "AdaBoost", "Boosting", "RANSAC", "TheilSen", "SGD", "Lars", "Huber")):
            x, z = (x[:2], len(x[2])), (z[:2], len(z[2]))  # lengths can depend on the random stream
        if k in ("active_", "estimators_", "estimators_samples_", "estimators_features_"):
            x, z = x[0], z[0]
        assert x == z, k
    for k in dir(a):
        if k.endswith("_") and not k.startswith("_") and hasattr(a, k):
            assert hasattr(b, k), k
    for k in ("predict", "predict_proba", "predict_log_proba", "decision_function"):
        assert hasattr(a, k) == hasattr(b, k)
        if hasattr(a, k):
            assert kind(getattr(a, k)(X.astype(dtype))) == kind(getattr(b, k)(X.astype(dtype))), k
