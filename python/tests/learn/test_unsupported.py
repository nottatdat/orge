"""What Blood cannot do is an error that names the parameter and says who can."""
import numpy as np
import pytest
from estimators import OURS, data
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression as Theirs
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor as TheirTree

import orge.linear_model as L
import orge.tree as T


def scorer(estimator, X, y):
    return 0.0


def function(*a):
    return True


CASES = [(n, {"scoring": scorer}) for n in ("RidgeCV", "RidgeClassifierCV", "LogisticRegressionCV", "HistGradientBoostingClassifier", "HistGradientBoostingRegressor")]
CASES += [("RidgeCV", {"scoring": make_scorer(lambda a, b: 0.0)})]
CASES += [("RANSACRegressor", {k: function}) for k in ("is_data_valid", "is_model_valid", "loss")]
CASES += [("RANSACRegressor", {"estimator": Theirs()}), ("RANSACRegressor", {"estimator": T.DecisionTreeRegressor()})]
CASES += [(n, {"estimator": e}) for n in ("BaggingRegressor", "AdaBoostRegressor") for e in (TheirTree(), L.Ridge(), make_pipeline(T.DecisionTreeRegressor()))]
CASES += [("GradientBoostingRegressor", {"init": e}) for e in (DummyRegressor(), Theirs())] + [("GradientBoostingClassifier", {"init": DummyClassifier()})]


@pytest.mark.parametrize("name, params", CASES, ids=lambda x: x if isinstance(x, str) else "-".join(x))
def test_refused(name, params):
    (key,) = params
    with pytest.raises(NotImplementedError, match=rf"{name} does not support {key}=.+ scikit-learn's {name} does"):
        OURS[name](**params).fit(*data(name))


def test_monitor():
    with pytest.raises(NotImplementedError, match="monitor=.*function.*scikit-learn's GradientBoostingRegressor does"):
        OURS["GradientBoostingRegressor"]().fit(*data("Ridge"), monitor=function)


def test_known_scorers_as_objects():
    X, y = data("Ridge")
    a = L.RidgeCV(scoring=make_scorer(mean_absolute_error, greater_is_better=False)).fit(X, y)
    assert a.best_score_ == L.RidgeCV(scoring="neg_mean_absolute_error").fit(X, y).best_score_


@pytest.mark.parametrize("name", [n for n in OURS if "verbose" in OURS[n]._parameter_constraints])
def test_verbose_says_that_it_does_nothing(name):
    with pytest.warns(UserWarning, match="`verbose` has no effect"):
        OURS[name](verbose=1).fit(*data(name))


def test_solver_options():
    with pytest.warns(UserWarning, match="`solver_options` has no effect"):
        L.QuantileRegressor(solver_options={"maxiter": 3}).fit(*data("Ridge"))


@pytest.mark.parametrize("name", OURS)
def test_bad_input(name):
    X, y = data(name)
    m = OURS[name]()
    with pytest.raises(ValueError):
        m.fit(X[:10], y[:9])
    if "Hist" not in name:  # takes infinite values, as in scikit-learn
        with pytest.raises(ValueError):
            m.fit(np.where(X > 0.9, np.inf, X), y)
    with pytest.raises(ValueError):
        m.fit(X[0], y[:1])
    m.fit(X, y)
    with pytest.raises(ValueError, match="features"):
        m.predict(X[:, :3])
    with pytest.raises(ValueError):
        m.set_params(nonsense=1)
