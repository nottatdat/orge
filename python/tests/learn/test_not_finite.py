"""NaN and infinity are refused exactly where scikit-learn 1.10 refuses them: in the features at fit and predict, in the target and in the weights."""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
from estimators import CLASSIFIERS, OURS, THEIRS, VERSION, data, make
from sklearn.utils.validation import has_fit_parameter

from orge import linear_model

# scikit-learn multiplies sparse data here without looking at it, and returns NaN. We refuse it.
UNCHECKED = {"ElasticNet", "Lasso", "MultiTaskElasticNet", "MultiTaskLasso"}
VALUES = (np.nan, np.inf, -np.inf)
METHODS = ["predict", "predict_proba", "predict_log_proba", "decision_function", "apply", "decision_path", "staged_predict", "staged_predict_proba", "staged_decision_function", "score"]
TREES = ("Forest", "Tree", "Bagging", "Boosting")


def refused(call):
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            call()
    except (ValueError, TypeError) as e:
        return "NaN" in str(e) or "infinity" in str(e) or str(e)
    return False


def forms(X, place, v):
    Z = X.copy()
    Z[place] = v
    with np.errstate(over="ignore"):
        return Z, sp.csr_matrix(Z), Z.astype(np.float32)


def ask(m, method, Z, y):
    out = getattr(m, method)(*([Z, y] if method == "score" else [Z]))
    return list(out) if method.startswith("staged") else out


def agree(a, b, where):
    assert bool(a) == bool(b), (where, a, b)


@pytest.mark.skipif(VERSION != (1, 10), reason="our rules are those of scikit-learn 1.10")
@pytest.mark.parametrize("name", OURS)
def test_same_as_theirs(name):
    ours, theirs = OURS[name], THEIRS[name]
    X, y = data(name)
    a, b = make(ours).fit(X, y), make(theirs).fit(X, y)
    for v in (*VALUES, 1e39):  # the last one is too large for single precision
        for place in ((0, 0), (41, 2), (79, 3)) if np.isnan(v) or np.isinf(v) or name not in linear_model.__all__ else ():  # their solvers of linear models can fail with such a number
            for form in forms(X, place, v):
                agree(refused(lambda: make(ours).fit(form, y)), refused(lambda: make(theirs).fit(form, y)), (v, place, type(form).__name__, "fit"))
        for k in METHODS:
            if hasattr(b, k):
                for form in forms(X, (41, 2), v):
                    # Its `apply` lets NaN through here, which its `predict` refuses.
                    open_door = name in UNCHECKED and sp.issparse(form) and not np.isfinite(v) or k == "apply" and name.startswith("GradientBoosting") and np.isnan(v)
                    agree(refused(lambda: ask(a, k, form, y)), open_door or refused(lambda: ask(b, k, form, y)), (v, type(form).__name__, k))
        if v == 1e39:
            continue
        t = y.astype(float)
        t[(5, 0) if t.ndim == 2 else 5] = v
        agree(refused(lambda: make(ours).fit(X, t)), refused(lambda: make(theirs).fit(X, t)), (v, "y"))
        if has_fit_parameter(a, "sample_weight"):
            w = np.ones(len(X))
            w[5] = v
            agree(refused(lambda: make(ours).fit(X, y, sample_weight=w)), refused(lambda: make(theirs).fit(X, y, sample_weight=w)), (v, "sample_weight"))


@pytest.mark.parametrize("name", OURS)
def test_what_is_taken(name):
    """The same with every version of scikit-learn: trees take NaN, histogram boosting infinity too, everything else nothing."""
    X, y = data(name)
    m = make(OURS[name]).fit(X, y)
    for v in VALUES:
        Z = X.copy()
        Z[7, 1] = v
        takes = "Hist" in name or np.isnan(v) and any(t in name for t in TREES) and not name.startswith("GradientBoosting")
        assert bool(refused(lambda: make(OURS[name]).fit(Z, y))) == bool(refused(lambda: m.predict(Z))) == (not takes), v
        if not takes:
            for call in (lambda: make(OURS[name]).fit(Z, y), lambda: m.predict(Z)):
                with pytest.raises(ValueError, match="contains (NaN|infinity)"):
                    call()


@pytest.mark.parametrize("name", [n for n in OURS if hasattr(OURS[n], "partial_fit")])
def test_partial_fit(name):
    X, y = data(name)
    X[7, 1] = np.nan
    with pytest.raises(ValueError, match="contains NaN"):
        OURS[name]().partial_fit(X, y, **({"classes": [0, 1]} if name in CLASSIFIERS else {}))


@pytest.mark.skipif(VERSION != (1, 10), reason="the words are those of scikit-learn 1.10")
@pytest.mark.parametrize("name", ["Ridge", "LogisticRegressionCV", "PoissonRegressor", "DecisionTreeRegressor", "RandomForestClassifier", "GradientBoostingRegressor", "AdaBoostClassifier"])
@pytest.mark.parametrize("v", VALUES)
def test_same_words_at_prediction(name, v):
    """Blood finds these numbers, the message is scikit-learn's."""
    X, y = data(name)
    a, b = make(OURS[name]).fit(X, y), make(THEIRS[name]).fit(X, y)
    Z = X.copy()
    Z[41, 2] = v
    for form in (Z, np.asfortranarray(Z), sp.csr_matrix(Z)):
        for method in ("predict", "score"):
            said = []
            for m in (a, b):
                try:
                    ask(m, method, form, y)
                except ValueError as e:
                    said.append(str(e))
            assert len(said) in (0, 2) and len(set(said)) < 2, (method, said)


def test_coefficients_that_are_not_finite():
    """They are the caller's, and so is the result."""
    X, y = data("Ridge")
    m = make(OURS["Ridge"]).fit(X, y)
    m.intercept_ = np.nan
    assert np.isnan(m.predict(X)).all()
