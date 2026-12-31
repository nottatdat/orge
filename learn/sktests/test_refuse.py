"""NaN and infinite values in X are refused exactly where scikit-learn refuses them: every estimator, dense, sparse and single precision, fit and predict.
Blood finds them itself, some of them only in the result of a product, so this looks at the first, a middle and the last row."""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import sklearn.ensemble as E
import sklearn.linear_model as L
import sklearn.tree as T

originals = {n: getattr(m, n) for m in (E, L, T) for n in m.__all__}
import adapter

adapter.load()
# scikit-learn multiplies sparse data here without looking at it, and returns NaN. We refuse it.
UNCHECKED = {"ElasticNet", "Lasso", "MultiTaskElasticNet", "MultiTaskLasso"}
# Its `apply` lets NaN through here, which its `predict` refuses. We refuse both.
UNCHECKED_APPLY = {"GradientBoostingClassifier", "GradientBoostingRegressor"}
X = np.random.default_rng(0).random((60, 5))


def refused(call):
    try:
        call()
    except (ValueError, TypeError):
        return True
    return False


@pytest.mark.parametrize("name", sorted(adapter.CLASSES))
def test_not_finite(name):
    warnings.simplefilter("ignore")
    theirs, ours = originals[name], adapter.CLASSES[name]
    y = X[:, 0] * 2 + 1
    if adapter.is_classifier(ours()):
        y = (y > 2).astype(int)
    if name.startswith("MultiTask"):
        y = np.column_stack([y, y])
    given = {"random_state": 0} if "random_state" in theirs._parameter_constraints else {}
    fitted = [c(**given).fit(X, y) for c in (theirs, ours)]
    for v in (np.nan, np.inf, -np.inf):
        for where in ((0, 0), (31, 2), (59, 4)):
            Z = X.copy()
            Z[where] = v
            for form in (Z, sp.csr_matrix(Z), Z.astype(np.float32)):
                assert refused(lambda: ours(**given).fit(form, y)) == refused(lambda: theirs(**given).fit(form, y)), (v, where, type(form), "fit")
                theirs_too = refused(lambda: fitted[0].predict(form))
                if name in UNCHECKED and sp.issparse(form):
                    theirs_too = True
                assert refused(lambda: fitted[1].predict(form)) == theirs_too, (v, where, type(form), "predict")


METHODS = ["predict_proba", "predict_log_proba", "decision_function", "apply", "decision_path", "staged_predict", "staged_predict_proba", "staged_decision_function", "score"]


@pytest.mark.parametrize("name", sorted(adapter.CLASSES))
def test_not_finite_or_too_large_in_other_methods(name):
    """All other ways to ask a model, and numbers that single precision cannot hold."""
    warnings.simplefilter("ignore")
    theirs, ours = originals[name], adapter.CLASSES[name]
    y = X[:, 0] * 2 + 1
    if adapter.is_classifier(ours()):
        y = (y > 2).astype(int)
    if name.startswith("MultiTask"):
        y = np.column_stack([y, y])
    given = {"random_state": 0} if "random_state" in theirs._parameter_constraints else {}
    fitted = [c(**given).fit(X, y) for c in (theirs, ours)]

    def ask(m, method, Z):
        out = getattr(m, method)(*([Z, y] if method == "score" else [Z]))
        return list(out) if method.startswith("staged") else out

    for method in ["predict", *METHODS]:
        if not hasattr(fitted[0], method):
            continue
        for v in (np.nan, np.inf, 1e39):
            Z = X.copy()
            Z[31, 2] = v
            for form in (Z, sp.csr_matrix(Z)):
                if name in UNCHECKED and sp.issparse(form) and not np.isfinite(v):
                    continue
                if name in UNCHECKED_APPLY and method == "apply" and np.isnan(v):
                    assert refused(lambda: ask(fitted[1], method, form))
                    continue
                with np.errstate(all="ignore"):
                    assert refused(lambda: ask(fitted[1], method, form)) == refused(lambda: ask(fitted[0], method, form)), (method, v, type(form))


def test_numbers_that_overflow_a_score_are_not_refused():
    m = adapter.CLASSES["LinearRegression"]().fit(X, X[:, 0] * 1e10)
    Z = X.copy()
    Z[3, 0] = 1e305
    with np.errstate(over="ignore"):
        assert m.predict(Z)[3] == np.inf and np.isfinite(m.predict(Z)[4])
