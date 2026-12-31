"""scikit-learn's own rules for estimators."""

import pytest
import sklearn.exceptions
from estimators import OURS, THEIRS
from sklearn.utils.estimator_checks import parametrize_with_checks

import orge.linear_model as L
import orge.tree as T

ALL = [cls(max_iter=20) if "Hist" in name else cls(n_estimators=5) if "n_estimators" in cls._parameter_constraints else cls() for name, cls in OURS.items()]
ALL += [
    L.LogisticRegression(l1_ratio=1, solver="saga"), L.Ridge(solver="sag"), L.Ridge(positive=True), L.RidgeCV(cv=3), L.ElasticNet(positive=True), L.SGDClassifier(loss="log_loss"),
    OURS["BaggingRegressor"](T.ExtraTreeRegressor(), 3), OURS["GradientBoostingClassifier"](n_estimators=3, subsample=0.5), OURS["RandomForestClassifier"](3, oob_score=False, max_samples=0.5),
]

KNOWN = {("LogisticRegressionCV", "check_non_transformer_estimators_n_iter"): "a fit that starts from the last one can need no step at all, and `n_iter_` says so"}


def theirs(estimator):
    """scikit-learn's estimator of the same name, with the same parameters as far as the installed version has them."""
    out = THEIRS[type(estimator).__name__]()
    known, usual = out.get_params(deep=False), type(estimator)().get_params(deep=False)
    values = {k: v for k, v in estimator.get_params(deep=False).items() if k in known and repr(v) != repr(usual[k])}
    return out.set_params(**{k: theirs(v) if type(v).__name__ in THEIRS else v for k, v in values.items()})


def expected(estimator):
    """The checks that scikit-learn marks as failures of its own class."""
    try:
        from sklearn.utils._test_common.instance_generator import _get_expected_failed_checks

        return _get_expected_failed_checks(theirs(estimator)) or {}
    except ImportError:
        return {}


@parametrize_with_checks(ALL, expected_failed_checks=expected)
def test_check(estimator, check):
    try:
        check(estimator)
    except (AssertionError, ValueError, TypeError, ArithmeticError) as e:
        if isinstance(e, sklearn.exceptions.NotFittedError):
            raise
        name = getattr(check, "func", check).__name__
        if (type(estimator).__name__, name) in KNOWN:
            pytest.xfail(KNOWN[type(estimator).__name__, name])
        try:
            check(theirs(estimator))
        except Exception:
            pytest.xfail("scikit-learn's class fails this check too")
        raise
