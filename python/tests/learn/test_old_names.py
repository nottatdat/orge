"""Parameters and values that scikit-learn 1.6 to 1.9 took and 1.10 no longer does."""
import warnings

import numpy as np
import pytest
import sklearn.linear_model
from estimators import OURS, THEIRS, VERSION, data
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV

# estimator, old spelling, new spelling, version from which scikit-learn calls it old, what the warning names
L1, CV = {"C": 0.5}, {"cv": 3, "scoring": "neg_log_loss"}
SAME = [
    ("LogisticRegression", {"penalty": "l1"}, {"l1_ratio": 1}, (1, 8), "l1_ratio=1"),
    ("LogisticRegression", {"penalty": "l1", "solver": "saga", "tol": 1e-3, "random_state": 0}, {"l1_ratio": 1, "solver": "saga", "tol": 1e-3, "random_state": 0}, (1, 8), "l1_ratio=1"),
    ("LogisticRegression", {"penalty": "l1", "l1_ratio": 1.0}, {"l1_ratio": 1}, (1, 8), "l1_ratio=1"),
    ("LogisticRegression", {"penalty": "l2"}, {}, (1, 8), "l1_ratio=0"),
    ("LogisticRegression", {"penalty": "l2", "l1_ratio": None}, {}, (1, 8), "l1_ratio=0"),
    ("LogisticRegression", {"penalty": "elasticnet", "l1_ratio": 0.3}, {"l1_ratio": 0.3}, (1, 8), "l1_ratio"),
    ("LogisticRegression", {"penalty": None}, {"alpha": 0}, (1, 8), "alpha=0"),
    ("LogisticRegression", {"l1_ratio": None}, {}, (1, 8), "l1_ratio"),
    ("LogisticRegression", {"n_jobs": 2}, {}, (1, 8), "OMP_NUM_THREADS"),
    ("LogisticRegression", {"multi_class": "auto"}, {}, (1, 5), "leave it out"),
    ("LogisticRegression", {"multi_class": "ovr"}, {}, (1, 5), "leave it out"),
    ("LogisticRegressionCV", {"penalty": "l1", **CV}, {"l1_ratios": [1], **CV}, (1, 8), r"l1_ratios=\[1.0\]"),
    ("LogisticRegressionCV", {"penalty": "l2", **CV}, CV, (1, 8), r"l1_ratios=\[0.0\]"),
    ("LogisticRegressionCV", {"penalty": "elasticnet", "l1_ratios": [0.2, 0.8], **CV}, {"l1_ratios": [0.2, 0.8], **CV}, (1, 8), "l1_ratios"),
    ("LogisticRegressionCV", {"l1_ratios": None, **CV}, CV, (1, 8), "l1_ratios"),
    ("LogisticRegressionCV", {"multi_class": "auto", **CV}, CV, (1, 5), "leave it out"),
    *((n, {"n_alphas": 7}, {"alphas": 7}, (1, 7), "alphas=7") for n in ("LassoCV", "ElasticNetCV", "MultiTaskLassoCV", "MultiTaskElasticNetCV")),
    *((n, {"alphas": None}, {}, (1, 7), "alphas=100") for n in ("LassoCV", "ElasticNetCV", "MultiTaskLassoCV", "MultiTaskElasticNetCV")),
    ("LassoCV", {"n_alphas": 7, "alphas": None}, {"alphas": 7}, (1, 7), "alphas=7"),
    ("LassoCV", {"n_alphas": 2, "alphas": [0.1, 0.01]}, {"alphas": [0.1, 0.01]}, (1, 7), "alphas=2"),
    ("RidgeCV", {"store_cv_values": True}, {"store_cv_results": True}, (1, 5), "store_cv_results=True"),
    ("RidgeClassifierCV", {"store_cv_values": True}, {"store_cv_results": True}, (1, 5), "store_cv_results=True"),
    ("TheilSenRegressor", {"copy_X": False, "random_state": 0}, {"random_state": 0}, (1, 6), "leave it out"),
    ("AdaBoostClassifier", {"algorithm": "SAMME", "random_state": 0}, {"random_state": 0}, (1, 6), "leave it out"),
    ("SGDClassifier", {"eta0": 0.0, "random_state": 0}, {"random_state": 0}, (1, 8), "leave it out"),
    ("SGDClassifier", {"average": 0, "random_state": 0}, {"average": False, "random_state": 0}, (1, 7), "average=False"),
    ("SGDRegressor", {"average": 0, "random_state": 0}, {"random_state": 0}, (1, 7), "average=False"),
]
names = [f"{n}-{'-'.join(f'{k}={v}' for k, v in old.items())}" for n, old, *_ in SAME]


def fitted(m):
    return {k: v for k, v in vars(m).items() if k.endswith("_") and not k.startswith("_")}


def equal(a, b):
    a, b = fitted(a), fitted(b)
    assert a.keys() == b.keys()
    for k in a.keys() - {"estimator_"}:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


@pytest.mark.parametrize("name, old, new, since, word", SAME, ids=names)
def test_same_as_the_new_spelling(name, old, new, since, word):
    X, y = data(name)
    m = OURS[name](**old)
    given = m.get_params()
    assert old.items() <= given.items()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        m.fit(X, y)
    seen = [str(w.message) for w in seen if w.category is FutureWarning]
    if VERSION >= since:
        assert len(seen) == 1
        with pytest.warns(FutureWarning, match=f"belongs to older versions of scikit-learn.*{word}"):
            clone(m).fit(X, y)
    else:
        assert not seen
    assert m.get_params() == given == clone(m).get_params()
    equal(m, OURS[name](**new).fit(X, y))
    equal(m, clone(m).fit(X, y))


@pytest.mark.parametrize("name, old", [
    ("LogisticRegression", {"penalty": "l2", "l1_ratio": 0.5}),
    ("LogisticRegression", {"penalty": "l1", "l1_ratio": 0.5}),
    ("LogisticRegression", {"penalty": None, "alpha": 2.0}),
    ("LogisticRegression", {"C": 2.0, "alpha": 2.0}),
    ("LogisticRegressionCV", {"penalty": "l1", "l1_ratios": [0.5, 1]}),
    ("LogisticRegressionCV", {"Cs": 5, "alphas": 7}),
    ("LassoCV", {"n_alphas": 7, "alphas": 8}),
    ("ElasticNetCV", {"n_alphas": 7, "alphas": [0.1, 0.01]}),
    ("RidgeCV", {"store_cv_values": False, "store_cv_results": True}),
])
def test_contradictions(name, old):
    with pytest.raises(ValueError, match="contradicts|but not both"):
        OURS[name](**old).fit(*data(name))


def test_what_is_gone():
    X, y = data("LogisticRegression")
    three = np.digitize(X[:, 0], [0.3, 0.6])
    for name in ("LogisticRegression", "LogisticRegressionCV"):
        with pytest.raises(ValueError, match=rf"OneVsRestClassifier\({name}"):
            OURS[name](multi_class="ovr").fit(X, three)
        with pytest.raises(ValueError, match="half the alpha"):
            OURS[name](multi_class="multinomial").fit(X, y)
        equal(OURS[name](multi_class="multinomial").fit(X, three), OURS[name]().fit(X, three))
        with pytest.raises(ValueError, match="must be specified when penalty is elasticnet"):
            OURS[name](penalty="elasticnet", **{"l1_ratios" if "CV" in name else "l1_ratio": None}).fit(X, y)
    with pytest.raises(ValueError, match=r"LogisticRegression\(alpha=0\)"):
        OURS["LogisticRegressionCV"](penalty=None).fit(X, y)
    with pytest.raises(ValueError, match="leave algorithm out"):
        OURS["AdaBoostClassifier"](algorithm="SAMME.R").fit(X, y)
    with pytest.raises(ValueError, match="eta0 must be > 0"):
        OURS["SGDClassifier"](eta0=0.0, learning_rate="constant").fit(X, y)
    with pytest.raises(AttributeError, match="cv_results_"):
        OURS["RidgeCV"]().fit(X, y).cv_values_


def test_old_attribute():
    m = OURS["RidgeCV"](store_cv_values=True).fit(*data("RidgeCV"))
    assert m.cv_values_ is m.cv_results_


def test_no_penalty_ignores_C():
    X, y = data("LogisticRegression")
    with pytest.warns(UserWarning, match="ignore the C"):
        m = OURS["LogisticRegression"](penalty=None, C=0.1).fit(X, y)
    np.testing.assert_array_equal(m.coef_, OURS["LogisticRegression"](alpha=0).fit(X, y).coef_)


@pytest.mark.parametrize("name, grid", [
    ("LogisticRegression", {"penalty": ["l1", "l2", None], "C": [0.1, 1.0]}),
    ("LogisticRegression", [{"penalty": ["elasticnet"], "l1_ratio": [0.2, 0.7]}, {"penalty": ["l2"]}]),
    ("LassoCV", {"n_alphas": [3, 6]}),
])
@pytest.mark.filterwarnings("ignore")
def test_search(name, grid):
    X, y = data(name)
    s = GridSearchCV(OURS[name](), grid, cv=3, error_score="raise").fit(X, y)
    assert s.best_params_.items() <= s.best_estimator_.get_params().items()


OLD_PROGRAMS = [
    ("LogisticRegression", {"penalty": "l1", "C": 0.5, "solver": "saga", "tol": 1e-6, "max_iter": 5000}),
    ("LogisticRegression", {"penalty": "elasticnet", "l1_ratio": 0.4, "C": 2.0, "solver": "saga", "tol": 1e-6, "max_iter": 5000}),
    ("LogisticRegression", {"penalty": None, "tol": 1e-9, "max_iter": 5000}),
    ("LogisticRegression", {"penalty": "l2", "C": 10, "tol": 1e-9, "max_iter": 5000}),
    ("LogisticRegressionCV", {"penalty": "l2", "Cs": 5, "cv": 3, "scoring": "neg_log_loss", "tol": 1e-9, "max_iter": 5000}),
    ("LogisticRegressionCV", {"penalty": "l2", "Cs": [0.1, 1, 10], "refit": False, "cv": 3, "scoring": "neg_log_loss", "tol": 1e-9, "max_iter": 5000}),
    ("LassoCV", {"n_alphas": 20, "tol": 1e-8}),
    ("ElasticNetCV", {"n_alphas": 5, "l1_ratio": [0.3, 0.9], "tol": 1e-8}),
    ("MultiTaskLassoCV", {"n_alphas": 5, "tol": 1e-8}),
    ("RidgeCV", {"store_cv_values": True}),
    ("SGDRegressor", {"power_t": -0.1, "eta0": 1e-4, "shuffle": False, "max_iter": 3, "tol": None}),
    ("SGDClassifier", {"eta0": 0.0, "average": 0, "shuffle": False, "max_iter": 3, "tol": None}),
]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name, old", OLD_PROGRAMS, ids=[f"{n}-{'-'.join(o)}" for n, o in OLD_PROGRAMS])
def test_same_as_an_old_scikit_learn(name, old):
    """An old program gives what it gave with the installed version, as far as that still takes it."""
    X, y = data(name)
    if name.startswith("Logistic"):
        y[::7] = 1 - y[::7]  # classes that no plane separates, so that there is an optimum without a penalty
    a = OURS[name](**old).fit(X, y)
    try:
        b = THEIRS[name](**old).fit(X, y)
    except (TypeError, ValueError) as e:
        assert any(k in str(e) for k in (*old, "deprecated"))
        pytest.skip("scikit-learn no longer takes this")
    np.testing.assert_allclose(a.coef_, b.coef_, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(a.intercept_, b.intercept_, rtol=1e-3, atol=1e-3)
    for k in ("alpha_", "C_", "cv_values_"):
        if hasattr(b, k):
            np.testing.assert_allclose(np.ravel(getattr(a, k)), np.ravel(getattr(b, k))[: np.size(getattr(a, k))], rtol=1e-5)


@pytest.mark.skipif("use_legacy_attributes" not in THEIRS["LogisticRegressionCV"]._parameter_constraints, reason="comes with 1.8")
@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("refit", [True, False])
def test_old_layout(classes, refit):
    X = data("Ridge")[0]
    y = np.array(["a", "b", "c"])[np.digitize(X[:, 0] + X[:, 1], [0.8, 1.2] if classes == 3 else [1])]
    given = dict(Cs=4, l1_ratios=[0.0], cv=3, scoring="neg_log_loss", use_legacy_attributes=True, refit=refit, tol=1e-9, max_iter=5000)
    a, b = (c["LogisticRegressionCV"](**given).fit(X, y) for c in (OURS, THEIRS))
    for k in ("C_", "l1_ratio_", "coef_"):
        assert getattr(a, k).shape == getattr(b, k).shape
        if VERSION == (1, 8) and k == "l1_ratio_" and not refit:
            continue  # holds None there
        np.testing.assert_allclose(getattr(a, k), getattr(b, k), rtol=1e-3, atol=1e-4)
    for k in ("coefs_paths_", "scores_"):
        x, z = getattr(a, k), getattr(b, k)
        assert list(x) == list(z)
        for c in x:
            np.testing.assert_allclose(x[c], z[c], rtol=1e-3, atol=1e-4)
    assert a.n_iter_.shape == b.n_iter_.shape and a.scores_["b"].shape == (3, 4, 1)
    assert np.array_equal(a.predict(X), b.predict(X))


@pytest.mark.parametrize("kind", ["Classifier", "Regressor"])
@pytest.mark.filterwarnings("ignore")
def test_removed_classes(kind):
    with pytest.raises(ImportError, match=f"SGD{kind}\\(loss="):
        exec(f"from orge.linear_model import PassiveAggressive{kind}")
    theirs = getattr(sklearn.linear_model, f"PassiveAggressive{kind}", None)
    if theirs is None:
        pytest.skip("scikit-learn no longer has it")
    X, y = data(f"SGD{kind}")
    a = OURS[f"SGD{kind}"](loss="hinge" if kind == "Classifier" else "epsilon_insensitive", penalty=None, learning_rate="pa1", eta0=0.5, shuffle=False, max_iter=3, tol=None).fit(X, y)
    np.testing.assert_allclose(a.coef_, theirs(C=0.5, shuffle=False, max_iter=3, tol=None).fit(X, y).coef_)


@pytest.mark.skipif("multi_class" not in THEIRS["LogisticRegression"]._parameter_constraints, reason="gone in 1.8")
@pytest.mark.filterwarnings("ignore")
def test_the_advice_for_multi_class():
    from sklearn.multiclass import OneVsRestClassifier

    X, y = data("LogisticRegression")
    given = dict(tol=1e-9, max_iter=5000)
    old = THEIRS["LogisticRegression"](multi_class="multinomial", **given).fit(X, y)
    np.testing.assert_allclose(OURS["LogisticRegression"](alpha=0.5, **given).fit(X, y).predict_proba(X), old.predict_proba(X), atol=1e-4)
    three = np.digitize(X[:, 0], [0.3, 0.6])
    old = THEIRS["LogisticRegression"](multi_class="ovr", **given).fit(X, three)
    np.testing.assert_allclose(OneVsRestClassifier(OURS["LogisticRegression"](**given)).fit(X, three).predict_proba(X), old.predict_proba(X), atol=1e-4)
