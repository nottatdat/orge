"""What programs do with estimators, apart from fitting and predicting."""
import copy
import io
import pickle
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import sklearn
import sklearn.tree
from estimators import CLASSIFIERS, OURS, RANDOM, data, make
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier, StackingRegressor, VotingClassifier, VotingRegressor
from sklearn.exceptions import NotFittedError
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, cross_val_predict, cross_val_score, cross_validate
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import orge.ensemble as E
import orge.linear_model as L
import orge.tree as T

ALL = list(OURS)
SINGLE = [n for n in ALL if not n.startswith("MultiTask")]


def answers(m, X):
    return [getattr(m, k)(X) for k in ("predict", "predict_proba", "decision_function", "apply") if hasattr(m, k)]


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


# ---- copies ----


@pytest.mark.parametrize("name", ALL)
def test_copies(name):
    X, y = data(name)
    m = make(OURS[name]).fit(X, y)
    before = answers(m, X)
    buffer = io.BytesIO()
    joblib.dump(m, buffer)
    buffer.seek(0)
    for other in (pickle.loads(pickle.dumps(m)), copy.deepcopy(m), copy.copy(m), joblib.load(buffer)):
        assert same(answers(other, X), before)
        assert vars(other).keys() == vars(m).keys()
        assert hasattr(other, "estimators_") == hasattr(m, "estimators_")
        assert same(answers(clone(other).fit(X, y), X), before)
    with pytest.raises(NotFittedError):
        clone(m).predict(X)


@pytest.mark.parametrize("name", ["Ridge", "RandomForestClassifier", "GradientBoostingRegressor", "BaggingClassifier"])
def test_a_pickle_in_a_new_process(name, tmp_path):
    X, y = data(name)
    m = make(OURS[name]).fit(X, y)
    joblib.dump((m, X, answers(m, X)), tmp_path / "m")
    code = "import sys, joblib, numpy as np; m, X, a = joblib.load(sys.argv[1]); assert np.array_equal(m.predict(X), a[0]); print(type(m).__module__.split('.')[0])"
    assert subprocess.run([sys.executable, "-c", code, tmp_path / "m"], capture_output=True, text=True, check=True).stdout.strip() == "orge"


def test_a_pickle_does_not_hold_the_training_data():
    X, y = np.random.RandomState(0).rand(20000, 20), np.arange(20000) % 2
    for m in (E.RandomForestClassifier(2, max_depth=2), E.BaggingClassifier(T.DecisionTreeClassifier(max_depth=2), 2)):
        rows = m.fit(X, y).estimators_samples_
        size = len(pickle.dumps(m))
        assert size < 200_000
        assert all(np.array_equal(a, b) for a, b in zip(pickle.loads(pickle.dumps(m)).estimators_samples_, rows))


def test_broken_files():
    m = L.Ridge().fit(*data("Ridge"))
    state = m._model.save()
    from orge._learn import Model

    for bad in (b"", b"abc", state[:-5], state[:20]):
        with pytest.raises((ValueError, RuntimeError)):
            Model.load(bad)


# ---- inside scikit-learn ----


@pytest.mark.parametrize("name", ALL)
def test_kind(name):
    m = OURS[name]()
    assert is_classifier(m) == (name in CLASSIFIERS) and is_regressor(m) == (name not in CLASSIFIERS)


@pytest.mark.parametrize("name", SINGLE)
def test_pipeline_and_search(name):
    X, y = data(name)
    pipe = make_pipeline(StandardScaler(), make(OURS[name]))
    step = pipe.steps[1][0]
    key = next(k for k in ("alpha", "max_depth", "tol", "learning_rate", "n_estimators", "max_iter", "fit_intercept", "epsilon", "max_trials") if k in OURS[name]._parameter_constraints)
    values = {"fit_intercept": [True, False], "max_depth": [2, 3], "n_estimators": [2, 3], "max_iter": [2, 3] if "Pursuit" in name else [10, 20], "max_trials": [10, 20], "alpha": [0.01, 0.1]}.get(key, [0.001, 0.01])
    search = GridSearchCV(pipe, {f"{step}__{key}": values}, cv=2, n_jobs=2).fit(X, y)
    assert not np.isnan(search.cv_results_["mean_test_score"]).any()
    assert search.predict(X).shape == y.shape
    assert np.isfinite(cross_val_score(pipe, X, y, cv=2)).all()


def test_estimators_that_hold_ours():
    X, y = data("Ridge")
    c = (y > y.mean()).astype(int)
    parts = [("a", L.Ridge()), ("b", E.RandomForestRegressor(5, random_state=0))]
    kinds = [("a", L.LogisticRegression()), ("b", E.RandomForestClassifier(5, random_state=0))]
    assert VotingRegressor(parts).fit(X, y).score(X, y) > 0.9
    assert StackingRegressor(parts, final_estimator=L.Ridge(), n_jobs=2).fit(X, y).score(X, y) > 0.9
    assert VotingClassifier(kinds, voting="soft").fit(X, c).score(X, c) > 0.9
    assert StackingClassifier(kinds, final_estimator=L.LogisticRegression()).fit(X, c).score(X, c) > 0.9
    assert CalibratedClassifierCV(E.RandomForestClassifier(5, random_state=0), cv=2).fit(X, c).score(X, c) > 0.8
    assert CalibratedClassifierCV(L.SGDClassifier(random_state=0), cv=2).fit(X, c).score(X, c) > 0.8
    assert OneVsRestClassifier(L.LogisticRegression()).fit(X, c * 2 + (X[:, 0] > 0.5)).score(X, c * 2 + (X[:, 0] > 0.5)) > 0.8
    assert MultiOutputRegressor(E.GradientBoostingRegressor()).fit(X, np.c_[y, -y]).predict(X).shape == (80, 2)
    assert SelectFromModel(L.Lasso(1.0)).fit(X, y).get_support().tolist() == [True, True, False, True]
    assert SelectFromModel(E.RandomForestRegressor(5, random_state=0)).fit(X, y).get_support()[1]
    assert RFE(T.DecisionTreeRegressor(random_state=0), n_features_to_select=1).fit(X, y).support_[1]
    forest = parts[1][1].fit(X, y)
    assert np.argmax(permutation_importance(forest, X, y, random_state=0, n_repeats=2).importances_mean) == 1
    assert partial_dependence(forest, X, [1])["average"].shape[0] == 1
    assert cross_val_predict(kinds[1][1], X, c, method="predict_proba", cv=2).shape == (80, 2)
    assert set(cross_validate(L.Ridge(), X, y, scoring=["r2", "neg_mean_squared_error"], cv=2)) >= {"test_r2", "test_neg_mean_squared_error"}


def test_pandas_names():
    X, y = data("Ridge")
    d = pd.DataFrame(X, columns=list("abcd"))
    for cls in (L.Ridge, E.HistGradientBoostingRegressor, T.DecisionTreeRegressor, E.BaggingRegressor):
        m = cls().fit(d, pd.Series(y))
        assert m.feature_names_in_.tolist() == list("abcd")
        with pytest.raises(ValueError, match="feature names"):
            m.predict(d[["b", "a", "c", "d"]])
        with pytest.warns(UserWarning, match="valid feature names"):
            m.predict(X)
    scaled = make_pipeline(StandardScaler(), L.Ridge()).set_output(transform="pandas").fit(d, y)
    assert scaled[-1].feature_names_in_.tolist() == list("abcd")


def test_categories():
    r = np.random.RandomState(0)
    d = pd.DataFrame({"n": r.rand(400), "c": pd.Categorical(r.choice(["x", "y", "z"], 400)), "m": r.rand(400)})
    y = (d["c"] == "y") * 3.0 + d["n"]
    for m in (E.HistGradientBoostingRegressor(), T.DecisionTreeRegressor(categorical_features="from_dtype"), E.RandomForestRegressor(10, categorical_features=["c"]), T.DecisionTreeRegressor(categorical_features=[1])):
        numbers = isinstance(getattr(m, "categorical_features", None), list) and m.categorical_features == [1]
        X = np.c_[d["n"], pd.factorize(d["c"], sort=True)[0], d["m"]] if numbers else d
        m.fit(X, y)
        assert m.is_categorical_.tolist() == [False, True, False] and m.score(X, y) > 0.98
        assert same([pickle.loads(pickle.dumps(m)).predict(X)], [m.predict(X)])
        for part in getattr(m, "estimators_", []) if isinstance(m, E.RandomForestRegressor) else []:
            assert part.is_categorical_.tolist() == [False, True, False]
    new = d.copy()
    new["c"] = pd.Categorical(["w"] * 400)
    assert np.isfinite(E.HistGradientBoostingRegressor().fit(d, y).predict(new)).all()


@pytest.mark.parametrize("name", [n for n in L.__all__ if n in OURS])
def test_sparse_rows_after_a_dense_fit(name):
    X, y = data(name)
    m = make(OURS[name]).fit(X, y)
    for form in (sp.csr_matrix, sp.csc_array, sp.coo_matrix):
        assert np.allclose(m.predict(form(X)), m.predict(X))


def test_sample_weight_through_routing():
    X, y = data("Ridge")
    w = np.random.RandomState(0).randint(1, 4, len(y)).astype(float)
    groups = np.arange(len(y)) % 4
    with sklearn.config_context(enable_metadata_routing=True):
        score = make_scorer(mean_squared_error, greater_is_better=False).set_score_request(sample_weight=False)
        search = GridSearchCV(L.Ridge().set_fit_request(sample_weight=True), {"alpha": [0.1]}, scoring=score, cv=2).fit(X, y, sample_weight=w)
        lasso = L.LassoCV(cv=GroupKFold(4)).set_fit_request(sample_weight=True).fit(X, y, sample_weight=w, groups=groups)
        pipe = make_pipeline(StandardScaler().set_fit_request(sample_weight=False), L.RidgeCV(cv=GroupKFold(4)).set_fit_request(sample_weight=True)).fit(X, y, sample_weight=w, groups=groups)
    assert np.allclose(search.best_estimator_.coef_, L.Ridge(0.1).fit(X, y, w).coef_)
    folds = list(GroupKFold(4).split(X, y, groups))
    assert np.array_equal(lasso.coef_, L.LassoCV(cv=folds).fit(X, y, w).coef_)
    assert pipe[-1].alpha_ in (0.1, 1.0, 10.0)
    with pytest.raises(ValueError, match="groups"):
        L.LassoCV().fit(X, y, groups=groups)


# ---- input ----


@pytest.mark.parametrize("name", ALL)
def test_forms_of_the_input(name):
    X, y = data(name)
    m = make(OURS[name])
    X = X.astype(np.float32).astype(np.float64)
    want = m.fit(X, y).predict(X)
    wide = np.zeros((160, 8))
    wide[::2, ::2] = X
    fixed = X.copy()
    fixed.flags.writeable = False
    y_fixed = np.array(y)
    y_fixed.flags.writeable = False
    for form in (np.asfortranarray(X), wide[::2, ::2], fixed, X.tolist(), X[::-1][::-1], pd.DataFrame(X)):
        got = clone(m).fit(form, y_fixed)
        assert same([got.predict(form)], [want])
    assert np.array_equal(fixed, X)
    narrow = clone(m).fit(X.astype(np.float32), y).predict(X.astype(np.float32))
    assert narrow.shape == want.shape and (name in CLASSIFIERS or np.allclose(narrow, want, rtol=0.05, atol=0.5))


@pytest.mark.parametrize("name", [n for n in ALL if OURS[n]().__sklearn_tags__().input_tags.sparse])
def test_sparse_input(name):
    X, y = data(name)
    X = np.where(X < 0.5, 0, X).astype(np.float32)
    m = make(OURS[name])
    m.fit(sp.csr_matrix(X) if "SGD" in name or name == "Perceptron" else X, y)  # these learn an intercept more slowly from sparse data
    twice = sp.coo_matrix((np.r_[X.ravel(), np.zeros(5)], (np.r_[np.repeat(np.arange(80), 4), np.zeros(5, int)], np.r_[np.tile(np.arange(4), 80), np.zeros(5, int)])), shape=X.shape)
    halves = sp.csr_matrix(X)
    halves = sp.csr_matrix((np.repeat(halves.data / 2, 2), np.repeat(halves.indices, 2), halves.indptr * 2), shape=X.shape)
    kept = halves.data.copy()
    for form in (sp.csr_matrix(X), sp.csc_matrix(X), sp.csr_array(X), twice, halves):
        got = clone(m).fit(form, y)
        a, b = got.predict(form), m.predict(X)
        assert np.mean(a == b) > 0.9 if name in CLASSIFIERS else np.allclose(a, b, rtol=0.02, atol=0.6), type(form)
    assert np.array_equal(halves.data, kept)


@pytest.mark.parametrize("name", CLASSIFIERS)
@pytest.mark.parametrize("labels", [np.array(["no", "yes"]), np.array(["no", "yes"], dtype=object), np.array([-1, 1]), np.array([2.0, 5.0]), np.array([False, True])], ids=lambda x: str(x.dtype))
def test_labels(name, labels):
    X, y = data(name)
    m = make(OURS[name]).fit(X, labels[y])
    assert m.classes_.dtype == labels.dtype and m.classes_.tolist() == sorted(labels.tolist())
    out = m.predict(X)
    assert out.dtype == labels.dtype and set(out) <= set(labels)
    assert same([out], [labels[make(OURS[name]).fit(X, y).predict(X)]])


def test_class_weight_with_names():
    X, y = data("LogisticRegression")
    names = np.array(["no", "yes"])
    for cls in (L.LogisticRegression, L.RidgeClassifier, T.DecisionTreeClassifier, E.RandomForestClassifier, E.HistGradientBoostingClassifier):
        a = make(cls, class_weight={"no": 1, "yes": 3}).fit(X, names[y])
        b = make(cls, class_weight={0: 1, 1: 3}).fit(X, y)
        assert (a.predict(X) == names[b.predict(X)]).all()


# ---- state ----


def test_changed_coefficients():
    X, y = data("Ridge")
    m = L.Ridge().fit(X, y)
    shared = copy.copy(m)
    first = m.predict(X)
    m.coef_ = np.zeros(4)
    m.intercept_ = 7.0
    assert (m.predict(X) == 7.0).all() and same([shared.predict(X)], [first])
    assert (pickle.loads(pickle.dumps(m)).predict(X) == 7.0).all()
    m.coef_[1] = 1.0  # in place
    assert np.allclose(m.predict(X), 7 + X[:, 1])
    c = L.LogisticRegression().fit(X, y > y.mean())
    c.coef_[:] = 0
    c.intercept_[:] = 0
    assert np.allclose(c.predict_proba(X), 0.5)
    s = L.SGDClassifier(random_state=0).fit(X, y > y.mean())
    before = s.predict(X)
    assert same([s.sparsify().predict(X)], [before]) and sp.issparse(s.coef_) and same([s.densify().predict(X)], [before])


@pytest.mark.parametrize("name", ["SGDClassifier", "SGDRegressor", "Perceptron"])
def test_partial_fit(name):
    X, y = data(name)
    once, more = (OURS[name](random_state=0, shuffle=False) for _ in range(2))
    classes = {"classes": [0, 1]} if name in CLASSIFIERS else {}
    once.partial_fit(X, y, **classes)
    more.partial_fit(X[:40], y[:40], **classes)
    more = pickle.loads(pickle.dumps(more)).partial_fit(X[40:], y[40:])
    assert np.allclose(once.coef_, more.coef_) and once.t_ == more.t_


@pytest.mark.parametrize("name", [n for n in ALL if "warm_start" in OURS[n]._parameter_constraints])
def test_warm_start(name):
    X, y = data(name)
    grows = next((k for k in ("n_estimators", "max_iter") if k in OURS[name]._parameter_constraints and any(w in name for w in ("Forest", "Trees", "Bagging", "Boosting"))), None)
    m = make(OURS[name], warm_start=True).fit(X, y)
    if grows:
        first = m.predict(X)
        m.set_params(**{grows: 9}).fit(X, y)
        assert not same([m.predict(X)], [first]) or name in CLASSIFIERS
        assert int(m._model.fact("trees")) == 9
        fresh = make(OURS[name]).set_params(**{grows: 9}).fit(X, y)
        assert np.allclose(m.predict(X), fresh.predict(X))
    else:
        m.fit(X, y)
        assert m.predict(X).shape == y.shape


class Mine(L.Ridge):
    """A subclass with a parameter of its own and one that is missing."""

    def __init__(self, alpha=1.0, power=2):
        super().__init__(alpha=alpha)
        self.power = power

    def fit(self, X, y, sample_weight=None):
        return super().fit(np.asarray(X) ** self.power, y, sample_weight)

    def predict(self, X):
        return super().predict(np.asarray(X) ** self.power)


def test_subclass():
    X, y = data("Ridge")
    m = Mine(0.5).fit(X, y)
    assert np.allclose(m.predict(X), L.Ridge(0.5).fit(X**2, y).predict(X**2))
    assert clone(m).get_params() == {"alpha": 0.5, "power": 2}
    assert same([pickle.loads(pickle.dumps(m)).predict(X)], [m.predict(X)])
    assert GridSearchCV(Mine(), {"power": [1, 2]}, cv=2, n_jobs=2).fit(X, y).best_params_["power"] == 1

    class Tree(T.DecisionTreeRegressor):
        def fit(self, X, y, sample_weight=None):
            raise AssertionError

    with pytest.raises(NotImplementedError, match="estimator=.*Tree"):
        E.BaggingRegressor(Tree()).fit(X, y)


def test_nested_estimators():
    X, y = data("Ridge")
    inner = T.DecisionTreeRegressor(max_depth=2, random_state=3)
    for m in (E.BaggingRegressor(inner, 3, random_state=0), E.AdaBoostRegressor(inner, n_estimators=3, random_state=0), E.GradientBoostingRegressor(init=inner, n_estimators=3)):
        before = dict(vars(inner))
        m.fit(X, y)
        assert vars(inner) == before  # the user's estimator stays as it was
        copy_ = clone(m)
        key = "init" if "init" in m.get_params() else "estimator"
        assert copy_.get_params()[f"{key}__max_depth"] == 2
        assert clone(m).set_params(**{f"{key}__max_depth": 1}).fit(X, y).predict(X).shape == y.shape
        for part in np.ravel(m.estimators_):
            assert part.predict(X).shape == y.shape and part.get_depth() <= 3
    r = L.RANSACRegressor(L.Ridge(alpha=0.1), min_samples=10, random_state=0).fit(X, y)
    assert isinstance(r.estimator_, L.Ridge) and same([r.predict(X)], [r.estimator_.predict(X)])
    r.estimator_.coef_ = np.zeros(4)
    assert np.ptp(r.predict(X)) == 0


def test_forest_parts_make_the_forest():
    X, y = data("Ridge")
    m = E.RandomForestRegressor(7, random_state=0).fit(X, y)
    assert len(m) == 7 and np.allclose(np.mean([t.predict(X) for t in m], axis=0), m.predict(X))
    c = E.RandomForestClassifier(7, random_state=0).fit(X, np.where(y > y.mean(), "a", "b"))
    assert np.allclose(np.mean([t.predict_proba(X) for t in c.estimators_], axis=0), c.predict_proba(X))
    with pytest.raises(AttributeError):
        m.estimators_ = m.estimators_[:3]
    with pytest.raises(ValueError, match="read-only"):
        m[0].tree_.threshold[0] = 1.0


def test_random_state_objects():
    X, y = data("RandomForestRegressor")
    m = E.RandomForestRegressor(3, random_state=np.random.RandomState(5))
    a, b = m.fit(X, y).predict(X), m.fit(X, y).predict(X)
    assert not same([a], [b])  # the generator goes on, as in scikit-learn
    np.random.seed(1)
    a = E.RandomForestRegressor(3).fit(X, y).predict(X)
    np.random.seed(1)
    assert same([a], [E.RandomForestRegressor(3).fit(X, y).predict(X)])


def test_folds_as_objects():
    X, y = data("Ridge")
    for cls in (L.RidgeCV, L.LassoCV, L.LarsCV, L.OrthogonalMatchingPursuitCV):
        a = cls(cv=KFold(3)).fit(X, y).coef_
        assert same([a], [cls(cv=3).fit(X, y).coef_]) and same([a], [cls(cv=list(KFold(3).split(X))).fit(X, y).coef_])


def test_display():
    m = make(E.RandomForestRegressor).fit(*data("Ridge"))
    assert repr(L.Ridge(alpha=3)) == "Ridge(alpha=3)"
    assert "RandomForestRegressor" in m._repr_html_()


def test_drawings():
    X, y = data("Ridge")
    m = T.DecisionTreeRegressor(max_depth=2).fit(X, y)
    assert T.export_text(m).startswith("|--- feature_1") and "digraph" in T.export_graphviz(m)
    pytest.importorskip("matplotlib").use("Agg")
    assert len(T.plot_tree(m)) == len(sklearn.tree.plot_tree(sklearn.tree.DecisionTreeRegressor(max_depth=2).fit(X, y)))


@pytest.mark.parametrize("name", [n for n in ALL if any(w in n for w in RANDOM)])
def test_seeds(name):
    X, y = data(name)
    a = make(OURS[name]).fit(X, y).predict(X)
    assert same([a], [make(OURS[name]).fit(X, y).predict(X)])
