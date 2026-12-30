"""The estimators as scikit-learn uses them."""

import pickle
import warnings

import numpy as np
import pytest

pytest.importorskip("sklearn")
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import check_estimator

import orge

FAST = dict(n_estimators=10, n_jobs=2)
WEIGHTS = "weights belong to query groups, and without groups all rows are one"
EXPECTED = {
    orge.OrgeRegressor: {"check_regressor_multioutput": "predictions are 32-bit floats, as in XGBoost; the check wants 64 bits for several targets"},
    orge.OrgeClassifier: {},
    orge.OrgeRanker: {"check_all_zero_sample_weights_error": "refused as it should, but the message has other words",
                      "check_sample_weight_equivalence_on_dense_data": WEIGHTS, "check_sample_weight_equivalence_on_sparse_data": WEIGHTS},
}


@pytest.mark.parametrize("estimator", EXPECTED)
def test_check_estimator(estimator):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = check_estimator(estimator(**FAST), expected_failed_checks=EXPECTED[estimator], on_fail=None, on_skip=None)
    failed = {r["check_name"]: r["exception"] for r in results if r["status"] == "failed"}
    assert not failed
    assert {r["check_name"] for r in results if r["status"] == "xfail"} <= set(EXPECTED[estimator])  # Older versions have fewer checks.
    assert sum(r["status"] == "passed" for r in results) > 40


def test_tools(data):
    X, y = data["X"], data["binary"]
    search = GridSearchCV(orge.OrgeClassifier(**FAST), {"max_depth": [1, 3], "max_cat_threshold": [8]}, cv=3).fit(X, y)
    assert search.best_params_ == {"max_depth": 3, "max_cat_threshold": 8} and search.best_estimator_.get_params()["max_cat_threshold"] == 8
    pipe = make_pipeline(StandardScaler(), orge.OrgeRegressor(**FAST)).fit(X, data["real"])
    assert pipe.score(X, data["real"]) > 0.5
    assert cross_val_score(orge.OrgeClassifier(**FAST), X, y, n_jobs=2).mean() > 0.6
    model = orge.OrgeClassifier(max_depth=2, one_hot_max_size=4, **FAST)
    twin = clone(model)
    assert twin.get_params() == model.get_params()
    assert twin.set_params(max_depth=5, top_k=1).get_params()["top_k"] == 1 and "top_k" not in model.get_params()
    with pytest.raises(NotFittedError):
        model.predict(X)
    with pytest.raises(orge.OrgeError, match="unknown parameter `max_dept`"):
        orge.OrgeClassifier(max_dept=3).fit(X, y)


def test_labels_and_files(data, tmp_path):
    X = data["X"]
    for labels in (np.array(["no", "yes"])[data["binary"].astype(int)], data["binary"] > 0, data["binary"] * 5 - 2, np.array(["a", "b", "c"], object)[data["classes"].astype(int)]):
        m = orge.OrgeClassifier(**FAST).fit(X, labels, eval_set=[(X[:100], labels[:100])])
        assert np.array_equal(m.classes_, np.unique(labels)) and m.score(X, labels) > 0.6 and m.predict(X).dtype == m.classes_.dtype
        p = m.predict_proba(X)
        assert p.shape == (3000, len(m.classes_)) and np.allclose(p.sum(axis=1), 1, atol=1e-6) and np.array_equal(m.classes_[p.argmax(axis=1)], m.predict(X))
        assert len(m.evals_result()["validation_0"]) == 1
        m.save_model(tmp_path / "m.json")
        for again in (orge.OrgeClassifier().load_model(tmp_path / "m.json"), pickle.loads(pickle.dumps(m))):
            assert np.array_equal(again.predict(X), m.predict(X)) and np.array_equal(again.predict_proba(X), p)
    with pytest.raises(ValueError, match="classes that are not in the training data"):
        orge.OrgeClassifier(**FAST).fit(X, data["binary"], eval_set=[(X, data["classes"])])


def test_text_columns(towns):
    pd = pytest.importorskip("pandas")
    frame, y = pd.DataFrame({k: towns[k] for k in ("x", "city", "kind")}), towns["y"]
    odd = frame[2000:].reset_index(drop=True)
    odd.loc[0, "city"] = "paris"
    for params in ({}, {"cat_encoding": "ctr"}, {"grow_policy": "symmetric"}):
        m = orge.OrgeClassifier(n_estimators=40, n_jobs=2, early_stopping_rounds=5, unseen_categories="missing", **params)
        m.fit(frame[:2000], y[:2000], eval_set=[(odd, y[2000:])])
        assert roc_auc_score(y[2000:], m.predict_proba(odd)[:, 1]) > 0.8
        assert list(m.feature_names_in_) == ["x", "city", "kind"] and m.feature_importances_.sum() == pytest.approx(1)
        assert m.get_booster().num_boosted_rounds() <= m.best_iteration_ + 6
        assert np.array_equal(m.predict_proba(odd)[:, 1], m.get_booster().predict(odd, unseen_categories="missing", iteration_range=(0, m.best_iteration_ + 1)))
    with pytest.raises(ValueError, match="feature 'city' has the category 'paris'"):
        orge.OrgeClassifier(**FAST).fit(frame[:2000], y[:2000]).predict(odd)
    codes = frame.assign(city=frame.city.astype("category").cat.codes)
    a = orge.OrgeRegressor(**FAST).fit(codes, y, cat_features=["city"])
    assert np.array_equal(a.predict(codes), orge.OrgeRegressor(cat_features=["city"], **FAST).fit(codes, y).predict(codes))
    assert a.get_booster().feature_types == ["float", "c", "c"]


def test_own_objective_and_metric(data):
    X, y = data["X"], data["real"]

    def squared(y_true, y_pred):
        return y_pred - y_true, np.ones_like(y_true)

    def worst(y_true, y_pred):
        return np.abs(y_true - y_pred).max()

    a = orge.OrgeRegressor(objective=squared, eval_metric=worst, **FAST).fit(X, y, eval_set=[(X, y)])
    b = orge.OrgeRegressor(base_score=0.5, **FAST).fit(X, y)
    np.testing.assert_allclose(a.predict(X), b.predict(X), atol=1e-5)
    assert a.evals_result()["validation_0"]["worst"][-1] == pytest.approx(np.abs(y - a.predict(X)).max(), abs=1e-5)
    m = orge.OrgeClassifier(objective=lambda t, p: (1 / (1 + np.exp(-p)) - t, np.full_like(p, 0.25)), **FAST).fit(X, data["binary"])
    assert m.score(X, data["binary"]) > 0.7
    with pytest.raises(ValueError, match="no probabilities"):
        m.predict_proba(X)


def test_more_options(data):
    X, y, w = data["X"], data["real"], data["weight"]
    first = orge.OrgeRegressor(**FAST).fit(X, y, sample_weight=w)
    more = orge.OrgeRegressor(**FAST).fit(X, y, sample_weight=w, xgb_model=first)
    assert more.get_booster().num_boosted_rounds() == 20 and more.get_booster()[:10].save_raw() == first.get_booster().save_raw()
    shifted = first.predict(X, base_margin=np.zeros(3000, "f4"))
    assert np.ptp(first.predict(X) - shifted) < 1e-5
    two = orge.OrgeRegressor(**FAST).fit(X, np.column_stack([y, -y]))
    assert two.predict(X).shape == (3000, 2)
    linear = orge.OrgeRegressor(booster="gblinear", **FAST).fit(np.nan_to_num(X), y)
    assert linear.feature_importances_.argmax() == 0
    qid = np.repeat(np.arange(150), 20)
    a = orge.OrgeRanker(**FAST).fit(X, data["rank"], qid=qid, eval_set=[(X[:200], data["rank"][:200])], eval_qid=[qid[:200]], sample_weight=np.ones(150))
    assert np.array_equal(a.predict(X), orge.OrgeRanker(**FAST).fit(X, data["rank"], group=data["group"]).predict(X))
