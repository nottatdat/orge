"""The package against XGBoost's, with the same calls. PARITY.md promises equal trees and margins within 1e-5."""

import numpy as np
import pytest

import orge

xgb = pytest.importorskip("xgboost")
T = {"nthread": 2}


def both(params, X, y, rounds=8, make=None, **info):
    a = orge.train({**params, **T}, orge.Dataset(X, y, **info), rounds)
    b = xgb.train({**params, **T}, xgb.DMatrix(X, y, **info), rounds)
    return a, b


@pytest.mark.parametrize("label, params", [
    ("real", {}), ("real", {"max_depth": 3, "reg_lambda": 2, "gamma": 0.1}), ("binary", {"objective": "binary:logistic"}),
    ("classes", {"objective": "multi:softprob", "num_class": 3}), ("classes", {"objective": "multi:softmax", "num_class": 3}),
    ("real", {"booster": "gblinear", "updater": "coord_descent"}), ("binary", {"objective": "binary:logistic", "booster": "dart", "rate_drop": 0.2}),
])
def test_training(data, label, params):
    X = data["X"]
    a, b = both(params, X, data[label], weight=data["weight"])
    D = xgb.DMatrix(X)
    np.testing.assert_allclose(a.predict(X, output_margin=True), b.predict(D, output_margin=True), atol=1e-5)
    for kind in ({}, {"pred_contribs": True}, {"pred_leaf": True}, {"iteration_range": (1, 4)}, {"pred_interactions": True}):
        if params.get("booster") == "gblinear" and ("pred_leaf" in kind or "iteration_range" in kind):
            continue
        own, theirs = a.predict(X, **kind), b.predict(D, **kind)
        assert own.shape == theirs.shape and own.dtype == theirs.dtype, kind
        np.testing.assert_allclose(own, theirs, atol=2e-5, err_msg=str(kind))
    if params.get("booster") != "gblinear":
        assert a.get_dump() == b.get_dump()
        assert a.get_score(importance_type="weight") == b.get_score(importance_type="weight")


def test_models_in_both_directions(data, tmp_path):
    X = data["X"]
    a, b = both({"objective": "multi:softprob", "num_class": 3}, X, data["classes"])
    for name in ("m.json", "m.ubj"):
        a.save_model(tmp_path / name)
        assert np.array_equal(xgb.Booster(model_file=tmp_path / name).predict(xgb.DMatrix(X)), b.predict(xgb.DMatrix(X)))
        b.save_model(tmp_path / name)
        assert np.array_equal(orge.Booster(model_file=tmp_path / name).predict(X), a.predict(X))
    more = orge.train({"objective": "multi:softprob", "num_class": 3, **T}, orge.Dataset(X, data["classes"]), 3, xgb_model=b.save_raw())
    want = xgb.train({"objective": "multi:softprob", "num_class": 3, **T}, xgb.DMatrix(X, data["classes"]), 3, xgb_model=b)
    np.testing.assert_allclose(more.predict(X), want.predict(xgb.DMatrix(X)), atol=1e-6)


def test_evaluation_and_early_stopping(data):
    X, y = data["X"], data["binary"]
    params = {"objective": "binary:logistic", "eta": 0.5, "eval_metric": ["auc", "logloss", "error@0.4"], **T}
    logs, models = [], []
    for lib, D in ((orge, orge.Dataset), (xgb, xgb.DMatrix)):
        log, a, b = {}, D(X[:2000], y[:2000]), D(X[2000:], y[2000:])
        models.append(lib.train(params, a, 60, evals=[(a, "train"), (b, "valid")], early_stopping_rounds=3, evals_result=log, verbose_eval=False))
        logs.append(log)
    assert [list(m) for m in logs[0].values()] == [list(m) for m in logs[1].values()]
    for name in logs[0]:
        for metric in logs[0][name]:
            np.testing.assert_allclose(logs[0][name][metric], logs[1][name][metric], atol=1e-6)
    assert models[0].best_iteration == models[1].best_iteration
    assert models[0].num_boosted_rounds() == models[1].num_boosted_rounds()
    assert abs(models[0].best_score - models[1].best_score) < 1e-6


@pytest.mark.parametrize("outputs", [1, 3])
def test_custom_objective_and_metric(data, outputs):
    X, y = data["X"], data["binary"] if outputs == 1 else data["classes"]
    seen = []

    def objective(p, d):
        t = d.get_label()
        if outputs == 1:
            s = 1 / (1 + np.exp(-p))
            return s - t, s * (1 - s)
        assert p.shape == (len(t), 3)
        s = np.exp(p) / np.exp(p).sum(axis=1, keepdims=True)
        return s - np.eye(3)[t.astype(int)], 2 * s * (1 - s)

    def metric(p, d):
        seen.append(p.copy())
        return "spread", float(np.std(p))

    params = {**T, "disable_default_eval_metric": 1, **({"num_class": 3, "objective": "multi:softprob"} if outputs == 3 else {})}
    result = []
    for lib, D in ((orge, orge.Dataset), (xgb, xgb.DMatrix)):
        d, log = D(X, y), {}
        b = lib.train(params, d, 6, evals=[(d, "train")], obj=objective, custom_metric=metric, evals_result=log, verbose_eval=False)
        result.append((b.predict(X if lib is orge else d, output_margin=True), log["train"]["spread"]))
    np.testing.assert_allclose(result[0][0], result[1][0], atol=1e-5)
    np.testing.assert_allclose(result[0][1], result[1][1], atol=1e-5)
    np.testing.assert_allclose(seen[5], result[0][0], atol=1e-6)


@pytest.mark.parametrize("options", [{}, {"nfold": 5, "seed": 3}, {"shuffle": False}, {"stratified": True}, {"early_stopping_rounds": 2}, {"metrics": ["auc", "error"]}])
def test_cv(data, options):
    pytest.importorskip("pandas")
    params = {"objective": "binary:logistic", "eta": 0.6, **T}
    own = orge.cv(params, orge.Dataset(data["X"], data["binary"]), 25, **options)
    theirs = xgb.cv(params, xgb.DMatrix(data["X"], data["binary"]), 25, **options)
    assert list(own.columns) == list(theirs.columns) and len(own) == len(theirs)
    np.testing.assert_allclose(own, theirs, atol=1e-6)


def test_ranking(data):
    X, y, g = data["X"], data["rank"], data["group"]
    params = {"objective": "rank:ndcg", "eval_metric": ["ndcg@5", "ndcg@2"]}
    a, b = both(params, X, y, group=g)
    np.testing.assert_allclose(a.predict(X), b.predict(xgb.DMatrix(X)), atol=1e-5)
    qid = np.repeat(np.arange(150) * 7, g)
    assert orge.train({**params, **T}, orge.Dataset(X, y, qid=qid), 8).save_raw() == a.save_raw()
    own = orge.cv({**params, **T}, orge.Dataset(X, y, group=g), 4, as_pandas=False)
    theirs = xgb.cv({**params, **T}, xgb.DMatrix(X, y, group=g), 4, as_pandas=False)
    for key in theirs:
        np.testing.assert_allclose(own[key], theirs[key], atol=1e-6)


def test_pandas_categories(data):
    pd = pytest.importorskip("pandas")
    r = np.random.RandomState(2)
    frame = pd.DataFrame({"a": data["X"][:, 0], "b": pd.Categorical(r.choice(["x", "y", "z", "w"], 3000)), "c": r.randint(0, 9, 3000),
                          "d": pd.Categorical(r.choice([10, 20, 30], 3000)), "e": r.rand(3000) > 0.5})
    frame.loc[::7, "b"] = None
    y = (data["real"] + frame.b.cat.codes + (frame.d == 20)).astype("f4")
    a, b = both({}, frame, y)
    assert a.get_dump(with_stats=True) == b.get_dump(with_stats=True) and a.feature_types == b.feature_types
    np.testing.assert_allclose(a.predict(frame), b.predict(xgb.DMatrix(frame)), atol=1e-6)
    # Other codes for the same categories.
    other = frame.assign(b=pd.Categorical(frame.b, ["w", "z", "y", "x"]))
    assert np.array_equal(a.predict(other), a.predict(frame))
    np.testing.assert_allclose(orge.Booster(model_file=b.save_raw()).predict(other), a.predict(frame), atol=1e-6)
    np.testing.assert_allclose(xgb.Booster(model_file=bytearray(a.save_raw())).predict(xgb.DMatrix(frame)), a.predict(frame), atol=1e-6)


def test_sparse(data):
    sparse = pytest.importorskip("scipy.sparse")
    S = sparse.random(2000, 30, 0.1, "csr", "f4", random_state=1)
    y = np.asarray(S.sum(axis=1)).ravel()
    a, b = both({}, S, y)
    np.testing.assert_allclose(a.predict(S), b.predict(xgb.DMatrix(S)), atol=1e-6)
    assert np.array_equal(a.predict(S.tocsc()), a.predict(S)) and np.array_equal(a.predict(S.tocoo()), a.predict(S))
    dense = np.where(S.toarray() == 0, np.nan, S.toarray())
    assert np.array_equal(a.predict(dense), a.predict(S))


def test_survival_bounds(data):
    X, t = data["X"], np.exp(data["real"])
    info = dict(label_lower_bound=t, label_upper_bound=np.where(t > 3, np.inf, t))
    params = {"objective": "survival:aft", "eval_metric": "aft-nloglik", **T}
    a, b = orge.Dataset(X, **info), xgb.DMatrix(X, **info)
    np.testing.assert_allclose(orge.train(params, a, 6).predict(X, output_margin=True), xgb.train(params, b, 6).predict(b, output_margin=True), atol=1e-5)


def test_estimators(data):
    pytest.importorskip("sklearn")
    X, options = data["X"], dict(n_estimators=8, max_depth=3, learning_rate=0.2, n_jobs=2)
    names = np.array(["low", "mid", "high"])[data["classes"].astype(int)]
    a, b = orge.OrgeClassifier(**options).fit(X, names), xgb.XGBClassifier(**options).fit(X, np.unique(names, return_inverse=True)[1])
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X), atol=1e-6)
    np.testing.assert_allclose(a.feature_importances_, b.feature_importances_, atol=1e-6)
    assert np.array_equal(a.classes_[b.predict(X)], a.predict(X)) and np.array_equal(a.apply(X), b.apply(X))
    y, e = data["real"], [(data["X"][2000:], data["real"][2000:])]
    options.update(n_estimators=80, learning_rate=0.8, early_stopping_rounds=3)
    a, b = orge.OrgeRegressor(**options).fit(X[:2000], y[:2000], eval_set=e), xgb.XGBRegressor(**options).fit(X[:2000], y[:2000], eval_set=e, verbose=False)
    assert a.best_iteration_ == b.best_iteration
    np.testing.assert_allclose(a.predict(X), b.predict(X), atol=1e-5)
    a, b = (c(n_estimators=6, n_jobs=2).fit(X, data["rank"], group=data["group"]) for c in (orge.OrgeRanker, xgb.XGBRanker))
    np.testing.assert_allclose(a.predict(X), b.predict(X), atol=1e-5)
