"""orge.train_folds: one model that is the mean of the models of all folds."""

import numpy as np
import pytest

import orge


def by_hand(params, d, rounds, folds, stop):
    """The same with `train`: for every fold its model, cut after the best round."""
    out = []
    for rows, rest in folds:
        m = orge.train(params, d.slice(rows), rounds, evals=[(d.slice(rest), "v")], early_stopping_rounds=stop, verbose_eval=False)
        out.append(m[: m.best_iteration + 1])
    return out


def folds_of(n, k=5):
    return [(np.flatnonzero(np.arange(n) % k != i), np.flatnonzero(np.arange(n) % k == i)) for i in range(k)]


@pytest.mark.parametrize("params, label", [({}, "real"), ({"objective": "binary:logistic", "subsample": 0.7}, "binary"), ({"objective": "multi:softprob", "num_class": 3}, "classes"),
                                           ({"grow_policy": "symmetric", "eta": 0.2}, "real"), ({"objective": "count:poisson", "booster": "dart", "rate_drop": 0.3}, "rank")])
def test_mean_of_the_folds(data, params, label, tmp_path):
    X, d, folds = data["X"], orge.Dataset(data["X"], data[label], weight=data["weight"]), folds_of(3000)
    log = {}
    mean = orge.train_folds(params, d, 60, folds=folds, early_stopping_rounds=5, evals_result=log)
    each = by_hand(params, d, 60, folds, 5)
    margins = np.mean([m.predict(X, output_margin=True) for m in each], axis=0)
    np.testing.assert_allclose(mean.predict(X, output_margin=True), margins, rtol=2e-5, atol=2e-5)
    assert mean.num_boosted_rounds() == max(m.num_boosted_rounds() for m in each) and len(mean.get_dump()) == sum(len(m.get_dump()) for m in each)
    assert list(log) == [f"fold {k}" for k in range(5)] and mean.best_score == pytest.approx(np.mean([m.best_score for m in each]), rel=1e-6)
    with pytest.raises(AttributeError):
        mean.best_iteration
    # An ordinary model: files, contributions, ranges of rounds, more training.
    mean.save_model(tmp_path / "m.orge")
    assert np.array_equal(orge.Booster(model_file=tmp_path / "m.orge").predict(X), mean.predict(X))
    parts = mean.predict(X[:50], pred_contribs=True)
    np.testing.assert_allclose(parts.sum(axis=-1), margins[:50], rtol=1e-3, atol=1e-3)
    few = np.mean([m.predict(X, output_margin=True, iteration_range=(0, 2)) for m in each], axis=0)
    np.testing.assert_allclose(mean.predict(X, output_margin=True, iteration_range=(0, 2)), few, rtol=2e-5, atol=2e-5)
    if params.get("booster") is None:
        assert orge.train(params, d, 2, xgb_model=mean, verbose_eval=False).num_boosted_rounds() == mean.num_boosted_rounds() + 2


@pytest.mark.parametrize("params", [{}, {"cat_encoding": "ctr"}, {"grow_policy": "symmetric"}])
def test_categories(towns, params):
    pd = pytest.importorskip("pandas")
    table = pd.DataFrame({k: towns[k] for k in ("x", "city", "kind")})
    params, d, folds = {"objective": "binary:logistic", "eta": 0.2, **params}, orge.Dataset(table, towns["y"]), folds_of(3000, 3)
    mean = orge.train_folds(params, d, 30, folds=folds, early_stopping_rounds=5)
    each = by_hand(params, d, 30, folds, 5)
    want = np.mean([m.predict(table, output_margin=True) for m in each], axis=0)
    np.testing.assert_allclose(mean.predict(table, output_margin=True), want, atol=2e-5)
    shuffled = table.iloc[::-1]
    np.testing.assert_allclose(mean.predict(shuffled, output_margin=True), want[::-1], atol=2e-5)
    again = orge.Booster(model_file=mean.save_raw("orge"))
    assert np.array_equal(again.predict(table), mean.predict(table)) and again.get_score() == mean.get_score()
    mean.predict(table[:20], pred_contribs=True), mean.get_dump()


def test_groups_and_options(data):
    d = orge.Dataset(data["X"], data["rank"], group=data["group"])
    m = orge.train_folds({"objective": "rank:ndcg"}, d, 20, nfold=3, early_stopping_rounds=5)
    assert m.predict(data["X"]).shape == (3000,)
    d, log = orge.Dataset(data["X"], data["binary"]), {}
    m = orge.train_folds({"objective": "binary:logistic"}, d, 7, nfold=4, stratified=True, early_stopping_rounds=None, evals_result=log)
    assert m.num_boosted_rounds() == 7 and all(len(s["logloss"]) == 7 for s in log.values()) and len(log) == 4
    assert np.array_equal(m.predict(data["X"]), orge.train_folds({"objective": "binary:logistic", "nthread": 1}, d, 7, nfold=4, stratified=True, early_stopping_rounds=None).predict(data["X"]))


def test_xgboost_reads_it(data, tmp_path):
    xgb = pytest.importorskip("xgboost")
    X = data["X"]
    for params, label in (({}, "real"), ({"objective": "multi:softprob", "num_class": 3}, "classes"), ({"objective": "binary:logistic"}, "binary")):
        m = orge.train_folds(params, orge.Dataset(X, data[label]), 50, nfold=3, early_stopping_rounds=4)
        for name in ("m.ubj", "m.json"):
            m.save_model(tmp_path / name)
            theirs = xgb.Booster(model_file=tmp_path / name)
            for last in (0, 2):
                np.testing.assert_allclose(theirs.predict(xgb.DMatrix(X), iteration_range=(0, last)), m.predict(X, iteration_range=(0, last)), atol=2e-5)


def test_refusals(data):
    d = orge.Dataset(data["X"], data["real"])
    for params, text in (({"max_categories": 5}, "max_categories"), ({"booster": "gblinear"}, "booster"), ({"no_such": 1}, "no_such")):
        with pytest.raises(ValueError, match=text):
            orge.train_folds(params, d, 5)
    with pytest.raises(ValueError, match="nfold"):
        orge.train_folds({}, d, 5, nfold=1)
