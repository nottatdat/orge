"""max_categories: rare categories and those that training did not see count as missing, unless the caller wants an error."""

import pickle

import numpy as np
import pytest

import orge

from test_input import frames

P = {"objective": "binary:logistic", "max_categories": 10, "nthread": 2}


def kept(column, most=10):
    names, count = np.unique(column.astype(str), return_counts=True)
    return set(names[np.lexsort((names, -count))[:most]])


@pytest.fixture(scope="module")
def tables(towns):
    """Rows for training, others with categories that are rare (most of the 40 kinds) or new, and these with None in their place."""
    x = frames(towns, slice(None))["objects"]
    odd = x[2000:].copy()
    odd[::7, 1] = "paris"
    odd[1::7, 2] = "new"
    gone = odd.copy()
    keep = kept(x[:2000, 2])
    gone[::7, 1] = None
    gone[[k not in keep for k in odd[:, 2]], 2] = None
    assert len(keep) == 10 and any(k in keep for k in odd[:, 2]) and (gone[:, 2] == None).mean() > 0.3  # noqa: E711
    return dict(x=x[:2000], y=towns["y"][:2000], odd=odd, gone=gone, yo=towns["y"][2000:], keep=keep)


@pytest.fixture(scope="module")
def model(tables):
    return orge.train(P, orge.Dataset(tables["x"], tables["y"]), 15)


def test_missing_is_the_default(tables, model):
    odd, gone = tables["odd"], tables["gone"]
    assert set(model.get_categories()[2]) == tables["keep"]
    for kind in ({}, {"output_margin": True}, {"pred_contribs": True}, {"pred_interactions": True}, {"pred_leaf": True}, {"iteration_range": (2, 9)}):
        want = model.predict(gone, unseen_categories="error", **kind)
        assert np.isfinite(want).all()
        for data in (odd, orge.Dataset(odd), orge.Dataset(gone)):
            assert np.array_equal(model.predict(data, **kind), want), kind
        assert np.array_equal(model.predict(odd, unseen_categories="missing", **kind), want)
    want = model.predict(gone)
    assert all(np.array_equal(model.predict(odd[i : i + 1]), want[i : i + 1]) for i in range(30))


def test_error_on_demand(tables, model):
    odd = tables["odd"]
    with pytest.raises(ValueError, match="feature 1 has the category 'paris', which is not among the 10 most frequent"):
        model.predict(odd[:1], unseen_categories="error")
    rare = odd[2:3].copy()
    rare[0, 1:] = ["oslo", next(k for k in tables["x"][:, 2] if k not in tables["keep"])]
    with pytest.raises(ValueError, match="feature 2 has the category 'k.*10 most frequent"):
        model.predict(rare, unseen_categories="error")
    assert np.isfinite(model.predict(rare)).all()


def test_evaluation_data(tables):
    x, y, odd, gone, yo = (tables[k] for k in ("x", "y", "odd", "gone", "yo"))
    d, log = orge.Dataset(x, y), {}
    evals = [(orge.Dataset(odd, yo), "odd"), (orge.Dataset(gone, yo), "gone"), (orge.Dataset(odd, yo, reference=d), "reference")]
    b = orge.train({**P, "eval_metric": "logloss"}, d, 6, evals=evals, evals_result=log, verbose_eval=False)
    assert log["odd"] == log["gone"] == log["reference"]
    p = b.predict(odd).astype("f8")
    assert log["odd"]["logloss"][-1] == pytest.approx(-np.mean(np.where(yo > 0, np.log(p), np.log(1 - p))), abs=1e-6)
    # Without the option nothing changes: such data is refused.
    with pytest.raises(ValueError, match="which was not in the training data"):
        orge.train({"nthread": 2}, orge.Dataset(x, y), 1, evals=[(orge.Dataset(odd, yo), "e")])


def test_every_table(towns, tables, model):
    train, test = frames(towns, slice(0, 2000)), frames(towns, slice(2000, None))
    want = model.predict(test["objects"])
    for name in train:
        b = orge.train(P, orge.Dataset(train[name], tables["y"]), 15)
        assert np.array_equal(b.predict(test[name]), want) and np.array_equal(b.predict(orge.Dataset(test[name])), want), name


def test_files_slices_and_continuing(tables, model, tmp_path):
    odd = tables["odd"]
    want = model.predict(odd)
    for name in ("m.json", "m.ubj"):
        model.save_model(tmp_path / name)
        assert np.array_equal(orge.Booster(model_file=tmp_path / name).predict(odd), want)
    assert np.array_equal(pickle.loads(pickle.dumps(model)).predict(odd), want)
    assert np.array_equal(model[:5].predict(odd), model.predict(odd, iteration_range=(0, 5)))
    more = orge.train(P, orge.Dataset(tables["x"], tables["y"]), 3, xgb_model=model)
    assert set(more.get_categories()[2]) == tables["keep"] and np.array_equal(more.predict(odd, iteration_range=(0, 15)), want)


@pytest.mark.parametrize("way", ["cat_features", "feature_types"])
def test_whole_numbers(rng, way):
    """As categories with their own labels, and as bare codes."""
    c = np.minimum(rng.geometric(0.1, 3000), 60)
    x = np.column_stack([c, rng.normal(size=3000)]).astype("f4")
    y = (np.sin(c) + x[:, 1] > 0).astype("f4")
    info = {"cat_features": [0]} if way == "cat_features" else {"feature_types": ["c", "q"]}
    b = orge.train(P, orge.Dataset(x[:2000], y[:2000], **info), 10)
    odd = x[2000:].copy()
    odd[::5, 0] = 777
    gone = odd.copy()
    gone[~np.isin(odd[:, 0], [int(k) for k in kept(c[:2000])]), 0] = np.nan
    want = b.predict(gone)
    assert np.isnan(gone[:, 0]).mean() > 0.2 and np.array_equal(b.predict(odd), want) and np.array_equal(b.predict(odd[:1]), want[:1])
    if way == "feature_types":
        assert np.array_equal(b.predict(orge.Dataset(odd, **info)), want)


def test_estimators(tables):
    sk = pytest.importorskip("sklearn.base")
    x, y, odd, gone, yo = (tables[k] for k in ("x", "y", "odd", "gone", "yo"))
    m = orge.OrgeClassifier(n_estimators=12, n_jobs=2, max_categories=10)
    assert sk.clone(m).get_params()["max_categories"] == 10 and m.get_params()["unseen_categories"] is None
    m.fit(x, y, eval_set=[(odd, yo), (gone, yo)])
    log = m.evals_result()
    assert log["validation_0"] == log["validation_1"] and np.array_equal(m.predict_proba(odd), m.predict_proba(gone))
    m.set_params(unseen_categories="error")
    with pytest.raises(ValueError, match="10 most frequent"):
        m.predict(odd)
    with pytest.raises(ValueError, match="paris"):
        orge.OrgeClassifier(n_estimators=2, n_jobs=2).fit(x, y).predict(odd)
