"""Everything that can come in as features and labels."""

import numpy as np
import pytest

import orge

T = {"nthread": 2}


@pytest.fixture(scope="module")
def model(data):
    return orge.train(T, orge.Dataset(data["X"], data["real"]), 8)


def test_layouts_and_types(data, model):
    X = data["X"]
    want = model.predict(X)
    wide = np.zeros((6000, 12), "f4")
    wide[::2, ::2] = X
    frozen = X.copy()
    frozen.flags.writeable = False
    for name, same in {"fortran": np.asfortranarray(X), "float64": X.astype("f8"), "strided": wide[::2, ::2], "reversed": X[::-1][::-1], "read-only": frozen,
                       "big endian": X.astype(">f4"), "longdouble": X.astype(np.longdouble), "objects": X.astype(object)}.items():
        assert np.array_equal(model.predict(same), want), name
        assert orge.train(T, orge.Dataset(same, data["real"]), 8).save_raw() == model.save_raw(), name
    assert np.array_equal(model.predict(X.tolist()), want)


def test_integers_bool_and_missing(rng):
    X = rng.randint(0, 5, (500, 4))
    y = X[:, 0] * 1.5 - X[:, 1]
    want = orge.train(T, orge.Dataset(X.astype("f4"), y), 5)
    for kind in ("i1", "u1", "i2", "i4", "i8", "u8", "f2"):
        assert np.array_equal(orge.train(T, orge.Dataset(X.astype(kind), y), 5).predict(X.astype(kind)), want.predict(X))
    B = X > 2
    assert np.array_equal(orge.train(T, orge.Dataset(B, y), 5).predict(B), orge.train(T, orge.Dataset(B.astype("f4"), y), 5).predict(B.astype("f4")))
    holes = np.where(X == 3, np.nan, X)
    a = orge.train(T, orge.Dataset(X, y, missing=3), 5)
    assert a.save_raw() == orge.train(T, orge.Dataset(holes, y), 5).save_raw()
    assert np.array_equal(a.predict(X, missing=3), a.predict(holes)) and (X == 3).any()


def test_no_copy_and_no_change(data, model):
    X = data["X"].copy()
    before = X.copy()
    model.predict(X), model.predict(orge.Dataset(X)), model.predict(X, missing=X[0, 0])
    assert np.array_equal(X, before, equal_nan=True)
    assert orge._table.read(X).values is X


@pytest.mark.parametrize("rows", [0, 1, 2, 7, 8, 9, 1000])
def test_few_rows(data, model, rows):
    X = data["X"][:rows]
    for kind in ({}, {"output_margin": True}, {"pred_contribs": True}, {"pred_leaf": True}, {"iteration_range": (2, 5)}):
        assert np.array_equal(model.predict(X, **kind), model.predict(data["X"], **kind)[:rows]), kind
        assert np.array_equal(model.predict(orge.Dataset(X), **kind), model.predict(X, **kind)), kind


def test_refusals(data, model):
    X, y = data["X"], data["real"]
    for bad, text in [(X[0], "2D"), (X[:, :4], "4 features, the model 6"), (np.zeros((2, 2, 2)), "2D"), (X[:5] + 1j, "complex"), ([["a", {}]] * 3, "."),
                      (np.array([["2020-01-01"] * 6], "M8[D]"), "datetime64")]:
        with pytest.raises((ValueError, TypeError), match=text):
            model.predict(bad)
    for info, text in [(dict(label=y[:10]), "label"), (dict(label=y, weight=y[:7]), "weight"), (dict(label=np.full(3000, np.nan)), "NaN"),
                       (dict(label=y, weight=-np.ones(3000)), "weights"), (dict(label=y, group=[1, 2]), "groups"), (dict(label=y, group=[3000], qid=y), "either"),
                       (dict(label=["a"] * 3000), "label"), (dict(label=y, feature_names=["a"]), "1 feature names"), (dict(label=y, feature_names=["a"] * 6), "differ"),
                       (dict(label=y, feature_types=["z"] * 6), "feature type"), (dict(label=y, qid=np.tile([1, 2], 1500)), "follow each other"),
                       (dict(label=y, cat_features=["a"]), "no feature 'a'"), (dict(label=y, cat_features=[9]), "no feature 9"), (dict(label=y, cat_features=[0]), "not whole")]:
        with pytest.raises((ValueError, TypeError), match=text):
            orge.Dataset(X, **info)
    with pytest.raises(orge.OrgeError, match="infinite"):
        orge.Dataset(np.array([[np.inf]]))
    with pytest.raises(orge.OrgeError, match="no rows"):
        orge.train({}, orge.Dataset(X[:0], y[:0]))
    d = orge.Dataset(X, y)
    for params, text in [({"max_dept": 3}, "max_dept"), ({"max_depth": "x"}, "max_depth"), ({"objective": "nope"}, "nope"), ({"eta": -1}, "eta"), ({"a\nb": 1}, "invalid name"),
                         ({"eval_metric": "nope"}, "nope"), ({"monotone_constraints": {"q": 1}}, "'q'"), ({"num_iterations": 5}, "num_iterations")]:
        with pytest.raises(ValueError, match=text):
            orge.train(params, d)
    with pytest.raises(TypeError, match="Dataset"):
        orge.train({}, X)
    with pytest.raises(ValueError, match="iteration_range"):
        model.predict(X, iteration_range=(0, 99))


CTR = [{}, {"cat_encoding": "ctr"}, {"grow_policy": "symmetric"}]


def frames(towns, part):
    """The same table in every library that is installed."""
    columns = {k: towns[k][part] for k in ("x", "city", "kind")}
    out = {"objects": np.column_stack([columns["x"].astype(object), columns["city"], columns["kind"]])}
    try:
        import pandas as pd

        out["pandas"] = pd.DataFrame(columns)
        out["pandas objects"] = pd.DataFrame({k: pd.Series(v, dtype=object if k != "x" else None) for k, v in columns.items()})
        out["pandas none"] = out["pandas objects"].replace({"city": {"": None}})
    except ImportError:
        pass
    try:
        import polars as pl

        out["polars"] = pl.DataFrame({k: v.tolist() for k, v in columns.items()})
        out["polars categorical"] = out["polars"].with_columns(pl.col("city").replace("", None).cast(pl.Categorical))
    except ImportError:
        pass
    try:
        import pyarrow as pa

        out["arrow"] = pa.table({k: v.tolist() for k, v in columns.items()})
        out["arrow dictionary"] = pa.table({"x": columns["x"], "city": pa.array([c or None for c in columns["city"]]).dictionary_encode(), "kind": pa.array(columns["kind"].tolist()).dictionary_encode()})
    except ImportError:
        pass
    return out


@pytest.mark.parametrize("params", CTR)
def test_text_in_every_table(towns, params):
    y, params = towns["y"], {"objective": "binary:logistic", **params, **T}
    train, test = frames(towns, slice(0, 2000)), frames(towns, slice(2000, None))
    want = orge.train(params, orge.Dataset(train["objects"], y[:2000]), 30)
    p = want.predict(test["objects"])
    assert np.mean((p > 0.5) == y[2000:]) > 0.75
    assert want.get_categories()[1] and "" not in want.get_categories()[1]
    for name in train:
        d = orge.Dataset(train[name], y[:2000])
        b = orge.train(params, d, 30)
        assert np.array_equal(b.predict(test[name]), p), name
        assert np.array_equal(b.predict(test[name][:1]), p[:1]), name
        assert np.array_equal(b.predict(orge.Dataset(test[name])), p), name
        if name != "objects":
            assert b.feature_names == ["x", "city", "kind"] and d.feature_types[1] == "c"


def test_unseen_and_missing_categories(towns):
    X, y = frames(towns, slice(None))["objects"], towns["y"]
    odd = X[:4].copy()
    odd[:, 1] = ["paris", None, "", np.nan]
    log = {}
    for params in CTR:
        b = orge.train({**params, **T}, orge.Dataset(X, y), 10)
        lost = b.predict(odd[1:])
        assert np.isfinite(lost).all() and np.array_equal(b.predict(odd[2:]), lost[1:])
        gone = odd.copy()
        gone[0, 1] = None
        assert np.array_equal(b.predict(odd, unseen_categories="missing"), b.predict(gone))
        if params:
            assert np.isfinite(b.predict(odd)).all()
            orge.train({**params, **T}, orge.Dataset(X, y), 2, evals=[(orge.Dataset(odd, y[:4]), "e")], verbose_eval=False)
            continue
        with pytest.raises(ValueError, match="feature 1 has the category 'paris'.*unseen_categories"):
            b.predict(odd)
        with pytest.raises(ValueError, match="feature 1 has the category 'paris'.*reference=dtrain"):
            orge.train(T, orge.Dataset(X, y), 2, evals=[(orge.Dataset(odd, y[:4]), "e")])
        d = orge.Dataset(X, y)
        orge.train(T, d, 2, evals=[(orge.Dataset(odd, y[:4], reference=d), "e"), (orge.Dataset(gone, y[:4]), "f")], evals_result=log, verbose_eval=False)
        assert log["e"] == log["f"]
        with pytest.raises(ValueError, match="unseen_categories must be"):
            b.predict(odd, unseen_categories="ignore")


def test_numbers_as_categories(rng):
    codes = np.array([94110, 7, 2**40 + 1, 2**40 + 2])[rng.randint(0, 4, 1000)]
    X = np.column_stack([codes, rng.randint(0, 9, 1000)])
    y = (codes % 2).astype("f4") + X[:, 1] * 0.01
    b = orge.train(T, orge.Dataset(X, y, cat_features=[0]), 20)
    assert np.abs(b.predict(X) - y).max() < 0.1  # 2**40 + 1 and + 2 are the same as 32-bit floats.
    assert np.array_equal(b.predict(X[:, ::1].astype(object)), b.predict(X))
    text = X.astype(object)
    text[:, 0] = [str(c) for c in codes]
    assert np.array_equal(b.predict(text), b.predict(X)) and np.array_equal(b.predict(X[:1]), b.predict(X)[:1])
    assert np.array_equal(orge.Booster(model_file=b.save_raw()).predict(X), b.predict(X))
    with pytest.raises(ValueError, match="feature 0 has the category 5"):
        b.predict(np.array([[5, 1]]))
    plain = orge.train(T, orge.Dataset(X[:, 1:], y, feature_types=["c"]), 3)
    assert plain.get_categories() == {} and plain.feature_types == ["c"] and np.isfinite(plain.predict(X[:, 1:])).all()


def test_tables(towns):
    pd = pytest.importorskip("pandas")
    frame, y = pd.DataFrame({k: towns[k] for k in ("x", "city", "kind")}), towns["y"]
    with pytest.raises(ValueError, match="feature city: this column holds categories"):
        orge.Dataset(frame, y, enable_categorical=False)
    orge.Dataset(frame, y, enable_categorical=False, cat_features=["city", "kind"])
    b = orge.train(T, orge.Dataset(frame, y), 5)
    with pytest.raises(ValueError, match="'city' where the model has 'x'"):
        b.predict(frame[["city", "x", "kind"]])
    numeric = orge.train(T, orge.Dataset(frame[["x"]], y), 2)
    with pytest.raises(ValueError, match="was not categorical in training"):
        numeric.predict(frame[["city"]].rename(columns={"city": "x"}))
    odd = pd.DataFrame({"a,b": pd.array([1, None, 3] * 9, "Int64"), "b[<": pd.array([True, None, False] * 9, "boolean"), "c": [0.5, None, 1] * 9})
    names = orge.train({**T, "monotone_constraints": {"c": -1}, "interaction_constraints": [["a,b", "c"]]}, orge.Dataset(odd, np.arange(27)), 2)
    assert names.feature_names == list(odd.columns) and names.feature_types == ["int", "i", "float"] and len(names.predict(odd)) == 27
    with pytest.raises(TypeError, match="feature t"):
        orge.Dataset(pd.DataFrame({"t": pd.to_datetime(["2020-01-01"])}))
    with pytest.raises(ValueError, match="names of the features must differ"):
        orge.Dataset(pd.DataFrame(np.zeros((2, 2)), columns=["a", "a"]))


def test_slices(data, towns):
    X, y = data["X"], data["rank"]
    d = orge.Dataset(X, y, weight=data["weight"], feature_weights=np.ones(6))
    rows = np.array([5, 2, 9, 100])
    part = d.slice(rows)
    assert part.shape == (4, 6) and np.array_equal(part.label, y[rows]) and np.array_equal(part.weight, data["weight"][rows])
    assert d.slice(y > 1).num_row() == (y > 1).sum()
    g = orge.Dataset(X, y, group=data["group"], weight=np.arange(150.0)).slice_groups([3, 1])
    assert np.array_equal(g.label, np.concatenate([y[60:80], y[20:40]])) and list(g.group) == [20, 20] and list(g.weight) == [3, 1]
    with pytest.raises(ValueError):
        d.slice([-1])
    with pytest.raises(orge.OrgeError, match="does not exist"):
        d.slice([3000])
