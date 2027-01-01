"""Booster.report: the numbers on the page against `predict`."""

import json
import re

import numpy as np
import pytest

import orge


def numbers(page):
    """What the script of the page draws."""
    assert page.startswith("<!DOCTYPE html>") and page.rstrip().endswith("</html>") and page.count("</script>") == 1
    assert not re.search(r"""(src|href)=|@import|fetch\(|url\(""", page)
    text = page.split("const D=", 1)[1]
    return json.JSONDecoder().raw_decode(text)[0]


def check(page, m, data, rows):
    D, width = numbers(page), m.num_features()
    parts = m.predict(data, pred_contribs=True).reshape(rows, -1, width + 1)
    values = m.predict(data).reshape(rows, -1)
    names = m.feature_names or [f"f{i}" for i in range(width)]
    chosen = [names.index(n) for n in D["names"]]
    assert len(D["views"]) == parts.shape[1]
    for g, view in enumerate(D["views"]):
        for row in view["rows"]:
            r = row["row"]
            np.testing.assert_allclose([p[1] for p in row["parts"]], parts[r, g, chosen], rtol=1e-3, atol=1e-4)
            np.testing.assert_allclose([row["base"], row["margin"]], [parts[r, g, -1], parts[r, g].sum()], rtol=1e-3, atol=1e-3)
            if values.shape[1] == parts.shape[1]:
                assert row["value"] == pytest.approx(values[r, g], rel=1e-3, abs=1e-4)
        if rows <= 2000:
            np.testing.assert_allclose([e["size"] for e in view["effects"]], np.abs(parts[:, g, chosen]).mean(axis=0), rtol=1e-3, atol=1e-5)
    return D


@pytest.mark.parametrize("params, label", [({}, "real"), ({"objective": "binary:logistic"}, "binary"), ({"objective": "multi:softprob", "num_class": 3}, "classes"),
                                           ({"grow_policy": "symmetric"}, "real"), ({"objective": "count:poisson", "booster": "dart", "rate_drop": 0.3}, "rank")])
def test_numbers(data, params, label):
    X, y = data["X"][:1500], data[label][:1500]
    m = orge.train(params, orge.Dataset(X, y), 12)
    D = check(m.report(orge.Dataset(X, y), show=[3]), m, X, 1500)
    assert D["views"][0]["rows"][0]["row"] == 3 and D["views"][0]["pairs"]
    assert m.report(X, nthread=1) == m.report(X, nthread=8)


def test_folds_show_their_range(data):
    X, d = data["X"], orge.Dataset(data["X"], data["real"])
    m = orge.train_folds({"eta": 0.2}, d, 20, nfold=3, early_stopping_rounds=5)
    page = m.report(X, rows=100)
    check(page, m, X, 3000)
    assert page != orge.train({}, d, 2).report(X, rows=100)
    # A file keeps the models of the folds.
    assert orge.Booster(model_file=m.save_raw("ubj")).report(X, rows=100) == page


@pytest.mark.parametrize("params", [{}, {"cat_encoding": "ctr"}, {"max_categories": 3}])
def test_categories(towns, params):
    pd = pytest.importorskip("pandas")
    table = pd.DataFrame({k: towns[k] for k in ("x", "city", "kind")})
    m = orge.train({"objective": "binary:logistic", **params}, orge.Dataset(table, towns["y"]), 10)
    page = m.report(table)
    check(page, m, table, 3000)
    assert "Huế" in page


def test_names_are_only_text(data, tmp_path):
    bad = ["</script><b>", "<!--", "\"'\\", "a\nb", "x" * 500, "ổ "]
    m = orge.train({}, orge.Dataset(data["X"], data["real"], feature_names=bad), 5)
    page = m.report(orge.Dataset(data["X"], feature_names=bad), title="</title><script>alert(1)</script>")
    assert set(numbers(page)["names"]) <= set(bad) and "</script><b>" not in page and "alert(1)</script>" not in page
    m.report(orge.Dataset(data["X"], feature_names=bad), tmp_path / "r.html", title="Größe")
    assert "Größe" in (tmp_path / "r.html").read_text(encoding="utf-8")


def test_small_and_odd(data):
    X, y = data["X"], data["real"]
    one = orge.train({}, orge.Dataset(X[:, :1], y), 3)
    check(one.report(X[:1, :1]), one, X[:1, :1], 1)
    flat = orge.train({}, orge.Dataset(X, np.ones(3000)), 3)
    check(flat.report(X), flat, X, 3000)
    line = orge.train({"booster": "gblinear"}, orge.Dataset(np.nan_to_num(X), y), 5)
    assert not check(line.report(np.nan_to_num(X)), line, np.nan_to_num(X), 3000)["views"][0]["pairs"]
    empty = np.full((20, 6), np.nan, "f4")
    m = orge.train({}, orge.Dataset(X, y), 3)
    check(m.report(empty), m, empty, 20)


def test_refusals(data):
    X = data["X"]
    m = orge.train({}, orge.Dataset(X, data["real"]), 3)
    for more in ({"rows": 0}, {"show": [-1]}, {"show": [3000]}):
        with pytest.raises(ValueError):
            m.report(X, **more)
    with pytest.raises(ValueError, match="row"):
        m.report(X[:0])
    with pytest.raises(ValueError):
        m.report(X[:, :4])
