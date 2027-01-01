"""Data from files, and files with bins."""

import os
import threading

import numpy as np
import pytest

import orge

P = {"objective": "binary:logistic", "max_depth": 4, "nthread": 2}


@pytest.fixture(scope="module")
def parts():
    r = np.random.RandomState(3)
    X = r.normal(size=(5000, 4)).astype("f4")
    X[r.rand(5000, 4) < 0.05] = np.nan
    y = (np.nan_to_num(X[:, 0]) - np.nan_to_num(X[:, 2]) + r.normal(size=5000) * 0.3 > 0).astype("f4")
    return X[:4000], y[:4000], X[4000:], y[4000:], r.rand(4000).astype("f4")


@pytest.fixture(scope="module")
def saved(parts, tmp_path_factory):
    """A folder with the data as values, with bins, and with both, and what training on the arrays gives."""
    d, (X, y, Xt, yt, w) = tmp_path_factory.mktemp("files"), parts
    train, test = orge.Dataset(X, y, weight=w, feature_names=list("abcd")), orge.Dataset(Xt, yt, feature_names=list("abcd"))
    train.save(d / "values.orgedata")
    train.save(d / "bins.orgedata", bins=True)
    train.save(d / "both.orgedata", bins=True, keep_values=True)
    test.save(d / "test.orgedata", bins=True, reference=train)
    log = {}
    model = orge.train(P, train, 6, evals=[(train, "train"), (test, "test")], evals_result=log, verbose_eval=False)
    return d, model, log


def write_csv(path, names, columns):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(names) + "\n")
        f.writelines(",".join("" if v != v else str(v) for v in row) + "\n" for row in zip(*(c.tolist() for c in columns)))


@pytest.mark.parametrize("name", ["values", "bins", "both"])
def test_training_from_a_file(parts, saved, name):
    (d, model, want), log = saved, {}
    train, test = orge.Dataset(d / f"{name}.orgedata"), orge.Dataset(str(d / "test.orgedata"))
    assert train.shape == (4000, 4) and train.feature_names == list("abcd")
    assert np.array_equal(train.label, parts[1]) and np.array_equal(train.get_weight(), parts[4])
    if name == "values":
        test = orge.Dataset(parts[2], parts[3], feature_names=list("abcd"))
    for _ in range(2):  # The data serves any number of trainings.
        got = orge.train(P, train, 6, evals=[(train, "train"), (test, "test")], evals_result=log, verbose_eval=False)
        assert got.save_raw() == model.save_raw() and log == want
    assert np.array_equal(got.predict(test), model.predict(parts[2]))
    assert np.array_equal(got.predict(d / "test.orgedata", pred_contribs=True), model.predict(parts[2], pred_contribs=True))


def test_continuing_from_bins(parts, saved):
    d, model, _ = saved
    train = orge.Dataset(parts[0], parts[1], weight=parts[4], feature_names=list("abcd"))
    assert orge.train(P, orge.Dataset(d / "bins.orgedata"), 4, xgb_model=model).save_raw() == orge.train(P, train, 4, xgb_model=model).save_raw()


def test_what_bins_cannot_do(parts, saved):
    d, model, _ = saved
    bins, both = orge.Dataset(d / "bins.orgedata"), orge.Dataset(d / "both.orgedata")
    for call in (lambda: orge.cv(P, bins, 2), lambda: bins.slice([1, 2]), lambda: bins.save(d / "again.orgedata"), lambda: orge.train({**P, "booster": "gblinear"}, bins, 1),
                 lambda: orge.train({**P, "grow_policy": "symmetric"}, bins, 1)):
        with pytest.raises(orge.OrgeError, match="keep_values=1"):
            call()
    with pytest.raises(orge.OrgeError, match="max_bin=256 and holds only bins"):
        orge.train({**P, "max_bin": 16}, bins, 1)
    for change in ({"weight": parts[4]}, {"group": [4000]}):
        with pytest.raises(orge.OrgeError, match="depend on the weights"):
            bins.set_info(**change)
    other = orge.train(P, orge.Dataset(parts[0] * 1.01, parts[1], feature_names=list("abcd")), 3)
    with pytest.raises(orge.OrgeError, match="not one of its cuts"):
        other.predict(bins)
    bins.set_info(label=1 - parts[1])
    assert orge.train(P, bins, 2).save_raw() != model.save_raw()
    # With the values, all of it works.
    assert orge.cv(P, both, 2, as_pandas=False) and both.slice([1, 2]).shape == (2, 4)
    plain = orge.Dataset(parts[0], parts[1], weight=parts[4], feature_names=list("abcd"))
    assert orge.train({**P, "max_bin": 16}, both, 3).save_raw() == orge.train({**P, "max_bin": 16}, plain, 3).save_raw()
    both.weight = plain.weight = np.arange(4000)
    assert orge.train(P, both, 3).save_raw() == orge.train(P, plain, 3).save_raw()


def test_bins_of_another_size(parts, saved):
    d = saved[0]
    train, test = orge.Dataset(parts[0], parts[1]), orge.Dataset(parts[2], parts[3])
    train.save(d / "few.orgedata", bins=True, max_bin=32)
    few = orge.Dataset(d / "few.orgedata")
    test.save(d / "few-test.orgedata", bins=True, reference=few)
    want = orge.train({**P, "max_bin": 32}, train, 4)
    assert orge.train(P, few, 4).save_raw() == want.save_raw()  # The file says it.
    assert np.array_equal(want.predict(d / "few-test.orgedata"), want.predict(parts[2]))
    with pytest.raises(orge.OrgeError, match="evaluation data"):
        orge.train(P, train, 1, evals=[(orge.Dataset(d / "few-test.orgedata"), "test")], verbose_eval=False)
    for wrong in ({"max_bin": 1, "bins": True}, {"max_bin": 9}, {"reference": few}, {"keep_values": True}):
        with pytest.raises(ValueError):
            train.save(d / "wrong.orgedata", **wrong)
    assert not (d / "wrong.orgedata").exists()


def test_csv(parts, tmp_path):
    X, y, Xt, yt, w = parts
    kind = np.array(["red", "green", "blue"])[np.arange(4000) % 3]
    write_csv(tmp_path / "train.csv", ["id", "a", "b", "price", "c", "d", "kind", "w"], [np.arange(4000), X[:, 0], X[:, 1], y, X[:, 2], X[:, 3], kind, w])
    write_csv(tmp_path / "test.csv", ["kind", "d", "c", "b", "a"], [kind[:1000], Xt[:, 3], Xt[:, 2], Xt[:, 1], Xt[:, 0]])
    train = orge.Dataset(tmp_path / "train.csv", label="price", weight="w", ignore=["id"], cat_features=["kind"], header=True)
    assert train.feature_names == ["a", "b", "c", "d", "kind"] and train.feature_types[4] == "c" and np.array_equal(train.label, y)
    model = orge.train(P, train, 6)
    want = model.predict(orge.Dataset(tmp_path / "test.csv", header=True, reference=train))
    assert np.array_equal(model.predict(tmp_path / "test.csv"), want)
    orge.Dataset(tmp_path / "test.csv", header=True, reference=train).save(tmp_path / "test.orgedata", bins=True, reference=train)
    assert np.array_equal(model.predict(tmp_path / "test.orgedata"), want)
    # Without the texts, the arrays give the same.
    numbers = orge.train(P, orge.Dataset(tmp_path / "train.csv", label="price", weight="w", ignore=["id", "kind"], header=True), 6)
    assert numbers.save_raw() == orge.train(P, orge.Dataset(X, y, weight=w, feature_names=list("abcd")), 6).save_raw()
    np.savetxt(tmp_path / "plain.csv", np.column_stack([np.nan_to_num(X), y]), delimiter=";", fmt="%.9g")
    plain = orge.Dataset(tmp_path / "plain.csv", label=4, delimiter=";")
    assert plain.shape == (4000, 4) and orge.train(P, plain, 3).save_raw() == orge.train(P, orge.Dataset(np.nan_to_num(X), y), 3).save_raw()
    assert orge.Dataset(tmp_path / "plain.csv", delimiter=";").label is None


def test_parquet_and_arrow(parts, tmp_path):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    feather = pytest.importorskip("pyarrow.feather")
    X, y, Xt, yt, w = parts
    table = pa.table({"a": X[:, 0], "price": y, "b": X[:, 1], "c": X[:, 2], "d": X[:, 3], "kind": np.array(["x", "ü,\n", ""])[np.arange(4000) % 3], "q": np.arange(4000) // 9})
    pq.write_table(table, tmp_path / "t.parquet")
    feather.write_feather(table, tmp_path / "t.arrow")
    models = []
    for name in ("t.parquet", "t.arrow"):
        d = orge.Dataset(tmp_path / name, label="price", ignore="q")
        assert d.feature_names == ["a", "b", "c", "d", "kind"] and np.array_equal(d.label, y)
        models.append(orge.train(P, d, 5))
        assert np.array_equal(models[-1].predict(tmp_path / name), models[-1].predict(d))
    assert models[0].save_raw("orge") == models[1].save_raw("orge")
    ranked = orge.Dataset(tmp_path / "t.parquet", label="price", qid="q", ignore=["kind"])
    assert ranked.group.tolist() == [9] * 444 + [4]
    same = orge.Dataset(X, y, qid=np.arange(4000) // 9, feature_names=list("abcd"))
    ranking = {"objective": "rank:ndcg", "nthread": 2}
    assert orge.train(ranking, ranked, 3).save_raw() == orge.train(ranking, same, 3).save_raw()
    with pytest.raises(orge.OrgeError, match="no column `cost`"):
        orge.Dataset(tmp_path / "t.parquet", label="cost")
    with pytest.raises(ValueError, match="holds categories"):
        orge.Dataset(tmp_path / "t.parquet", enable_categorical=False)
    with pytest.raises(ValueError, match="holds no text"):
        orge.Dataset(tmp_path / "t.parquet", cat_features=["q"])


@pytest.fixture(scope="module")
def large():
    """Enough rows for several parts in every kind of file."""
    r = np.random.RandomState(7)
    X = r.normal(size=(60000, 9)).astype("f4")
    X[:, 1], X[:, 2] = r.randint(-5, 5, 60000), X[:, 2].round(2)
    X[r.rand(60000, 9) < 0.05] = np.nan
    return X, r.randint(0, 2, 60000).astype("f4")


def same(d, want, folder):
    """Whether two data sets hold the same bytes."""
    d.save(folder / "got.orgedata")
    want.save(folder / "want.orgedata")
    return (folder / "got.orgedata").read_bytes() == (folder / "want.orgedata").read_bytes()


def test_files_in_parts(large, tmp_path):
    X, y = large
    for name, type_ in (("four", "f4"), ("eight", "f8")):
        np.save(tmp_path / f"{name}.npy", X.astype(type_))
        assert same(orge.Dataset(tmp_path / f"{name}.npy", y), orge.Dataset(X, y), tmp_path)
    np.save(tmp_path / "columns.npy", np.asfortranarray(X))
    assert same(orge.Dataset(tmp_path / "columns.npy", y), orge.Dataset(X, y), tmp_path)
    text = [["" if v != v else repr(v) for v in row] for row in np.column_stack([y, X]).tolist()]
    (tmp_path / "plain.csv").write_text("\n".join(",".join(row) for row in text))
    assert same(orge.Dataset(tmp_path / "plain.csv", label=0), orge.Dataset(X, y), tmp_path)
    (tmp_path / "x.svm").write_text("\n".join(" ".join([row[0]] + [f"{k}:{v}" for k, v in enumerate(row[1:]) if v]) for row in text) + "\n")
    ours, theirs = (orge.train(P, d, 3) for d in (orge.Dataset(tmp_path / "x.svm"), orge.Dataset(X, y)))
    assert ours.save_raw() == theirs.save_raw()
    # Texts with line breaks and delimiters in every row, whose marks say where the rows end, and then texts with a mark inside.
    for word in (lambda i: f'"{i % 7},\n""{i % 3}"""', lambda i: f'5" {i % 7}'):
        rows = "\r\n".join(",".join([row[0], word(i)] + row[1:]) for i, row in enumerate(text))
        (tmp_path / "named.csv").write_text("y,t," + ",".join("abcdefghi") + "\r\n" + rows, newline="")
        assert same(orge.Dataset(tmp_path / "named.csv", label="y", ignore=["t"], header=True), orge.Dataset(X, y, feature_names=list("abcdefghi")), tmp_path)
        d = orge.Dataset(tmp_path / "named.csv", label="y", header=True, cat_features=["t"])
        assert d.shape == (60000, 10) and d.feature_types[0] == "c" and np.array_equal(d.label, y)
    with open(tmp_path / "named.csv", "a") as f:
        f.write("\n1,2\n")
    with pytest.raises(orge.OrgeError, match="line 60002: there are 2 cells, the first line has 11"):
        orge.Dataset(tmp_path / "named.csv", label="y", header=True, cat_features=["t"])


def test_large_row_groups(large, tmp_path):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    feather = pytest.importorskip("pyarrow.feather")
    X, y = large
    # So many columns that not all of them are read at once.
    wide, names = np.column_stack([X + k for k in range(20)]), [f"f{k}" for k in range(180)]
    table = pa.table({**{n: wide[:, k] for k, n in enumerate(names)}, "y": y})
    pq.write_table(table, tmp_path / "wide.parquet", row_group_size=50000, compression="zstd")
    feather.write_feather(table, tmp_path / "wide.arrow", compression="lz4")
    for name in ("wide.parquet", "wide.arrow"):
        assert same(orge.Dataset(tmp_path / name, label="y"), orge.Dataset(wide, y, feature_names=names), tmp_path)


@pytest.mark.skipif(not os.path.exists("/proc/self/fd"), reason="needs paths for pipes")
@pytest.mark.parametrize("ending", [".csv", ".npy", ".svm"])
def test_pipes(parts, tmp_path, ending):
    X, y = np.nan_to_num(parts[0]), parts[1]
    file, pipe = tmp_path / f"file{ending}", tmp_path / f"pipe{ending}"
    if ending == ".npy":
        np.save(file, X)
    elif ending == ".csv":
        np.savetxt(file, X, delimiter=",", fmt="%.9g")
    else:
        file.write_text("".join("0 " + " ".join(f"{k}:{v!r}" for k, v in enumerate(row)) + "\n" for row in X.tolist()))
    out, into = os.pipe()
    pipe.symlink_to(f"/proc/self/fd/{out}")

    def write():
        with open(into, "wb") as f:
            f.write(file.read_bytes())

    writer = threading.Thread(target=write)
    writer.start()
    got = orge.Dataset(pipe, **({} if ending == ".svm" else {"label": y}))
    writer.join()
    os.close(out)
    if ending == ".svm":
        got.set_info(label=y)
    assert got.shape == X.shape and orge.train(P, got, 3).save_raw() == orge.train(P, orge.Dataset(X, y), 3).save_raw()


def test_labels_with_several_columns(parts, tmp_path):
    y = np.stack([parts[1], 1 - parts[1]], 1)
    orge.Dataset(parts[0], y, base_margin=np.zeros((4000, 2)), feature_weights=[1, 2, 3, 4]).save(tmp_path / "x.orgedata")
    d = orge.Dataset(tmp_path / "x.orgedata")
    assert np.array_equal(d.label, y) and d._info["feature_weights"].tolist() == [1, 2, 3, 4]
    d.slice([1, 5]).save(tmp_path / "y.orgedata", bins=True)
    assert np.array_equal(orge.Dataset(tmp_path / "y.orgedata").label, y[[1, 5]])


def test_wrong_files(saved, tmp_path):
    d, model, _ = saved
    good = (d / "bins.orgedata").read_bytes()
    for size in (0, 7, 63, 64, 1000, len(good) - 1):
        (tmp_path / "cut.orgedata").write_bytes(good[:size])
        with pytest.raises(orge.OrgeError):
            orge.Dataset(tmp_path / "cut.orgedata")
    for path in (tmp_path / "none.parquet", tmp_path, tmp_path / "none.orgedata"):
        with pytest.raises(orge.OrgeError, match="cannot read"):
            orge.Dataset(path)
    with pytest.raises(orge.OrgeError, match="no named columns"):
        orge.Dataset(d / "values.orgedata", label="price")
    for wrong in ({"missing": 3}, {"ignore": ["a\nb"]}):
        with pytest.raises(ValueError):
            orge.Dataset(d / "values.orgedata", **wrong)
    with pytest.raises(ValueError, match="for files"):
        orge.Dataset(np.zeros((3, 2)), header=True)
    with pytest.raises(ValueError, match="do not work with files"):
        model.predict(d / "test.orgedata", missing=0)


def test_threads_share_data(parts, saved):
    d, model, _ = saved
    test, train, want, wrong = orge.Dataset(d / "test.orgedata"), orge.Dataset(d / "both.orgedata"), model.predict(parts[2]), []

    def work(i):
        for _ in range(10):
            wrong.append(not np.array_equal(model.predict(test), want))
            # Each file has the other's cuts, so that two calls want both handles in opposite orders.
            a, b = (train, plain) if i % 2 else (plain, train)
            a.save(d / f"thread{i}.orgedata", bins=True, reference=b)

    plain = orge.Dataset(parts[2], parts[3], feature_names=list("abcd"))
    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert len(wrong) == 40 and not any(wrong)
