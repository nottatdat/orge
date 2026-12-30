"""Tests of the DuckDB extension: duckdb_test.py [name ...]. Predictions and models must equal those of the orge command, bit for bit."""
import json, resource, sys, threading, time, traceback
from common import *

tests = {}
def test(f): tests[f.__name__] = f; return f


def same(a, b, what=""):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), f"{what}: {a.ravel()[:5]} and {b.ravel()[:5]}, shapes {a.shape} {b.shape}"


def error(db, sql, part, *args):
    try: db.execute(sql, *args).fetchall()
    except duckdb.Error as e: assert part in str(e), f"expected `{part}` in: {e}"; return
    raise AssertionError(f"no error, expected `{part}`: {sql[:150]}")


def one(db, sql, *args): return db.execute(sql, *args).fetchone()[0]


def numbers(db, n=5000, name="t", nulls=True):
    """Four numeric columns, one text, and labels of all kinds. `id` is the order."""
    missing = "CASE WHEN hash(i + 4000000) % 9 = 0 THEN NULL ELSE" if nulls else "CASE WHEN true THEN"
    db.execute(f"""CREATE OR REPLACE TABLE {name} AS SELECT *, (a + b * c > 0.5)::INT y2, floor(a * 3)::INT % 3 y3, a - c + d y, i // 10 g, 1 + i % 3 w FROM (
        SELECT i, {missing} (hash(i) % 1000 / 1000.0) END::DOUBLE a, (hash(i + 1000000) % 1000 / 1000.0)::FLOAT b, (hash(i + 2000000) % 7)::INT c,
        (hash(i + 3000000) % 1000 / 100.0)::DECIMAL(9, 2) d, ['red', 'green', 'blue', NULL][(1 + hash(i + 5000000) % 4)::INT] s FROM range({n}) r(i))
        """)
    db.execute(f"UPDATE {name} SET y2 = coalesce(y2, 0), y3 = coalesce(y3, 1), y = coalesce(y, 0)")


FOUR = "{'a': a, 'b': b, 'c': c, 'd': d}"


def model(db, label="y2", features=FOUR, options="'objective': 'binary:logistic', 'rounds': 5, 'order': i", table="t", name="m"):
    db.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT orge_train({label}, {features}, {{{options}}}) model FROM {table}")
    return one(db, f"SELECT model FROM {name}")


def cli_predict(m, csv, out="value", **args):
    f = tempfile.mktemp(suffix=".orge" if m[:3] == b"{\"o" else ".ubj")
    with open(f, "wb") as h: h.write(m)
    orge("predict", f"model={f}", f"data={csv}", f"out={csv}.npy", f"output={out}", *[f"{k}={v}" for k, v in args.items()])
    return np.load(csv + ".npy")


@test
def objectives():
    """Regression, binary, multiclass, ranking, weights, linear and dart models: bytes of the model equal the command's."""
    db = connect(); numbers(db)
    csv = tempfile.mktemp(suffix=".csv"); names = "a,b,c,d"
    cases = [("y", {"objective": "reg:squarederror"}), ("y2", {"objective": "binary:logistic"}), ("y3", {"objective": "multi:softprob", "num_class": 3}), ("y3", {"objective": "multi:softmax", "num_class": 3}),
             ("y", {"objective": "reg:absoluteerror"}), ("y", {"booster": "gblinear"}), ("y", {"booster": "dart", "rate_drop": 0.2}), ("y2", {"objective": "binary:logistic", "subsample": 0.5, "colsample_bytree": 0.5, "seed": 7})]
    for label, p in cases:
        write_csv(db, f"SELECT {label}, a, b, c, d FROM t ORDER BY i", csv)
        p = {**p, "rounds": 8}
        f = cli_train(csv, p, feature_names=names)
        m = model(db, label, options=", ".join(f"'{k}': '{v}'" for k, v in p.items()) + ", 'order': i")
        assert m == open(f, "rb").read(), f"models differ: {p}"
        q = cli_predict(m, csv, feature_names=names)
        width = 1 if q.ndim == 1 else q.shape[1]
        r = db.execute(f"SELECT orge_predict_list(model, {FOUR}) l FROM t, m ORDER BY i").fetchall()
        got = np.array([x[0] for x in r], np.float32)
        if p.get("objective") == "multi:softmax": same(np.array([x[0] for x in db.execute(f"SELECT orge_predict(model, {FOUR}) FROM t, m ORDER BY i").fetchall()], np.float32), q, str(p))
        else: same(got.reshape(len(got), width), q.reshape(len(q), width), str(p))


@test
def ranking():
    db = connect(); numbers(db); csv = tempfile.mktemp(suffix=".csv")
    write_csv(db, "SELECT y3, a, b, c, d FROM t ORDER BY i", csv)
    np.save(csv + ".group.npy", np.full(500, 10, np.uint32)); np.save(csv + ".weight.npy", (1 + np.arange(500) % 4).astype(np.float32))
    for w in ({}, {"weight": csv + ".weight.npy"}):
        f = cli_train(csv, {"objective": "rank:ndcg", "rounds": 8}, feature_names="a,b,c,d", group=csv + ".group.npy", **w)
        m = model(db, "y3", options="'objective': 'rank:ndcg', 'rounds': 8, 'order': i, 'group': g" + (", 'weight': 1 + g % 4" if w else ""))
        assert m == open(f, "rb").read(), w
    model(db, "y3", options="'objective': 'rank:ndcg', 'rounds': 8, 'order': i, 'group': 'q' || g") # text names groups, too
    error(db, f"SELECT orge_train(y3, {FOUR}, {{'objective': 'rank:ndcg', 'group': g, 'weight': w}}) FROM t", "same weight")
    np.save(csv + ".weight.npy", (1 + np.arange(5000) % 3).astype(np.float32))
    f = cli_train(csv, {"rounds": 8}, feature_names="a,b,c,d", weight=csv + ".weight.npy")
    assert model(db, "y3", options="'rounds': 8, 'order': i, 'weight': w") == open(f, "rb").read(), "weights"


@test
def outputs():
    db = connect(); numbers(db); csv = tempfile.mktemp(suffix=".csv")
    write_csv(db, "SELECT y2, a, b, c, d FROM t ORDER BY i", csv)
    m = model(db)
    for kind in ("value", "margin", "contribs", "approx_contribs", "interactions", "leaf"):
        r = np.array([x[0] for x in db.execute(f"SELECT orge_predict_list(model, {FOUR}, '{kind}') FROM t, m ORDER BY i").fetchall()], np.float32)
        q = cli_predict(m, csv, kind, feature_names="a,b,c,d").reshape(len(r), -1)
        same(r, q, kind)
    same([x[0] for x in db.execute(f"SELECT orge_predict(model, {FOUR}, 'margin') FROM t, m ORDER BY i").fetchall()], cli_predict(m, csv, "margin", feature_names="a,b,c,d").ravel(), "margin")


@test
def importance_and_info():
    db = connect(); numbers(db); m = model(db)
    info = one(db, "SELECT orge_model_info(model) FROM m"); assert info["features"] == 4 and info["feature_names"] == list("abcd") and info["rounds"] == 5 and info["trees"] == 5, info
    f = tempfile.mktemp(suffix=".ubj"); open(f, "wb").write(m)
    got = {x["feature"]: x for x in one(db, "SELECT orge_importance(model) FROM m")}
    for kind in ("weight", "gain", "cover", "total_gain", "total_cover"):
        for line in orge("importance", f"model={f}", f"output={kind}").splitlines():
            k, v = line.replace("\t", " ").replace(":", " ").split()[:2]
            assert abs(got[k][kind] - float(v)) <= 1e-4 * abs(float(v)), (kind, k, got[k][kind], v)


@test
def types():
    """Every numeric type gives the same model; ENUM is text; missing values."""
    db = connect(); numbers(db); base = model(db, features="{'c': c, 'b': b}")
    for t in "TINYINT SMALLINT BIGINT HUGEINT UTINYINT USMALLINT UINTEGER UBIGINT UHUGEINT FLOAT DOUBLE DECIMAL(4,1) DECIMAL(9,1) DECIMAL(18,1) DECIMAL(38,1)".split(): assert model(db, features=f"{{'c': c::{t}, 'b': b}}") == base, t
    text = model(db, features="{'s': s, 'a': a}")
    db.execute("CREATE TYPE colour AS ENUM ('blue', 'red', 'green')")
    assert model(db, features="{'s': s::colour, 'a': a}") == text
    assert model(db, features="{'s': coalesce(s, ''), 'a': coalesce(a, 'nan'::DOUBLE)}") == text
    a = db.execute("SELECT orge_predict(model, {'s': s, 'a': a}), orge_predict(model, {'S': s::colour, 'a': a, 'more': i}) FROM t, m").fetchnumpy().values(); same(*a)
    # lists and arrays: by position
    base = model(db, features="[a, b, c]")
    assert model(db, features="[a, b, c]::DOUBLE[3]") == base
    same(*db.execute("SELECT orge_predict(model, [a, b, c]), orge_predict(model, {'x': a, 'y': b, 'z': c}) FROM t, m").fetchnumpy().values())
    for bad, part in (("{'a': i::DATE}", ""), ("{'a': [1]}", ""), ("a", ""), ("{'a': 1e300}", "infinite"), ("{'a': 'inf'::FLOAT}", "infinite")):
        if bad == "{'a': i::DATE}": bad = "{'a': DATE '2020-01-01'}"
        error(db, f"SELECT orge_train(y, {bad}) FROM t", part)


@test
def more_labels():
    """Several labels, base margins and bounds of labels: as the command with the same arrays."""
    db = connect(); numbers(db, nulls=False); csv = tempfile.mktemp(suffix=".npy"); r = db.execute("SELECT a, b, c, d, y, y2, w FROM t ORDER BY i").fetchnumpy()
    np.save(csv, np.stack([r[k].astype(np.float32) for k in "abcd"], 1)); save = lambda name, *cols: (np.save(csv + name, np.stack(cols, 1).astype(np.float32) if len(cols) > 1 else cols[0].astype(np.float32)), csv + name)[1]
    y = r["y"].astype(np.float32)
    cases = [("[y, y2]", {}, "", dict(label=save("l.npy", y, r["y2"]))), ("y", {}, "'base_margin': w", dict(label=save("y.npy", y), base_margin=save("m.npy", r["w"]))),
             ("NULL::FLOAT", {"objective": "survival:aft"}, "'label_lower_bound': w, 'label_upper_bound': w + y2", dict(label_lower_bound=save("lo.npy", r["w"]), label_upper_bound=save("hi.npy", r["w"] + r["y2"])))]
    for label, p, extra, files in cases:
        f = cli_train(csv, {**p, "rounds": 5}, feature_names="a,b,c,d", **files)
        m = model(db, label, options=", ".join([f"'{k}': '{v}'" for k, v in p.items()] + ["'rounds': 5", "'order': i"] + ([extra] if extra else [])))
        assert m == open(f, "rb").read(), label + extra


@test
def xgboost_models():
    """Models that XGBoost itself wrote, as JSON and UBJSON; needs a Python with xgboost, named by XGBOOST."""
    python = os.environ.get("XGBOOST", f"{ROOT}/../.venv-ref/bin/python"); db = connect(); numbers(db); r = db.execute("SELECT a, b, c, d, y2 FROM t ORDER BY i").fetchnumpy()
    d = tempfile.mkdtemp(); np.save(d + "/x.npy", np.stack([np.ma.filled(r[k].astype(np.float32), np.nan) for k in "abcd"], 1)); np.save(d + "/y.npy", r["y2"])
    subprocess.run([python, "-c", """import sys, numpy as np, xgboost as X
d = sys.argv[1]; m = X.DMatrix(np.load(d + '/x.npy'), np.load(d + '/y.npy'), feature_names=list('abcd')); b = X.train({'objective': 'binary:logistic'}, m, 20)
b.save_model(d + '/m.json'); b.save_model(d + '/m.ubj'); np.save(d + '/p.npy', b.predict(m)); print('    XGBoost', X.__version__)""", d], check=True)
    for f in ("json", "ubj"):
        p = db.execute(f"SELECT orge_predict('{d}/m.{f}', {FOUR}) p FROM t ORDER BY i").fetchnumpy()["p"]; q = np.load(d + "/p.npy")
        print(f"    {f}: equal in {np.mean(p == q):.4%} of the rows, largest difference {np.abs(p - q).max():.1e}"); assert np.abs(p - q).max() < 1e-6
        assert one(db, f"SELECT orge_model_info('{d}/m.{f}').feature_names") == list("abcd")


@test
def max_categories():
    """The option makes the command's model; rare and unseen texts then predict as missing ones, and without it they are errors."""
    db = connect(); numbers(db, 6000); csv = tempfile.mktemp(suffix=".csv")
    db.execute("CREATE TABLE k AS SELECT *, 'k' || floor(30 * (hash(i + 7) % 1000 / 1000.0) ** 3)::INT k FROM t")
    write_csv(db, "SELECT y, k, a FROM k WHERE i < 4000 ORDER BY i", csv)
    f = cli_train(csv, {"max_categories": 5, "rounds": 8}, [0], feature_names="k,a")
    m = model(db, "y", "{'k': k, 'a': a}", "'max_categories': 5, 'rounds': 8, 'order': i", "k WHERE i < 4000", "limited")
    assert m == open(f, "rb").read()
    kept = [x[0] for x in db.execute("SELECT k FROM k WHERE i < 4000 GROUP BY k ORDER BY count(*) DESC, k LIMIT 5").fetchall()]
    db.execute("CREATE TABLE odd AS SELECT i, a, CASE WHEN i % 9 = 0 THEN 'new' ELSE k END k FROM k WHERE i >= 4000")
    assert one(db, "SELECT count(*) FROM odd WHERE k NOT IN (SELECT unnest(?))", [kept]) > 500
    write_csv(db, "SELECT 0, k, a FROM odd ORDER BY i", csv)
    for kind in ("value", "margin", "contribs", "approx_contribs", "interactions", "leaf"):
        a, b = (np.array([x[0] for x in db.execute(f"SELECT orge_predict_list(model, {{'k': {k}, 'a': a}}, '{kind}') FROM odd, limited ORDER BY i", v).fetchall()], np.float32) for k, v in (("k", []), ("CASE WHEN k IN (SELECT unnest(?)) THEN k END", [kept])))
        same(a, b, kind); same(a, cli_predict(m, csv, kind, text_features="0", feature_names="k,a").reshape(len(a), -1), "command, " + kind)
    same(db.execute("SELECT orge_predict(model, odd) FROM odd, limited ORDER BY i").fetchnumpy().popitem()[1], db.execute("SELECT orge_predict_list(model, odd)[1] FROM odd, limited ORDER BY i").fetchnumpy().popitem()[1])
    model(db, "y", "{'k': k, 'a': a}", "'rounds': 8, 'order': i", "k WHERE i < 4000", "unlimited")
    error(db, "SELECT orge_predict(model, odd) FROM odd, unlimited", "`new`")
    error(db, "SELECT orge_train(y, {'k': k}, {'max_categories': 5, 'cat_encoding': 'ctr'}) FROM k", "max_categories")
    # with target statistics there is an importance, too
    model(db, "y2", "{'s': s, 'a': a}", "'grow_policy': 'symmetric', 'rounds': 5, 'order': i")
    assert {x["feature"] for x in one(db, "SELECT orge_importance(model) FROM m")} <= {"s", "a"}


@test
def whole_number_categories():
    """Models of the Python package whose categories are whole numbers, such as postcodes, or codes without labels."""
    sys.path.insert(0, f"{ROOT}/../python/src"); import orge as package
    r = np.random.default_rng(0); code = np.array([94110, 7, 0, 16777216, -3])[r.integers(0, 5, 3000)]; x = np.column_stack([r.random(3000), code]); x[::11, 1] = np.nan
    y = np.isin(code, [7, -3]) * 2.0 + x[:, 0]; db = connect(); rows = np.column_stack([np.arange(3000), x])
    db.execute("CREATE TABLE z (i INT, a DOUBLE, code BIGINT)"); db.executemany("INSERT INTO z VALUES (?, ?, ?)", [[v if v == v else None for v in q] for q in rows[:400].tolist()])
    for p in ({}, {"cat_encoding": "ctr"}, {"max_categories": 3}):
        b = package.train({"max_depth": 4, **p}, package.Dataset(x, y, cat_features=[1]), 10); m = b.save_raw("orge")
        for call, want in (("orge_predict(?::BLOB, [a, code])", b.predict(x[:400])), ("orge_predict_list(?::BLOB, [a, code], 'contribs')[2]", b.predict(x[:400], pred_contribs=True)[:, 1])):
            same(np.array([v[0] for v in db.execute(f"SELECT {call} FROM z ORDER BY i", [bytes(m)]).fetchall()], np.float32), want, f"{p} {call}")
        assert one(db, "SELECT orge_model_info(?::BLOB).feature_types", [bytes(m)]) == ["number", "integer"]
        if "max_categories" in p: assert one(db, "SELECT orge_predict(?::BLOB, [0.5, 12345])", [bytes(m)]) == one(db, "SELECT orge_predict(?::BLOB, [0.5, NULL])", [bytes(m)])
        elif not p: error(db, "SELECT orge_predict(?::BLOB, [0.5, 12345])", "12345", [bytes(m)])
        for bad in ("2.5", "16777218"): error(db, f"SELECT orge_predict(?::BLOB, [0.5, {bad}])", "whole number", [bytes(m)])
        assert one(db, "SELECT count(orge_predict(?::BLOB, [a, NULL::DOUBLE])) FROM z", [bytes(m)]) == 400
    codes = np.where(np.isnan(x[:, 1]), np.nan, r.integers(0, 9, 3000)); x[:, 1] = codes; db.execute("CREATE TABLE q AS SELECT i, a, NULL::DOUBLE code FROM z"); db.executemany("UPDATE q SET code = ? WHERE i = ?", [[v, i] for i, v in enumerate(codes[:400].tolist()) if v == v])
    for p in ({}, {"max_categories": 4}):
        b = package.train({"max_depth": 4, **p}, package.Dataset(x, y, feature_types=["q", "c"]), 10)
        same(np.array([v[0] for v in db.execute("SELECT orge_predict(?::BLOB, [a, code]) FROM q ORDER BY i", [bytes(b.save_raw("orge"))]).fetchall()], np.float32), b.predict(x[:400]), f"codes {p}")


@test
def commas():
    """Names of features may have commas."""
    db = connect(); numbers(db, 500); model(db, "y", "{'a,b': a, ',': c}", "'rounds': 5, 'order': i")
    assert one(db, "SELECT orge_model_info(model).feature_names FROM m") == ["a,b", ","]
    same(*db.execute("SELECT orge_predict(model, {',': c, 'a,b': a}), orge_predict(model, [a, c]) FROM t, m").fetchnumpy().values())


@test
def errors():
    db = connect(); numbers(db, 100); m = model(db); text = model(db, features="{'s': s, 'a': a}", name="mt")
    f = FOUR
    for sql, part in {
        f"SELECT orge_train(y, {f}, {{'etaa': 1}}) FROM t": "etaa",
        f"SELECT orge_train(y, {f}, {{'rounds': 0}}) FROM t": "rounds",
        f"SELECT orge_train(y, {f}, {{'rounds': 1.5}}) FROM t": "rounds",
        f"SELECT orge_train(y, {f}, {{'eta': 'x'}}) FROM t": "eta",
        f"SELECT orge_train(y, {f}, {{'eta': i}}) FROM t": "differ",
        f"SELECT orge_train(y, {f}, {{'order': NULL::INT}}) FROM t": "order",
        f"SELECT orge_train(NULL::DOUBLE, {f}) FROM t": "label",
        f"SELECT orge_train(y, {f}, {{'has_time': 1, 'grow_policy': 'symmetric'}}) FROM t": "has_time",
        f"SELECT orge_train(y, {f}, 3) FROM t": "",
        f"SELECT orge_train(s, {f}) FROM t": "",
        "SELECT orge_predict(model, {'a': a}) FROM t, m": "`b`",
        "SELECT orge_predict(model, [a, b]) FROM t, m": "2 features",
        "SELECT orge_predict(model, [a, b, c, d, a]) FROM t, m": "5 features",
        "SELECT orge_predict(model, {'a': 'x', 'b': b, 'c': c, 'd': d}) FROM t, m": "a",
        "SELECT orge_predict(model, {'s': 1, 'a': a}) FROM t, mt": "s",
        f"SELECT orge_predict(model, {f}, 'nonsense') FROM t, m": "output",
        f"SELECT orge_predict('/nonexistent/model', {f}) FROM t": "",
    }.items(): error(db, sql, part)
    assert one(db, f"SELECT count(orge_predict(NULL::BLOB, {f})) FROM t") == 0
    assert one(db, f"SELECT count(orge_predict(model, NULL::STRUCT(a DOUBLE, b DOUBLE, c DOUBLE, d DOUBLE))) FROM t, m") in (0, 100)


@test
def corrupt():
    """Damaged models are errors or predictions, never a crash; run it with the address sanitizer as well."""
    db = connect(); numbers(db, 300); r = np.random.default_rng(5); done = [0, 0]
    models = [model(db), model(db, features="{'s': s, 'a': a}"), model(db, features="{'s': s, 'a': a}", options="'grow_policy': 'symmetric', 'rounds': 5, 'order': i"), model(db, options="'booster': 'gblinear'")]
    bad = [b"", b"{", b"nonsense", bytes(1000)]
    for m in models:
        bad += [m[:k] for k in r.integers(1, len(m), 60)]
        for _ in range(int(os.environ.get("DAMAGED", 300))):
            b = bytearray(m)
            for k in r.integers(0, len(m), r.integers(1, 4)): b[k] = r.integers(0, 256)
            bad.append(bytes(b))
    for b in bad:
        for sql in ("SELECT orge_predict(?::BLOB, {'s': s, 'a': a, 'b': b, 'c': c, 'd': d}) FROM t LIMIT 50", "SELECT orge_model_info(?::BLOB), orge_importance(?1::BLOB)"):
            try: db.execute(sql, [b]).fetchall(); done[0] += 1
            except duckdb.Error: done[1] += 1
    print("   ", done[0], "accepted,", done[1], "errors")


@test
def sizes():
    """Chunk boundaries, one row, no rows; constant models, models per row, dictionaries and filters."""
    db = connect(); numbers(db, 10000); csv = tempfile.mktemp(suffix=".csv"); m = model(db)
    write_csv(db, "SELECT y2, a, b, c, d FROM t ORDER BY i", csv); q = cli_predict(m, csv, feature_names="a,b,c,d")
    for n in (0, 1, 2, 2047, 2048, 2049, 4096, 10000):
        r = db.execute(f"SELECT orge_predict(model, {FOUR}) p FROM (SELECT * FROM t WHERE i < {n}), m ORDER BY i").fetchnumpy()["p"]; same(r, q[:n], str(n))
    same(db.execute(f"SELECT i, orge_predict((SELECT model FROM m), {FOUR}) p FROM t WHERE i % 3 = 1 ORDER BY i").fetchnumpy()["p"], q[1::3])
    assert one(db, f"SELECT orge_train(y, {FOUR}) FROM t WHERE false") is None
    assert one(db, f"SELECT length(orge_train(y, {FOUR})::BLOB::VARCHAR) FROM t WHERE i = 3") > 100
    # models per row, mixed and in runs
    db.execute(f"CREATE TABLE many AS SELECT i % 7 k, orge_train(y2, {FOUR}, {{'objective': 'binary:logistic', 'rounds': 3, 'order': i}}) model FROM t GROUP BY k")
    for order in ("i", "k, i", "hash(i)"):
        a = dict(db.execute(f"SELECT i, orge_predict(model, {FOUR}) FROM (SELECT * FROM t JOIN many ON i % 7 = k ORDER BY {order})").fetchall())
        for k, mk in db.execute("SELECT k, model FROM many").fetchall():
            part = db.execute(f"SELECT i, orge_predict(?::BLOB, {FOUR}) p FROM t WHERE i % 7 = ?", [mk, k]).fetchall()
            assert all(a[i] == p for i, p in part), (order, k)


@test
def groups():
    """Many groups at once: every model equals the one trained alone."""
    db = connect(threads=4); numbers(db, 40000)
    db.execute(f"CREATE TABLE g1 AS SELECT i % 2000 k, orge_train(y, {FOUR}, {{'rounds': 2, 'nthread': 1}}) model FROM t GROUP BY k")
    assert db.execute("SELECT count(*), count(DISTINCT model), count(model) FROM g1").fetchone() == (2000, 2000, 2000)
    for k in (0, 1, 777, 1999): assert one(db, f"SELECT orge_train(y, {FOUR}, {{'rounds': 2, 'nthread': 1}}) FROM t WHERE i % 2000 = {k}") == one(db, f"SELECT model FROM g1 WHERE k = {k}")
    # a window: the aggregate is asked again and again for growing tables
    assert one(db, f"SELECT count(DISTINCT m) FROM (SELECT orge_train(y, {FOUR}, {{'rounds': 1, 'nthread': 1}}) OVER (ORDER BY i ROWS BETWEEN 50 PRECEDING AND CURRENT ROW) m FROM t WHERE i < 200)") > 150


@test
def threads():
    """1, 4 and 16 DuckDB threads and shuffled input give the same bytes, by default order, with `order`, and with repeated `order`."""
    seen = {}
    for n in (1, 4, 16):
        db = connect(threads=n); numbers(db, 300000 if n else 0)
        for source in ("t", "(SELECT * FROM t ORDER BY hash(i + 1))"):
            for o in ("", ", 'order': i", ", 'order': i // 100"):
                for extra in ("", ", 'cat_encoding': 'ctr'", ", 'grow_policy': 'symmetric'"):
                    m = one(db, f"SELECT orge_train(y2, {{'a': a, 'c': c, 's': s}}, {{'objective': 'binary:logistic', 'rounds': 3, 'nthread': 4{extra}{o}}}) FROM {source}")
                    assert seen.setdefault((o, extra), m) == m, f"{n} threads, {source}, {o}, {extra}"
    a = one(db, f"SELECT orge_train(y2, {{'a': a}}, {{'rounds': 3, 'nthread': 1}}) FROM t"); assert a == one(db, f"SELECT orge_train(y2, {{'a': a}}, {{'rounds': 3, 'nthread': 8}}) FROM t")


@test
def connections():
    """Several connections train and predict at the same time, sharing a model."""
    db = connect(threads=4); numbers(db, 20000); model(db); bad = []
    want = db.execute(f"SELECT orge_predict(model, {FOUR}) p FROM t, m ORDER BY i").fetchnumpy()["p"]
    trained = one(db, f"SELECT orge_train(y, {FOUR}, {{'rounds': 3}}) FROM t")
    def work(k):
        c = db.cursor()
        try:
            for i in range(10):
                same(c.execute(f"SELECT orge_predict(model, {FOUR}) p FROM t, m ORDER BY i").fetchnumpy()["p"], want)
                if i % 3 == k % 3: assert one(c, f"SELECT orge_train(y, {FOUR}, {{'rounds': 3}}) FROM t") == trained
        except Exception as e: bad.append(e)
    ts = [threading.Thread(target=work, args=(k,)) for k in range(8)]; [t.start() for t in ts]; [t.join() for t in ts]
    assert not bad, bad[0]


@test
def cancel():
    """Prediction stops between chunks. Training notices nothing until it is done: the stable C API cannot ask."""
    db = connect(threads=2); numbers(db, 100000); model(db, options="'rounds': 300, 'order': i")
    for sql, limit in ((f"SELECT sum(orge_predict(model, {FOUR})) FROM t, m, range(1000)", 3), (f"SELECT orge_train(y, {FOUR}, {{'rounds': 2000, 'nthread': 2}}) FROM t", 1000)):
        threading.Timer(0.5, db.interrupt).start(); t = time.time()
        try: db.execute(sql).fetchall(); state = "finished"
        except duckdb.InterruptException: state = "interrupted"
        took = time.time() - t; print(f"    {state} after {took:.2f} s: {sql[:30]}"); assert took < limit
    assert one(db, "SELECT 1") == 1


@test
def paths():
    """A model by path is read through DuckDB, so its settings hold."""
    db = connect(); numbers(db, 100); m = model(db)
    f = tempfile.mktemp(suffix=".ubj"); open(f, "wb").write(m)
    same(*db.execute(f"SELECT orge_predict('{f}', {FOUR}), orge_predict(model, {FOUR}) FROM t, m").fetchnumpy().values())
    error(db, f"SELECT orge_predict(s, {FOUR}) FROM t", "")
    db.execute("SET enable_external_access = false")
    error(db, f"SELECT orge_predict('{f}', {FOUR}) FROM t", "")
    try: print("    error:", db.execute(f"SELECT orge_predict('{f}', {FOUR}) FROM t").fetchall()[:1])
    except duckdb.Error as e: print("   ", str(e)[:120])


@test
def continued():
    """Training goes on from a model."""
    db = connect(); numbers(db); csv = tempfile.mktemp(suffix=".csv")
    p = "'eta': 0.3, 'nthread': 2, 'order': i"
    model(db, "y", options=p + ", 'rounds': 3"); model(db, "y", options=p + ", 'rounds': 7", name="all7")
    more = one(db, f"SELECT orge_train(y, {FOUR}, {{{p}, 'rounds': 4, 'model': (SELECT model FROM m)}}) FROM t")
    a = one(db, "SELECT orge_model_info(?::BLOB).rounds", [more]); assert a == 7, a
    same(*db.execute(f"SELECT orge_predict(model, {FOUR}), orge_predict(?::BLOB, {FOUR}) FROM t, all7", [more]).fetchnumpy().values())


@test
def memory():
    """The memory of the process does not grow with repeated queries."""
    db = connect(threads=4); numbers(db, 50000); model(db); rss = []
    def now(): return int(open("/proc/self/statm").read().split()[1]) * 4 // 1024
    for k in range(60):
        db.execute(f"SELECT orge_train(y, {{'a': a, 's': s}}, {{'rounds': 2, 'eta': {0.1 + k / 1000}}}) FROM t").fetchall()
        db.execute(f"SELECT i % 50 k, orge_train(y, {FOUR}, {{'rounds': 2, 'nthread': 1}}) m FROM t GROUP BY k").fetchall()
        db.execute(f"SELECT sum(orge_predict(model, {FOUR})) FROM t, m").fetchall()
        error(db, f"SELECT orge_train(y, {FOUR}, {{'etaa': 1}}) FROM t", "etaa")
        rss.append(now())
    print("    MB after 10, 20, ... rounds:", rss[9::10]); assert rss[-1] < rss[19] + 40


if __name__ == "__main__":
    failed = 0
    for name in sys.argv[1:] or tests:
        t = time.time()
        try: tests[name](); print(f"ok     {name} {time.time() - t:.1f} s", flush=True)
        except Exception as e: failed += 1; print(f"FAILED {name}: {str(e)[:300]} (line {traceback.extract_tb(e.__traceback__)[1].lineno})", flush=True)
    print("DuckDB", duckdb.__version__, "all passed" if not failed else f"{failed} failed"); sys.exit(failed > 0)
