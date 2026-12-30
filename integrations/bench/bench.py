"""Prediction and training in SQL against the orge command and the community extension duckboost, all on one machine: bench.py [threads].
Every number is the median of five runs. duckboost is looked for in .tools/duckdb-extensions, where INSTALL duckboost FROM community puts it with that extension_directory. Times of the command include reading its file."""
import sys, time
sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/tests")
from common import *
from sklearn.metrics import roc_auc_score as auc

T = int(sys.argv[1]) if len(sys.argv) > 1 else 8
ROWS = int(os.environ.get("ROWS", 1000000)); RUNS = int(os.environ.get("RUNS", 5)); ROUNDS = 100
db = connect(threads=T)
db.execute(f"SET extension_directory = '{ROOT}/.tools/duckdb-extensions'")
try: db.execute("LOAD duckboost"); rival = True
except duckdb.Error as e: print("without duckboost:", str(e)[:100]); rival = False


def median(f):
    times = []
    for _ in range(RUNS): t = time.perf_counter(); f(); times.append(time.perf_counter() - t)
    return sorted(times)[len(times) // 2]


def numeric(name):
    z = np.load(f"{DATA}/{name}.npz"); x, y, n = z["x"], z["y"], min(int(z["n_train"]), ROWS); names = [f"f{i}" for i in range(x.shape[1])]
    import pandas as pd
    for t, part in (("train", slice(0, n)), ("test", slice(int(z["n_train"]), None))):
        d = pd.DataFrame(x[part].astype(np.float32), columns=names); d["label"] = y[part].astype(np.int32); d["id"] = np.arange(len(d)); db.execute(f"CREATE OR REPLACE TABLE {t} AS SELECT * FROM d")
    return names, []


def census():
    for t, f in (("train", "adult.data"), ("test", "adult.test")): db.execute(f"DROP TABLE IF EXISTS {t}"); adult(db, t, f); db.execute(f"ALTER TABLE {t} RENAME y TO label")
    return ADULT, ADULT_TEXT


for name, load in (("adult", census), ("higgs1m", lambda: numeric("higgs1m"))):
    cols, texts = load(); raw = struct(cols); y = db.execute("SELECT label FROM test ORDER BY id").fetchnumpy()["label"]
    csv = tempfile.mktemp(suffix=".csv"); write_csv(db, "SELECT label, " + ", ".join(cols) + " FROM train ORDER BY id", csv)
    p = {"objective": "binary:logistic", "rounds": ROUNDS, "max_depth": 6, "eta": 0.1, "nthread": T}
    opts = "{" + ", ".join(f"'{k}': '{v}'" for k, v in p.items()) + "}"
    def sql(): db.execute(f"CREATE OR REPLACE TABLE m AS SELECT orge_train(label, {raw}, {opts}) AS model FROM train")
    print(f"{name}: training, {ROUNDS} rounds, {T} threads")
    print(f"  orge in SQL    {median(sql):8.3f} s  AUC", round(auc(y, db.execute(f"SELECT orge_predict(model, {raw}) p FROM test, m ORDER BY id").fetchnumpy()["p"]), 5))
    print(f"  the same query with one round, so mostly gathering and sorting {median(lambda: db.execute(f'SELECT orge_train(label, {raw}, {opts[:-1]}, rounds: 1}}) FROM train'.replace(chr(39)+'rounds'+chr(39)+': '+chr(39)+str(ROUNDS)+chr(39)+', ', '')).fetchall()):8.3f} s")
    print(f"  orge command   {median(lambda: cli_train(csv, p, texts, feature_names=','.join(cols))):8.3f} s")
    if rival:
        o = f"MAP {{'backend': 'native', 'objective': 'binary', 'n_estimators': '{ROUNDS}', 'max_depth': '6', 'learning_rate': '0.1'}}"
        train, score = ("duckboost_train_raw", "duckboost_predict_raw") if texts else ("duckboost_train", "duckboost_predict")
        x = raw if texts else "[" + ", ".join(cols) + "]::DOUBLE[]"
        def other(): db.execute(f"CREATE OR REPLACE TABLE r AS SELECT {train}(label, {x}, {o}) AS model FROM train")
        print(f"  duckboost      {median(other):8.3f} s  AUC", round(auc(y, db.execute(f"SELECT {score}(model, {x}) p FROM test, r ORDER BY id").fetchnumpy()["p"]), 5))
    n = db.execute("SELECT count(*) FROM train").fetchone()[0]
    for rows in (1, 2048, 1000000):
        db.execute(f"CREATE OR REPLACE TABLE few AS SELECT t.* FROM train t, range({rows // n + 1}) LIMIT {rows}")
        print(f"  predicting {rows} rows: orge in SQL {1000 * median(lambda: db.execute(f'SELECT sum(orge_predict(model, {raw})) FROM few, m').fetchall()):.2f} ms", end="")
        if rival: print(f", duckboost {1000 * median(lambda: db.execute(f'SELECT sum({score}(model, {x})) FROM few, r').fetchall()):.2f} ms", end="")
        out = tempfile.mktemp(suffix=".csv"); write_csv(db, "SELECT " + ", ".join(cols) + " FROM few", out); f = tempfile.mktemp(suffix=".ubj")
        with open(f, "wb") as h: h.write(db.execute("SELECT model FROM m").fetchone()[0])
        extra = ["text_features=" + ",".join(map(str, texts))] if texts else []
        print(f", orge command with its CSV {1000 * median(lambda: orge('predict', f'model={f}', f'data={out}', 'label_column=none', f'out={out}.npy', 'feature_names=' + ','.join(cols), *extra)):.2f} ms", flush=True)
