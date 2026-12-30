import sys, tempfile, numpy as np
from common import *
db = connect(); adult(db); print(db.execute("select count(*), sum(y), count(workclass) from adult").fetchone())
csv = tempfile.mktemp(suffix=".csv"); write_csv(db, "SELECT y, " + ",".join(ADULT) + " FROM adult ORDER BY id", csv)
for extra in ({}, {"cat_encoding": "ctr"}, {"grow_policy": "symmetric"}):
    p = {"objective": "binary:logistic", "rounds": 50, "max_depth": 5, "eta": 0.2, "seed": 3, "subsample": 0.8, **extra}
    if "grow_policy" in extra: p = {"objective": "binary:logistic", "rounds": 50, "grow_policy": "symmetric"}
    f = cli_train(csv, p, ADULT_TEXT, feature_names=",".join(ADULT))
    opts = "{" + ", ".join(f"'{k}': '{v}'" if isinstance(v, str) else f"'{k}': {v}" for k, v in p.items()) + ", 'order': id}"
    db.execute(f"CREATE OR REPLACE TABLE m AS SELECT orge_train(y, {struct(ADULT)}, {opts}) model FROM adult")
    a = db.execute("SELECT model FROM m").fetchone()[0]; b = open(f, "rb").read()
    orge("predict", f"model={f}", f"data={csv}", f"out={csv}.npy", "text_features=" + ",".join(map(str, ADULT_TEXT)), "feature_names=" + ",".join(ADULT))
    q = np.load(csv + ".npy"); r = db.execute(f"SELECT orge_predict('{f}', adult) p, orge_predict(model, adult) p2 FROM adult, m ORDER BY id").fetchnumpy()
    print(extra, len(a), len(b), "model bytes equal:", a == b, "predictions equal:", np.array_equal(q, r["p"]), np.array_equal(q, r["p2"]))
