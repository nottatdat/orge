"""Does the default order of the rows (by content) leak the label into ordered target statistics? Compares the test AUC of models from the
default order, the original order and random orders. The last data set has only noise: every test AUC must be near 0.5, and the training
AUC must not be higher than with random orders. `naive` is what orge_train avoids: sorted by content with equal rows side by side."""
import sys, numpy as np
from sklearn.metrics import roc_auc_score as auc
from common import *

db = connect()


def load(name):
    if name == "adult":
        adult(db, "train"); adult(db, "test", "adult.test"); return ADULT
    if name == "noise":
        r = np.random.default_rng(1); n = 24000
        cols = {f"c{i}": r.integers(0, k, n).astype(str) for i, k in enumerate((3, 100))}
        x = np.stack(list(cols.values()), 1); y = r.integers(0, 2, n); split = 8000
    else:
        z = np.load(f"{DATA}/{name}.npz"); x, y, split = z["x"].astype(int).astype(str), z["y"].astype(int), int(z["n_train"])
    import pandas as pd
    names = [f"c{i}" for i in range(x.shape[1])]
    d = pd.DataFrame(x, columns=names); d["y"] = y; d["id"] = np.arange(len(y))
    for t, part in (("train", d[:split]), ("test", d[split:])): db.execute(f"CREATE OR REPLACE TABLE {t} AS SELECT * FROM part")
    return names


for name in sys.argv[1:] or ["noise", "amazon", "adult"]:
    for t in ("train", "test"): db.execute(f"DROP TABLE IF EXISTS {t}")
    cols = load(name)
    for mode in ("'cat_encoding': 'ctr', 'max_depth': 6, 'eta': 0.1, 'rounds': 100", "'grow_policy': 'symmetric', 'rounds': 150", "'grow_policy': 'symmetric', 'boosting_type': 'Ordered', 'rounds': 100"):
        out = []
        for order in ["", ", 'order': id"] + [f", 'order': hash(id + {k}) >> 1" for k in range(10**6, 16 * 10**6, 10**6)] + [f", 'order': hash({', '.join(cols)}, y) >> 1"]:
            db.execute(f"CREATE OR REPLACE TABLE m AS SELECT orge_train(y, {struct(cols)}, {{'objective': 'binary:logistic', {mode}{order}}}) AS model FROM train")
            out.append([auc(*db.execute(f"SELECT y, orge_predict(model, {struct(cols)}) FROM {t}, m").fetchnumpy().values()) for t in ("train", "test")])
        a = np.array(out); r = a[2:-1]
        print(f"{name:7s}{mode[:52]:54s} test: default {a[0,1]:.5f} original {a[1,1]:.5f} random {r[:,1].min():.5f}..{r[:,1].max():.5f} naive {a[-1,1]:.5f}   train: default {a[0,0]:.5f} original {a[1,0]:.5f} random {r[:,0].min():.5f}..{r[:,0].max():.5f} naive {a[-1,0]:.5f}", flush=True)
