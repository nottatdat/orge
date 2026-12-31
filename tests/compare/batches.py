"""Training from batches, in memory and from a file, against training on the whole data at once and against XGBoost."""
import common
from common import *

common.only = ""
r = np.random.RandomState(5)


def report(name, ok, note=""):
    counts["ok" if ok else "bad"] += 1
    print(f"{name:40s}", "OK " if ok else "BAD", "" if ok else note)


def orge(*a):
    p = subprocess.run([B, *map(str, a)], capture_output=True, text=True)
    if p.returncode: raise RuntimeError(p.stderr[-300:])
    return p.stdout


class Batches(xgb.DataIter):
    def __init__(self, parts, **kw):
        self.parts, self.at = parts, 0
        super().__init__(**kw)

    def next(self, give):
        if self.at == len(self.parts): return False
        give(**self.parts[self.at]); self.at += 1
        return True

    def reset(self): self.at = 0


n = 60000
X = r.normal(size=(n, 9)).astype("f4")
X[:, 3] = np.round(X[:, 3])
X[:, 4] = np.round(X[:, 4] * 100)
X[:, 5] = r.randint(0, 40, n)
X[r.rand(n, 9) < 0.05] = np.nan
X[:, 5] = np.nan_to_num(X[:, 5])
X[:, 8] = X[:, 8] ** 3
y = (np.nan_to_num(X[:, 0] * X[:, 1]) + X[:, 5] % 3 + r.normal(size=n) > 1).astype("f4")
w = r.rand(n).astype("f4")
few = (r.rand(n, 9) < 0.1) * r.normal(size=(n, 9)).astype("f4")
types = ["q"] * 5 + ["c"] + ["q"] * 3
base = {"objective": "binary:logistic", "max_depth": 5, "nthread": 4, "eta": 0.4}
for name, x, meta, p in [
    ("dense", X, {}, {}),
    ("weights", X, {"weight": w}, {}),
    ("categorical", X, {"feature_types": types}, {}),
    ("1000 bins", X, {}, {"max_bin": 1000}),
    ("70000 bins", X, {}, {"max_bin": 70000}),
    ("mostly missing", np.where(few == 0, np.nan, few).astype("f4"), {}, {}),
    ("mostly missing, categorical", np.where(r.rand(n, 9) < 0.85, np.nan, np.abs(np.round(X))).astype("f4"), {"feature_types": types}, {}),
    ("lossguide, sampling", X, {}, {"grow_policy": "lossguide", "max_leaves": 40, "max_depth": 0, "subsample": 0.6, "colsample_bynode": 0.5}),
    ("dart", X, {}, {"booster": "dart", "rate_drop": 0.5}),
    ("dart, mostly missing", np.where(few == 0, np.nan, few).astype("f4"), {}, {"booster": "dart", "rate_drop": 0.5}),
    ("groups", X, {"group": [30] * (n // 30)}, {"objective": "rank:ndcg"}),
    ("vector leaf", X, {}, {"objective": "multi:softprob", "num_class": 3, "multi_strategy": "multi_output_tree"}),
]:
    P = {**base, **p}
    yy = (y + (np.nan_to_num(x[:, 2]) > 1)).astype("f4") if P["objective"] == "multi:softprob" else y
    a = ["train", "gradient_steps=0", "rounds=4", "eval_train=1", "digits=17", *[f"{k}={v}" for k, v in P.items()], *files("", x, yy, meta)]
    models, prints = [], []
    for extra in ([], ["batch_mb=1"], ["batch_mb=1", f"cache={T}cache"]):
        prints.append(orge(*a, *extra, f"model_out={T}m.json"))
        models.append(open(T + "m.json").read())
    report(name + ": in memory", models[0] == models[1] and prints[0] == prints[1])
    report(name + ": in a file", models[0] == models[2] and prints[0] == prints[2] and not os.path.exists(T + "cache"))
    if "group" in meta or "dart" in name: continue
    k = n // 4
    parts = [dict(data=x[i:i + k], label=yy[i:i + k], **{q: (v if q == "feature_types" else v[i:i + k]) for q, v in meta.items()}) for i in range(0, n, k)]
    it = Batches(parts, cache_prefix=T + "xgb")
    d = xgb.ExtMemQuantileDMatrix(it, max_bin=P.get("max_bin", 256), enable_categorical=True)
    b = xgb.train(P, d, 4)
    whole = xgb.DMatrix(x, **{q: v for q, v in meta.items() if q == "feature_types"})
    e = np.abs(b.predict(whole, output_margin=True) - xgb.Booster(model_file=T + "m.json").predict(whole, output_margin=True)).max()
    report(name + ": XGBoost external memory", e < 1e-5, e)
    del d, it

# Continued training needs the margins of the earlier trees, computed from the bins.
a = [*[f"{k}={v}" for k, v in base.items()], *files("", X, y, {"feature_types": types})]
orge("train", "rounds=3", f"model_out={T}first.json", *a)
got = []
for extra in ([], ["batch_mb=1", f"cache={T}cache"]):
    orge("train", "rounds=3", f"model={T}first.json", f"model_out={T}m.json", *a, *extra)
    got.append(open(T + "m.json").read())
report("continued training", got[0] == got[1])

# Text files, split at lines and queries.
q = np.sort(r.randint(0, 500, 40000))
with open(T + "a.libsvm", "w") as f:
    for i in range(40000): f.write(f"{int(y[i])} qid:{q[i]} " + " ".join(f"{j}:{X[i, j]:.4g}" for j in range(9) if X[i, j] == X[i, j]) + "\n")
np.savetxt(T + "a.csv", np.column_stack([y, np.nan_to_num(X)])[:40000], delimiter=",", fmt="%.5g")
for name, f, p in [("LibSVM with queries", "a.libsvm", ["objective=rank:ndcg"]), ("CSV", "a.csv", ["objective=binary:logistic"])]:
    got = []
    for extra in ([], ["batch_mb=1"], ["batch_mb=1", f"cache={T}cache"]):
        out = orge("train", "gradient_steps=0", "rounds=3", "eval_train=1", "digits=17", f"data={T}{f}", f"model_out={T}m.json", *p, *extra)
        got.append((out, open(T + "m.json").read()))
    report(name, got[0] == got[1] == got[2])
finish()
