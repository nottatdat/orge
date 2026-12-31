"""Compares early stopping, learning-rate schedules, cross-validation and thread counts with XGBoost's Python package."""
import common
from common import *
from sklearn.model_selection import StratifiedKFold

common.only = ""
r = np.random.RandomState(2)


def report(name, ok, note=""):
    counts["ok" if ok else "bad"] += 1
    print(f"{name:40s}", "OK " if ok else "BAD", "" if ok else note)


def orge(*a):
    p = subprocess.run([B, *map(str, a)], capture_output=True, text=True)
    if p.returncode: raise RuntimeError(p.stderr[-300:])
    return p.stdout


def scores(text):
    return [[float(f.rsplit(":", 1)[1].split("+")[0]) for f in l.split("\t")[1:]] for l in text.splitlines() if l.startswith("[")]


n = 3000
X = r.normal(size=(n, 5)).astype("f4")
y = (X[:, 0] + r.normal(size=n) * 1.5 > 0.5).astype("f4")
Xt = r.normal(size=(800, 5)).astype("f4")
yt = (Xt[:, 0] + r.normal(size=800) * 1.5 > 0.5).astype("f4")
P = {"objective": "binary:logistic", "max_depth": 4, "nthread": 4}
base = [f"{k}={v}" for k, v in P.items()]
d, dt = xgb.DMatrix(X, label=y), xgb.DMatrix(Xt, label=yt)

for name, metrics, extra, kw in [
    ("last metric", ["logloss", "auc"], [], {}),
    ("logloss", ["auc", "logloss"], [], {}),
    ("named", ["auc", "logloss"], ["early_stopping_metric=auc"], dict(metric_name="auc")),
    ("train set", ["logloss"], ["early_stopping_data=train"], dict(data_name="train")),
    ("min delta", ["logloss"], ["min_delta=0.01"], dict(min_delta=0.01)),
    ("save best", ["logloss"], ["save_best=1"], dict(save_best=True)),
    ("minimize auc", ["auc"], ["maximize=0"], dict(maximize=False)),
]:
    res = {}
    es = xgb.callback.EarlyStopping(rounds=3, **kw)
    b = xgb.train({**P, "eval_metric": metrics}, d, 40, evals=[(d, "train"), (dt, "test")], callbacks=[es], evals_result=res, verbose_eval=False)
    out = orge("train", "rounds=40", "eval_train=1", "digits=17", "early_stopping_rounds=3", f"model_out={T}m.json", *base, *[f"eval_metric={m}" for m in metrics], *extra, *files("", X, y, {}), *files("eval.", Xt, yt, {}))
    mine = np.array(scores(out))
    want = np.array([res[s][m] for s in ("train", "test") for m in metrics]).T
    c = xgb.Booster(model_file=T + "m.json")
    ok = mine.shape == want.shape and np.allclose(mine, want, rtol=1e-6) and c.num_boosted_rounds() == b.num_boosted_rounds() and c.attr("best_iteration") == b.attr("best_iteration") and np.isclose(float(c.attr("best_score")), float(b.attr("best_score")), rtol=1e-6)
    report("early stopping " + name, ok, f"{mine.shape} {want.shape} {c.num_boosted_rounds()} {b.num_boosted_rounds()} {c.attributes()} {b.attributes()}")

rates = [0.5, 0.3, 0.2, 0.1, 0.05]
b = xgb.train(P, d, 5, callbacks=[xgb.callback.LearningRateScheduler(rates)])
orge("train", "rounds=5", f"learning_rates={','.join(map(str, rates))}", f"model_out={T}m.json", *base, *files("", X, y, {}))
report("learning rates", np.allclose(xgb.Booster(model_file=T + "m.json").predict(d), b.predict(d), rtol=1e-6))

# The model does not depend on the number of threads.
seen = set()
for t in (1, 2, 3, 4):
    orge("train", "rounds=5", "subsample=0.7", "colsample_bynode=0.7", f"model_out={T}m.json", *base, f"nthread={t}", *files("", X, y, {}))
    seen.add(open(T + "m.json").read())
report("same model for 1 to 4 threads", len(seen) == 1)

os.makedirs(T + "ck")
orge("train", "rounds=7", f"checkpoint={T}ck", "checkpoint_interval=3", *base, *files("", X, y, {}))
report("checkpoints", sorted(os.listdir(T + "ck")) == ["model_2.ubj", "model_5.ubj"] and xgb.Booster(model_file=T + "ck/model_5.ubj").num_boosted_rounds() == 6)

yc = np.digitize(X[:, 0] + X[:, 1], [-0.7, 1]).astype("f4")
g = [30] * 100
for name, yy, p, a, kw, meta in [
    ("plain", y, {}, [], {}, {}),
    ("5 folds, seed", y, {}, ["folds=5", "cv_seed=7"], dict(nfold=5, seed=7), {}),
    ("no shuffle", y, {}, ["shuffle=0"], dict(shuffle=False), {}),
    ("stratified", y, {}, ["stratified=1", "cv_seed=3"], dict(stratified=True, seed=3), {}),
    ("stratified ordered", y, {}, ["stratified=1", "shuffle=0"], dict(stratified=True, shuffle=False), {}),
    ("stratified multiclass", yc, {"objective": "multi:softprob", "num_class": 3}, ["stratified=1"], dict(stratified=True), {}),
    ("early stopping", y, {}, ["early_stopping_rounds=2", "rounds=40"], dict(early_stopping_rounds=2, num_boost_round=40), {}),
    ("weights", y, {"eval_metric": ["auc", "logloss"]}, [], {}, {"weight": r.rand(n).astype("f4")}),
    ("groups", np.round(yc), {"objective": "rank:ndcg"}, ["folds=4"], dict(nfold=4), {"group": g}),
    ("group weights", np.round(yc), {"objective": "rank:ndcg"}, ["folds=4"], dict(nfold=4), {"group": g, "weight": r.rand(100).astype("f4")}),
]:
    q = {**P, **p}
    want = xgb.cv(q, xgb.DMatrix(X, label=yy, **meta), **{"num_boost_round": 6, **kw})
    flat = [f"{k}={v}" for k, vs in q.items() for v in (vs if isinstance(vs, list) else [vs])]
    out = orge("cv", "rounds=6", "digits=17", *flat, *a, *files("", X, yy, meta))
    mine = np.array(scores(out))
    ref = want[[c for c in want.columns if c.endswith("-mean")]].to_numpy()
    report("cv " + name, mine.shape == ref.shape and np.allclose(mine, ref, rtol=1e-5), f"{mine.shape} {ref.shape}\n{(mine - ref).tolist()}")

# Text categories whose numbering differs between training and prediction: both libraries must recode them.
import pandas as pd
town = np.array(["oslo", "lima", "rome", "kyiv", "bern", "cairo"])[r.integers(0, 6, n) if hasattr(r, "integers") else r.randint(0, 6, n)]; num = r.rand(n).astype("f4")
lab = ((np.char.find(town, "o") >= 0) ^ (num > .6)).astype("f4")
def csv(name, order, label): open(T + name, "w").write("".join((f"{lab[i]:g}," if label else "") + f"{town[i]},{num[i]:.9g}\n" for i in order))
def table(order, cats): return pd.DataFrame({"a": pd.Categorical(town[order], categories=cats), "b": num[order]})
first, back = np.arange(n), np.argsort(town, kind="stable")[::-1]; names = lambda o: list(dict.fromkeys(town[o]))
csv("a.csv", first, True); csv("b.csv", back, False)
for method in ("hist", "approx"):
    q = {"objective": "binary:logistic", "tree_method": method, "max_depth": 4, "max_cat_to_onehot": 2, "nthread": 4}
    b = xgb.train(q, xgb.DMatrix(table(first, names(first)), label=lab, enable_categorical=True), 6); want = b.predict(xgb.DMatrix(table(back, names(back)), enable_categorical=True))
    orge("train", "rounds=6", f"data={T}a.csv", "text_features=0", f"model_out={T}cat.orge", *[f"{k}={v}" for k, v in q.items()])
    orge("predict", f"model={T}cat.orge", f"data={T}b.csv", "label_column=none", "text_features=0", f"out={T}cat.npy")
    report("recoded categories " + method, np.allclose(np.load(T + "cat.npy").ravel(), want, atol=1e-6))

# Text for a numeric feature, numbers for a text feature: errors that name the feature, also for evaluation data.
def refused(*a):
    try: orge(*a)
    except RuntimeError as e: return str(e)
    return "accepted"
open(T + "n.csv", "w").write("".join(f"{lab[i]:g},{i % 6},{num[i]:.9g}\n" for i in range(n)))
orge("train", "rounds=2", f"data={T}n.csv", f"model_out={T}num.json", "objective=binary:logistic")
u = ["objective=binary:logistic", "rounds=1"]
for name, a in {"text for numbers": ["predict", f"model={T}num.json", f"data={T}a.csv", "text_features=0"], "numbers for text": ["predict", f"model={T}cat.orge", f"data={T}n.csv"],
        "numbers typed q for text": ["predict", f"model={T}cat.orge", f"data={T}n.csv", "feature_types=q,q"], "evaluation": ["train", f"data={T}a.csv", "text_features=0", f"eval.data={T}n.csv", *u],
        "evaluation, reverse": ["train", f"data={T}n.csv", f"eval.data={T}a.csv", "eval.text_features=0", *u], "continued": ["train", f"data={T}n.csv", f"model={T}cat.orge", *u]}.items():
    m = refused(*a); report("mixed kinds: " + name, "feature 0" in m and "in the model" in m, m)
report("codes of the model with their type", refused("predict", f"model={T}cat.orge", f"data={T}n.csv", "feature_types=c,q", f"out={T}codes.npy") == "accepted")

# The binary data file and the saved configuration give the same model as the text file and the arguments.
q = ["objective=binary:logistic", "max_depth=4", "eta=0.3", "max_cat_to_onehot=2"]
orge("convert", f"data={T}a.csv", "text_features=0", f"out={T}a.orgedata")
orge("train", "rounds=4", f"data={T}a.csv", "text_features=0", f"model_out={T}one.json", f"config_out={T}saved.txt", *q)
orge("train", "rounds=4", f"data={T}a.orgedata", f"config={T}saved.txt", f"model_out={T}two.json")
report("binary data and saved configuration", open(T + "one.json").read() == open(T + "two.json").read())

# XGBoost's binary files, both ways. Theirs names the version of the program, ours the oldest that reads the layout; theirs has no order of the labels.
import pandas as pd
import scipy.sparse as sp
hole = np.where(r.random(X.shape) < 0.2, np.nan, X).astype("f4"); thin = sp.random(n, 40, 0.05, "csr", "f4", random_state=1); k = r.randint(0, 6, n)
tables = {"plain": (dict(data=X, label=y), {"objective": "binary:logistic"}), "missing": (dict(data=hole, label=y, weight=r.random(n)), {}), "sparse": (dict(data=thin, label=y), {}), "no label": (dict(data=X), None),
          "names": (dict(data=X, label=y, feature_names=list("abcdé"), feature_types=["q", "int", "float", "i", "q"], feature_weights=[1, 2, 3, 4, 5]), {"colsample_bytree": 0.6}),
          "groups": (dict(data=X, label=k, group=[n // 4] * 4, weight=[1, 2, 3, 4]), {"objective": "rank:ndcg"}), "outputs": (dict(data=X, label=np.c_[y, X[:, 1]], base_margin=np.c_[y, y] / 9), {}),
          "bounds": (dict(data=X, label_lower_bound=np.exp(X[:, 0]), label_upper_bound=np.exp(X[:, 0]) + k), {"objective": "survival:aft"}),
          "codes": (dict(data=np.c_[k, X].astype("f4"), label=y, feature_types=["c"] + ["q"] * 5), {}),
          "text": (dict(data=pd.DataFrame({"n": X[:, 0], "t": pd.Categorical(np.array(["b", "a", "é", "", "zz", "c"])[k]), "i": pd.Categorical(k * 10 - 7)}), label=y, enable_categorical=True), {"max_cat_to_onehot": 2})}
for name, (a, q) in tables.items():
    d = xgb.DMatrix(**a); d.save_binary(T + "theirs.bin"); orge("convert", f"data={T}theirs.bin", f"out={T}ours.buffer"); theirs, ours = (open(T + f, "rb").read() for f in ("theirs.bin", "ours.buffer"))
    back = xgb.DMatrix(T + "ours.buffer"); back.save_binary(T + "again.bin"); again = open(T + "again.bin", "rb").read()
    if name == "text": orge("convert", f"data={T}again.bin", f"out={T}twice.buffer"); same = open(T + "twice.buffer", "rb").read() == ours
    else: same = again == theirs and ours[:12] + theirs[12:24] + ours[24:] == theirs
    report("binary file, bytes: " + name, same, f"{len(theirs)} {len(ours)} {len(again)}")
    if q is None: continue
    q = {"max_depth": 4, "nthread": 4, "seed": 3, **q}; want = xgb.train(q, d, 4); got = xgb.train(q, back, 4)
    orge("train", "rounds=4", f"data={T}theirs.bin", f"model_out={T}b.ubj", *[f"{i}={v}" for i, v in q.items()]); orge("predict", f"model={T}b.ubj", f"data={T}theirs.bin", f"out={T}b.npy")
    w = want.predict(d); report("binary file, models: " + name, np.array_equal(w, got.predict(back)) and np.allclose(np.load(T + "b.npy").reshape(w.shape), w, atol=1e-5, rtol=1e-5))
report("binary file in batches", "in batches" in refused("train", f"data={T}theirs.bin", "batch_mb=1"))
finish()
