"""Compares leaf positions, contributions, interactions, dumps and importance with XGBoost, on models that XGBoost trained."""
import json, os, subprocess, sys, tempfile, warnings
import numpy as np, xgboost as xgb

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORGE = os.path.join(ROOT, ".build", "orge")
T = tempfile.mkdtemp(prefix="orge-explain-") + "/"
r = np.random.RandomState(1)
failed = 0


def orge(*a):
    p = subprocess.run([ORGE, *a], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr.strip()[-300:])
    return p.stdout


def report(name, ok, note=""):
    global failed
    failed += not ok
    print(f"{name:44s}", "OK " if ok else "BAD", note)


def data(n=1500, cats=0, missing=0.1):
    X = r.normal(size=(n, 7)).astype("f4")
    X[:, 3] = np.round(X[:, 3] * 3)
    for c in range(cats):
        X[:, c] = r.randint(0, 9, n)
    y = np.nan_to_num(X[:, 1]) * X[:, 2] + (X[:, 0] % 3) + X[:, 3] * 0.3 + r.normal(size=n) * 0.2
    if missing:
        X[r.rand(*X.shape) < missing] = np.nan
    return X, y.astype("f4")


def case(name, params, X, y, rounds=6, types=None, margin=None, fmap=None, inter=True, text=True):
    d = xgb.DMatrix(X, label=y, feature_types=types, enable_categorical=types is not None, base_margin=margin)
    b = xgb.train({"nthread": 4, "max_depth": 4, **params}, d, rounds)
    b.save_model(T + "m.json")
    q = X[:200]
    dq = xgb.DMatrix(q, feature_types=types, enable_categorical=types is not None, base_margin=None if margin is None else margin[:200])
    np.save(T + "x.npy", q)
    a = [f"data={T}x.npy", f"model={T}m.json", f"out={T}o.npy"]
    if types: a.append("feature_types=" + ",".join(types))
    if margin is not None: np.save(T + "bm.npy", margin[:200].astype("f4")); a.append(f"base_margin={T}bm.npy")
    linear = params.get("booster") == "gblinear"
    vector = params.get("multi_strategy") == "multi_output_tree"
    kinds = {"contribs": dict(pred_contribs=True)}
    if not vector: kinds["approx_contribs"] = dict(pred_contribs=True, approx_contribs=True)
    if inter: kinds["interactions"] = dict(pred_interactions=True)
    if not linear: kinds["leaf"] = dict(pred_leaf=True)
    for kind, kw in kinds.items():
        for rng in ([(0, 0)] if linear else [(0, 0), (0, 3)]):
            want = b.predict(dq, iteration_range=rng, **kw)
            orge("predict", f"output={kind}", f"first_round={rng[0]}", f"last_round={rng[1]}", *a)
            got = np.load(T + "o.npy").reshape(want.shape)
            scale = max(1, np.abs(want).max())
            e = np.abs(got - want).max() / scale
            # The two libraries add float32 terms in a different order.
            report(f"{name} {kind} {rng}", e == 0 if kind == "leaf" else e < 2e-6 * (4 if kind == "interactions" else 1), f"{e:.1e}")
    if not text: return
    extra = []
    if fmap: open(T + "f.txt", "w").write(fmap); extra = [f"fmap={T}f.txt"]
    for fmt in ["text", "json"] + ([] if linear else ["dot"]):
        for stats in [0, 1]:
            b.dump_model(T + "want", fmap=T + "f.txt" if fmap else "", with_stats=bool(stats), dump_format=fmt)
            orge("dump", f"model={T}m.json", f"format={fmt}", f"stats={stats}", f"out={T}got", *extra)
            u, v = open(T + "want").read(), open(T + "got").read()
            at = next((i for i in range(min(len(u), len(v))) if u[i] != v[i]), min(len(u), len(v)))
            report(f"{name} dump {fmt} stats={stats}", u == v, "" if u == v else repr(u[max(0, at - 60):at + 40]) + " <> " + repr(v[max(0, at - 60):at + 40]))
    for kind in ["weight"] if linear else ["weight", "gain", "total_gain", "cover", "total_cover"]:
        want = b.get_score(importance_type=kind)
        got = {}
        for l in orge("importance", f"model={T}m.json", f"output={kind}").splitlines():
            f, v = l.split("\t"); got.setdefault(f, []).append(float(v))
        want = {k: v if isinstance(v, list) else [v] for k, v in want.items()}
        ok = want.keys() == got.keys() and all(np.allclose(want[k], got[k], rtol=2e-6) for k in want)
        report(f"{name} importance {kind}", ok, "" if ok else f"{want} {got}")


X, y = data()
case("regression", {}, X, y)
case("deep", {"max_depth": 12, "min_child_weight": 0}, X, y, rounds=4)
case("lossguide", {"max_depth": 0, "max_leaves": 60, "grow_policy": "lossguide"}, X, y)
case("binary", {"objective": "binary:logistic"}, X, (y > 0).astype("f4"))
case("multiclass", {"objective": "multi:softprob", "num_class": 3, "num_parallel_tree": 2, "subsample": 0.7}, X, np.digitize(y, [-1, 1]))
case("base margin", {}, X, y, margin=r.normal(size=len(X)).astype("f4"))
case("dart", {"booster": "dart", "rate_drop": 0.4, "seed": 3}, X, y, rounds=8)
case("linear", {"booster": "gblinear"}, X, y)
case("linear multiclass", {"booster": "gblinear", "objective": "multi:softprob", "num_class": 3}, X, np.digitize(y, [-1, 1]))
Xc, yc = data(cats=2)
case("categorical", {"max_cat_to_onehot": 4}, Xc, yc, types=["c", "c"] + ["q"] * 5)
case("one-hot", {"max_cat_to_onehot": 40}, Xc, yc, types=["c", "c"] + ["q"] * 5)
Xi = X.copy(); Xi[:, 4] = Xi[:, 4] > 0; yi = y + 2 * Xi[:, 4]
case("feature map", {}, Xi, yi, fmap="0 age q\n1 he\"i\\ght float\n2 w\\u00e9 q\n3 count int\n4 flag i\n5 x5 q\n6 x6 q\n")
case("one leaf", {"gamma": 1e9}, X, y)
case("constant", {}, X, np.ones(len(X)), rounds=3)
case("vector leaf", {"multi_strategy": "multi_output_tree"}, X, np.stack([y, 1 - y, y * y], 1))
case("one tree per target", {}, X, np.stack([y, 1 - y, y * y], 1))
print("failed:", failed)
sys.exit(failed > 0)
