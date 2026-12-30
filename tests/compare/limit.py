"""max_categories against a build without it (.versions/reference if there, or ORGE_REFERENCE) on data that was limited by hand:
the same trees, scores and predictions. Then files: loading, continuing and slicing, also after XGBoost saved the model."""
import json, os, subprocess, sys, itertools
sys.argv = sys.argv[:1]
from common import B, T
import numpy as np, xgboost as xgb
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD = os.environ.get("ORGE_REFERENCE") or R + "/.versions/reference/orge"
if not os.path.exists(OLD): OLD = B
bad = total = 0


def report(name, ok, note=""):
    global bad, total
    total += 1; bad += not ok; print(f"{name:66s}", "OK" if ok else "BAD", "" if ok else str(note)[:300], flush=True)


def orge(b, *a):
    p = subprocess.run([b, *map(str, a)], capture_output=True, text=True)
    if p.returncode: raise RuntimeError(p.stderr[-300:])
    return p.stdout


def write(pre, form, x, y):
    """The arguments for one dataset, dense, sparse, or with texts in the categorical columns."""
    np.save(f"{T}{pre}y.npy", y.astype("f4"))
    if form == "dense": np.save(f"{T}{pre}x.npy", x.astype("f4")); return [f"data={T}{pre}x.npy", f"label={T}{pre}y.npy"]
    if form == "sparse":
        open(f"{T}{pre}.svm", "w").write("".join(f"{a:.9g} " + " ".join(f"{j}:{v:.9g}" for j, v in enumerate(row) if v == v) + "\n" for a, row in zip(y, x)))
        return [f"data={T}{pre}.svm"]
    cell = lambda j, v: "" if v != v else f"t{int(v):05d}" if j in CATS else f"{v:.9g}"
    open(f"{T}{pre}.csv", "w").write("".join(f"{a:.9g}," + ",".join(cell(j, v) for j, v in enumerate(row)) + "\n" for a, row in zip(y, x)))
    return [f"data={T}{pre}.csv", "text_features=" + ",".join(map(str, CATS))]


CATS, COLS = [0, 2, 5], 7
TYPES = "feature_types=" + ",".join("c" if j in CATS else "q" for j in range(COLS))


def data(n, seed, missing=.1):
    r = np.random.RandomState(seed); x = r.normal(size=(n, COLS)).astype("f4")
    x[:, 0] = np.minimum(r.geometric(.04, n) * 7, 900); x[:, 2] = r.randint(0, 40, n) * 311; x[:, 5] = r.randint(0, 3, n)
    x[r.rand(n, COLS) < missing] = np.nan
    if seed: x[r.rand(n) < .1, 0] = 5000  # not in the training data
    s = np.sin(np.nan_to_num(x[:, 0])) + np.cos(np.nan_to_num(x[:, 2]) * 3) + np.nan_to_num(x[:, 1]) + (x[:, 5] == 1)
    return x, s + r.normal(size=n) * .3


def kept(x, most):
    out = {}
    for j in CATS:
        u, c = np.unique(x[~np.isnan(x[:, j]), j], return_counts=True)
        out[j] = np.sort(u[np.lexsort((u, -c))[:most]])
    return out


def limited(x, keep, rank):
    x = x.copy()
    for j, u in keep.items():
        known = np.isin(x[:, j], u); v = x[:, j].copy(); x[:, j] = np.nan
        x[known, j] = np.searchsorted(u, v[known]) if rank else v[known]
    return x


def same(mine, ref, keep, text):
    """Whether two model files hold the same trees, when the codes of `ref` are places among the kept categories."""
    a, b = (json.load(open(f))["learner"]["gradient_booster"]["model"] for f in (mine, ref))
    if len(a["trees"]) != len(b["trees"]) or a.get("weight_drop") != b.get("weight_drop"): return "number or weight of trees"
    for t, (p, q) in enumerate(zip(a["trees"], b["trees"])):
        for k, begin, size in zip(q["categories_nodes"], q["categories_segments"], q["categories_sizes"]):
            u = keep[q["split_indices"][k]]
            if text: continue
            q["categories"][begin:begin + size] = [int(u[c]) for c in q["categories"][begin:begin + size]]
        for k in q:
            if not np.array_equal(np.array(p[k], dtype=object).astype(str), np.array(q[k], dtype=object).astype(str)): return f"tree {t}: {k} {[(i, u, v) for i, (u, v) in enumerate(zip(p[k], q[k])) if str(u) != str(v)][:3]}"
    return ""


BASE = {"objective": "binary:logistic", "max_depth": 5, "nthread": 4, "seed": 3}
CASES = {"one category per split": {}, "groups": {"max_cat_to_onehot": 2}, "approx": {"tree_method": "approx", "max_cat_to_onehot": 4}, "approx, squared": {"tree_method": "approx", "objective": "reg:squarederror"},
    "lossguide": {"grow_policy": "lossguide", "max_leaves": 20, "max_depth": 0}, "sampling": {"subsample": .6, "colsample_bynode": .7, "num_parallel_tree": 3},
    "dart": {"booster": "dart", "rate_drop": .4, "max_cat_to_onehot": 2}, "refresh and prune": {"updater": "grow_quantile_histmaker,prune,refresh", "gamma": .5}, "approx, dart": {"tree_method": "approx", "booster": "dart", "rate_drop": .4},
    "classes": {"objective": "multi:softprob", "num_class": 3}, "vector leaves": {"objective": "multi:softprob", "num_class": 3, "multi_strategy": "multi_output_tree", "max_cat_to_onehot": 2},
    "rank:ndcg": {"objective": "rank:ndcg", "eval_metric": "ndcg@5"}, "rank:pairwise, groups": {"objective": "rank:pairwise", "max_cat_to_onehot": 2}, "rank:map, approx": {"objective": "rank:map", "eval_metric": "map", "tree_method": "approx"},
    "survival:cox": {"objective": "survival:cox"}, "survival:aft, groups": {"objective": "survival:aft", "aft_loss_distribution": "logistic", "max_cat_to_onehot": 2}}


def labels(v, objective, classes, pre):
    """The labels that suit the objective, and arguments for the groups or bounds that it needs."""
    if classes: return np.digitize(v, [.3, 1.2]), []
    if objective.startswith("rank"): np.save(f"{T}{pre}g.npy", np.full(len(v) // 20, 20, "u4")); return np.digitize(v, [.8] if "map" in objective else [0, .8, 1.6]), [f"group={T}{pre}g.npy"]
    if "cox" in objective: return np.exp(v / 2) * np.where(np.arange(len(v)) % 3 == 0, -1, 1), []
    if "aft" in objective:
        low = np.exp(v / 2).astype("f4"); np.save(f"{T}{pre}lo.npy", low); np.save(f"{T}{pre}up.npy", np.where(np.arange(len(v)) % 3 == 0, np.inf, low).astype("f4"))
        return low, [f"label_lower_bound={T}{pre}lo.npy", f"label_upper_bound={T}{pre}up.npy"]
    return (v if "reg" in objective else v > .8), []


x, s = data(3000, 0); z, sz = data(1500, 1)
KINDS = ["margin", "value", "leaf", "contribs", "approx_contribs", "interactions"]
for (name, q), form, most in itertools.product(CASES.items(), ("dense", "sparse", "text"), (1, 10, 1000)):
    p = {**BASE, **q}; classes = p.get("num_class", 0)
    (y, more), (yz, morez) = labels(s, p["objective"], classes, "n"), labels(sz, p["objective"], classes, "nz")
    y, yz = (y * 1.).astype("f4"), (yz * 1.).astype("f4"); keep = kept(x, most); args = [f"{k}={v}" for k, v in p.items()] + ["rounds=6", "eval_train=1", "digits=17"]
    typed = [] if form == "text" else [TYPES]; note = ""
    # By hand: codes by label order, the others missing.
    plain = "dense" if form == "text" else form
    h, hz = write("h", plain, limited(x, keep, True), y), write("hz", plain, limited(z, keep, True), yz)
    n, nz = write("n", form, x, y), write("nz", form, z, yz)
    if form == "sparse": hz, nz = hz + [TYPES], nz + [TYPES]
    ev = lambda a: ["eval." + v for v in a if not v.startswith("feature_types")] + (["eval." + TYPES] if form != "text" else [])
    args += more + ["eval." + v for v in morez]
    want = orge(OLD, "train", *h, TYPES, *["eval." + v for v in hz if not v.startswith("feature_types")], "eval." + TYPES, f"model_out={T}h.json", *args)
    got = orge(B, "train", *n, *typed, *ev(nz), f"max_categories={most}", f"model_out={T}n.json", *args)
    if got.replace("\t", " ").split("saved")[0] != want.replace("\t", " ").split("saved")[0]: note += "scores "
    note += same(T + "n.json", T + "h.json", keep, form == "text")
    for kind in KINDS:
        if "vector" in name and kind not in ("margin", "value", "leaf"): continue
        a = [v for v in hz if not v.startswith("feature_types")]; b = [v for v in nz if not v.startswith("feature_types")]
        orge(B if kind == "approx_contribs" else OLD, "predict", f"output={kind}", f"model={T}h.json", *a, TYPES, f"out={T}h.npy")
        orge(B, "predict", f"output={kind}", f"model={T}n.json", *b, *typed, f"out={T}n.npy")
        if not np.array_equal(np.load(T + "h.npy"), np.load(T + "n.npy")): note += f" {kind}"
    report(f"{name}, {form}, limit {most}", note == "", note)

# Files.
y = (s > .8) * 1.; args = [f"{k}={v}" for k, v in BASE.items()]
for form in ("dense", "text"):
    n, nz = write("n", form, x, y), write("nz", form, z, (sz > .8) * 1.); typed = [TYPES] if form == "dense" else []
    def predict(model, *more): orge(B, "predict", "output=margin", f"model={T}{model}", *nz, *typed, f"out={T}p.npy", *more); return np.load(T + "p.npy")
    orge(B, "train", *n, *typed, "max_categories=10", "rounds=8", f"model_out={T}all.json", *args); want = predict("all.json")
    orge(B, "train", *n, *typed, "max_categories=10", "rounds=5", f"model_out={T}five.json", *args)
    booster = xgb.Booster(model_file=T + "five.json"); booster.save_model(T + "back.json"); booster.save_model(T + "back.ubj")
    five = predict("five.json")
    for f in ("back.json", "back.ubj"): report(f"{form}: saved by XGBoost as {f}", np.array_equal(predict(f), five))
    report(f"{form}: the first five rounds", np.array_equal(predict("all.json", "last_round=5"), five))
    for f in ("five.json", "back.ubj"):
        orge(B, "train", *n, *typed, f"model={T}{f}", "rounds=3", f"model_out={T}more.json", *args)
        report(f"{form}: continued from {f}", np.abs(predict("more.json") - want).max() < 1e-5, np.abs(predict("more.json") - want).max())
        report(f"{form}: the limit stays", json.load(open(T + "more.json"))["learner"]["attributes"] == json.load(open(T + "five.json"))["learner"]["attributes"])
    # In this data other categories are frequent.
    orge(B, "train", *nz, *typed, f"model={T}five.json", "rounds=1", f"model_out={T}more.json", *args)
    report(f"{form}: no new count on other data", json.load(open(T + "more.json"))["learner"]["attributes"] == json.load(open(T + "five.json"))["learner"]["attributes"])
    first = booster[:3]; first.save_model(T + "cut.json")
    report(f"{form}: slice", np.array_equal(predict("cut.json"), predict("five.json", "last_round=3")))
    if form == "dense":
        keep = kept(x, 10); types = ["c" if j in CATS else "q" for j in range(COLS)]; d = xgb.DMatrix(limited(z, keep, False), feature_types=types, enable_categorical=True)
        report("XGBoost predicts kept codes and missing values alike", np.allclose(booster.predict(d, output_margin=True), five.reshape(-1), atol=1e-6))
        print("  with rare and unseen codes XGBoost differs in", (np.abs(booster.predict(xgb.DMatrix(z, feature_types=types, enable_categorical=True), output_margin=True) - five.reshape(-1)) > 1e-6).mean().round(3), "of the rows")


def refused(*a):
    try: orge(B, *a)
    except RuntimeError as e: return str(e).strip()
    return "accepted"


n = write("n", "dense", x, y) + [TYPES, "rounds=2", *args]
for name, a, want in [("symmetric trees", ["max_categories=9", "grow_policy=symmetric"], "ctr_leaf_count_limit"), ("statistics", ["max_categories=9", "cat_encoding=ctr"], "ctr_leaf_count_limit"),
        ("linear", ["max_categories=9", "booster=gblinear"], "tree booster"), ("exact", ["max_categories=9", "tree_method=exact"], "exact"), ("cache", ["max_categories=9", f"cache={T}cache"], "max_categories"),
        ("another limit when continuing", ["max_categories=9", f"model={T}five.json"], "cannot change"), ("negative", ["max_categories=-1"], "max_categories")]:
    m = refused("train", *n, *a); report("refused: " + name, want in m, m)
print("ok", total - bad, "bad", bad); sys.exit(bad > 0)
