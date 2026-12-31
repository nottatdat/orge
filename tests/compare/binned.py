"""Files with bins: training on them gives the same model, byte for byte, as training on the values, and predictions from them are the same."""
import common
from common import *
from concurrent.futures import ThreadPoolExecutor

common.only = ""
r = np.random.RandomState(8)


def report(name, ok, note=""):
    counts["ok" if ok else "bad"] += 1
    print(f"{name:52s}", "OK " if ok else "BAD", "" if ok else note, flush=True)


def orge(*a):
    p = subprocess.run([B, *map(str, a)], capture_output=True, text=True)
    if p.returncode: raise RuntimeError(p.stderr[-300:])
    return p.stdout


def refused(*a):
    try: orge(*a)
    except RuntimeError as e: return str(e)
    return "accepted"


n = 24000
X = r.normal(size=(n, 9)).astype("f4")
X[:, 3] = np.round(X[:, 3]); X[:, 4] = np.round(X[:, 4] * 100); X[:, 5] = r.randint(0, 40, n)
X[r.rand(n, 9) < 0.05] = np.nan
X[:, 5] = np.nan_to_num(X[:, 5]); X[:, 8] = X[:, 8] ** 3
y = (np.nan_to_num(X[:, 0] * X[:, 1]) + X[:, 5] % 3 + r.normal(size=n) > 1).astype("f4")
few = np.where(r.rand(n, 9) < 0.1, X, np.nan).astype("f4")
w = r.rand(n).astype("f4"); none = np.where(r.rand(n) < 0.3, 0, w).astype("f4"); tall = X.copy(); tall[none == 0] *= 9; tall[:, 5] = X[:, 5]
types = {"feature_types": "q,q,q,q,q,c,q,q,q"}
hot = np.eye(12, dtype="f4")[r.randint(0, 12, n)]
base = {"objective": "binary:logistic", "max_depth": 5, "eta": 0.4}
cases = [
    ("dense", X, {}, {}), ("weights", X, {"weight": w}, {}), ("rows without weight", tall, {"weight": none}, {}), ("categorical", X, types, {}), ("1000 bins", X, {}, {"max_bin": 1000}), ("20 bins", X, {}, {"max_bin": 20}),
    ("70000 bins", X, {}, {"max_bin": 70000}), ("sparse", few, {}, {}), ("sparse, categorical", few, types, {}), ("one-hot", np.c_[X, hot], {}, {}),
    ("lossguide, sampling", X, {}, {"grow_policy": "lossguide", "max_leaves": 40, "max_depth": 0, "subsample": 0.6, "colsample_bynode": 0.5}), ("dart", X, {}, {"booster": "dart", "rate_drop": 0.5}),
    ("groups", X, {"group": np.full(n // 30, 30)}, {"objective": "rank:ndcg"}), ("vector leaf", X, {}, {"objective": "multi:softprob", "num_class": 3, "multi_strategy": "multi_output_tree"}), ("gradient steps", X, {}, {"gradient_steps": 127}),
]
np.save(T + "y.npy", y)


def one(case):
    name, x, meta, p = case; at = T + name.replace(" ", "_").replace(",", "") + "-"; out = []
    np.save(at + "x.npy", x); np.save(at + "half.npy", x[: n // 2]); np.save(at + "hy.npy", y[: n // 2])
    m = []
    for k, v in meta.items():
        if k != "feature_types": np.save(at + k + ".npy", v); v = at + k + ".npy"
        m.append(f"{k}={v}")
    raw = [f"data={at}x.npy", f"label={T}y.npy", *m]; bins = [f"max_bin={p.get('max_bin', 256)}"]; P = [f"{k}={v}" for k, v in {**base, **p}.items()] + ["rounds=6", "digits=17"]
    orge("convert", *raw, *bins, "bins=1", f"out={at}b.orgedata"); orge("convert", *raw, *bins, "batch_mb=1", "bins=1", f"out={at}m.orgedata")
    # Test data beyond the range of the training data, with the cuts of the training file.
    t = x[::-3].copy(); t[::5, 0] = 50; t[1::5, 1] = -50; np.save(at + "t.npy", t); np.save(at + "ty.npy", y[::-3]); held = [f"eval.data={at}t.npy", f"eval.label={at}ty.npy"]
    kind = [a for a in m if a.startswith("feature_types")]; orge("convert", f"data={at}t.npy", f"label={at}ty.npy", *kind, f"like={at}b.orgedata", f"out={at}t.orgedata")
    ranks = "groups" in name
    a = orge("train", *raw, *P, *([] if ranks else held + [f"eval.{k}" for k in kind]), "nthread=3", f"model_out={at}raw.ubj")
    model = open(at + "raw.ubj", "rb").read()
    for how, own in (("bins", [f"data={at}b.orgedata", "nthread=3"]), ("1 thread", [f"data={at}b.orgedata", "nthread=1"]), ("map", [f"data={at}m.orgedata", "mmap=1", "nthread=3"]), ("batches", [f"data={at}m.orgedata", "nthread=2"])):
        b = orge("train", *own, *P, *([] if ranks else [f"eval.data={at}t.orgedata"]), f"model_out={at}b.ubj")
        out.append((f"{name}: {how}", open(at + "b.ubj", "rb").read() == model and a == b, f"{len(a)} {len(b)}"))
    for output in ("margin", "leaf", "contribs"):
        if output == "contribs" and "70000" in name: continue
        got = []
        for d in ([f"data={at}t.npy", *kind], [f"data={at}t.orgedata"]): orge("predict", *d, f"model={at}raw.ubj", f"output={output}", f"out={at}p.npy"); got.append(np.load(at + "p.npy"))
        out.append((f"{name}: {output}", np.array_equal(*got), ""))
    # Values without weight may lie above all cuts: then the bins may not tell enough, and orge says so.
    orge("predict", f"data={at}x.npy", *kind, f"model={at}raw.ubj", "output=margin", f"out={at}p.npy"); want = np.load(at + "p.npy")
    for f in "bm":
        e = refused("predict", f"data={at}{f}.orgedata", f"model={at}raw.ubj", "output=margin", f"out={at}q.npy")
        out.append((f"{name}: training data, {f}", np.array_equal(np.load(at + "q.npy"), want) if e == "accepted" else "without weight" in name and "not one of its cuts" in e, e))
    return out


with ThreadPoolExecutor(2) as pool:
    for lines in pool.map(one, cases):
        for l in lines: report(*l)

# Labels of categories, continued training, other files, kept values, and what cannot work.
text = lambda rows, names: "".join(f"{y[i]:g},{names[int(X[i, 5]) % len(names)]},{'' if np.isnan(X[i, 0]) else X[i, 0]}\n" for i in rows)
open(T + "a.csv", "w").write(text(range(4000), ["oslo", "lima", "", "é b"])); open(T + "b.csv", "w").write(text(range(4000, 6000), ["é b", "oslo", "lima"])); open(T + "c.csv", "w").write(text(range(9), ["rome"]))
q = ["objective=binary:logistic", "max_depth=4", "rounds=5", "digits=17"]
orge("convert", f"data={T}a.csv", "text_features=0", "bins=1", f"out={T}a.orgedata"); orge("convert", f"data={T}b.csv", "text_features=0", f"like={T}a.orgedata", f"out={T}b.orgedata")
a = orge("train", f"data={T}a.csv", "text_features=0", f"eval.data={T}b.csv", "eval.text_features=0", *q, f"model_out={T}1.ubj"); b = orge("train", f"data={T}a.orgedata", f"eval.data={T}b.orgedata", *q, f"model_out={T}2.ubj")
report("text categories in another order", a == b and open(T + "1.ubj", "rb").read() == open(T + "2.ubj", "rb").read())
report("a category that the cuts do not have", "rome" in refused("convert", f"data={T}c.csv", "text_features=0", f"like={T}a.orgedata", f"out={T}c.orgedata"))
D = T + "dense-"; more = f"{T}more.orgedata"; orge("convert", f"data={D}x.npy", f"label={T}y.npy", "bins=1", "keep_values=1", f"out={more}")
for name, p in (("bins", []), ("approx", ["tree_method=approx"]), ("exact", ["tree_method=exact"]), ("linear", ["booster=gblinear"]), ("symmetric", ["grow_policy=symmetric"]), ("other max_bin", ["max_bin=64"]), ("max_categories", ["max_categories=5"])):
    for f, l in ((f"{D}x.npy", [f"label={T}y.npy"]), (more, [])): orge("train", f"data={f}", *l, *q, *p, f"model_out={T}{len(l)}.orge")
    report("kept values: " + name, open(T + "1.orge", "rb").read() == open(T + "0.orge", "rb").read())
    if p: report("only bins: " + name, "max_bin=256" in (e := refused("train", f"data={D}b.orgedata", *q, *p)) or "need the values" in e, e)
report("cv with kept values", orge("cv", f"data={D}x.npy", f"label={T}y.npy", *q) == orge("cv", f"data={more}", *q))
report("cv with bins", "holds only bins" in refused("cv", f"data={D}b.orgedata", *q)); report("weights later", "give those to convert" in refused("train", f"data={D}b.orgedata", f"weight={T}weights-weight.npy", *q))
report("labels later", refused("train", f"data={D}b.orgedata", f"label={T}y.npy", *q) == "accepted"); report("evaluation with other cuts", "cuts of the training data" in refused("train", f"data={D}b.orgedata", f"eval.data={T}1000_bins-b.orgedata", *q))
for f, l in ((f"{D}x.npy", [f"label={T}y.npy"]), (f"{D}b.orgedata", [])): orge("train", f"data={f}", *l, *q, f"model={D}raw.ubj", f"model_out={T}{len(l)}.ubj")
np.save(T + "sx.npy", np.where(none[:, None] > 0, np.where(X[:, :1] > 0, 1, np.nan), 100).astype("f4"))
s = [f"data={T}sx.npy", f"label={T}y.npy", f"weight={T}rows_without_weight-weight.npy"]; orge("convert", *s, "bins=1", f"out={T}s.orgedata"); orge("train", *s, *q, f"model_out={T}s.ubj")
report("values above all cuts", "not one of its cuts" in (e := refused("predict", f"data={T}s.orgedata", f"model={T}s.ubj")), e)
whole = open(D + "m.orgedata", "rb").read(); worst = 0
for i in range(40):
    b = bytearray(whole); b[int(r.randint(64 if i % 2 else 0, 64 + 24000 * 18 if i % 2 else 64))] ^= 1 << r.randint(8)
    if i % 8 == 0: b = b[: r.randint(len(b))]
    open(T + "bad.orgedata", "wb").write(b); code = subprocess.run([B, "train", f"data={T}bad.orgedata", "mmap=1", "rounds=1", "objective=binary:logistic"], capture_output=True).returncode; worst = max(worst, abs(code) if code != 1 else 0)
report("damaged files in a memory map", worst == 0, str(worst))
report("continued", open(T + "0.ubj", "rb").read() == open(T + "1.ubj", "rb").read())
orge("train", f"data={D}half.npy", f"label={D}hy.npy", *q, f"model_out={T}half.ubj"); report("a model with other cuts", "not one of its cuts" in refused("predict", f"data={D}b.orgedata", f"model={T}half.ubj")); report("continued with other cuts", "not one of its cuts" in refused("train", f"data={D}b.orgedata", f"model={T}half.ubj", *q))
report("values from a file with bins", orge("convert", f"data={more}", f"out={T}v.orgedata") == "" and orge("convert", f"data={D}x.npy", f"label={T}y.npy", f"out={T}w.orgedata") == "" and open(T + "v.orgedata", "rb").read() == open(T + "w.orgedata", "rb").read())
finish()
