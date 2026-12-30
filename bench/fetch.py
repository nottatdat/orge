"""Downloads the comparison datasets from public sources into .data/, records SHA-256 checksums in bench/checksums.txt and
converts each to one .npz file: x (float32; categories as codes), y, cats (categorical columns), n_train (rows before it are for training),
and group sizes for ranking. `python -I bench/fetch.py [name ...]`; the first download fixes a checksum, later ones must match it.

Splits: Adult, MSLR-WEB10K and MQ2008 have official ones, Higgs keeps its last 500,000 rows for testing. For all others the rows
are shuffled with seed 0 and the last fifth is the test set."""
import os, sys, hashlib, urllib.request, io, gzip, zipfile, tarfile, bz2, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DATA = ROOT + "/.data/"; SUMS = ROOT + "/bench/checksums.txt"
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/"
sums = dict(l.split()[::-1] for l in open(SUMS)) if os.path.exists(SUMS) else {}

def get(name, url):
    os.makedirs(DATA + "raw", exist_ok=True); path = DATA + "raw/" + name
    if not os.path.exists(path):
        print("downloading", url, flush=True)
        with urllib.request.urlopen(url, timeout=120) as r, open(path + ".part", "wb") as f:
            while b := r.read(1 << 20): f.write(b)
        os.rename(path + ".part", path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20): h.update(b)
    if sums.setdefault(name, h.hexdigest()) != h.hexdigest(): raise SystemExit(f"{name}: checksum differs from bench/checksums.txt")
    open(SUMS, "w").write("".join(f"{v}  {k}\n" for k, v in sorted(sums.items())))
    return path

def save(name, x, y, cats, n_train, **more):
    np.savez(DATA + name + ".npz", x=np.ascontiguousarray(x, "f4"), y=np.asarray(y, "f4"), cats=np.asarray(cats, "i4"), n_train=n_train, **more)
    print(name, x.shape, "categorical", len(cats), "train", n_train, "target mean %.4f" % np.mean(y), flush=True)

def shuffled(name, x, y, cats):
    o = np.random.RandomState(0).permutation(len(y)); save(name, x[o], np.asarray(y)[o], cats, len(y) - len(y) // 5)

def frame(d, cats):
    """Codes in order of appearance over all rows; a missing category stays missing."""
    out = np.empty(d.shape, "f4")
    for i, c in enumerate(d.columns):
        if c in cats: k = pd.factorize(d[c].astype("object"))[0].astype("f4"); k[k < 0] = np.nan; out[:, i] = k
        else: out[:, i] = pd.to_numeric(d[c], errors="coerce")
    return out, [i for i, c in enumerate(d.columns) if c in cats]

def openml(name, data_id, positive=None, all_cats=False):
    from sklearn.datasets import fetch_openml
    b = fetch_openml(data_id=data_id, as_frame=True, data_home=DATA + "openml", parser="auto")
    d, y = b.data, b.target
    cats = [c for c in d.columns if all_cats or d[c].dtype.name in ("category", "object", "str", "string")]
    x, c = frame(d, cats)
    y = (y.astype(str) == positive).values * 1. if positive is not None else y
    h = hashlib.sha256(x.tobytes()); h.update(np.asarray(y, "f4").tobytes())
    if sums.setdefault(name + ".values", h.hexdigest()) != h.hexdigest(): raise SystemExit(name + ": the values differ from bench/checksums.txt")
    open(SUMS, "w").write("".join(f"{v}  {k}\n" for k, v in sorted(sums.items())))
    shuffled(name, x, y, c)

def adult():
    names = "age workclass fnlwgt education education-num marital-status occupation relationship race sex capital-gain capital-loss hours-per-week native-country income".split()
    a, b = [pd.read_csv(get(f, UCI + "adult/" + f), names=names, skipinitialspace=True, na_values="?", skiprows=s) for f, s in (("adult.data", 0), ("adult.test", 1))]
    d = pd.concat([a, b]); y = d.pop("income").str.startswith(">50K").values * 1.
    x, c = frame(d, [n for n in d.columns if d[n].dtype.name in ("object", "str", "string")]); save("adult", x, y, c, len(a))
def covertype():
    d = pd.read_csv(get("covtype.data.gz", UCI + "covtype/covtype.data.gz"), header=None).values; shuffled("covertype", d[:, :54], d[:, 54] - 1, [])
def letters():
    d = pd.read_csv(get("letter-recognition.data", UCI + "letter-recognition/letter-recognition.data"), header=None); shuffled("letters", d.iloc[:, 1:].values, d[0].map(lambda c: ord(c) - 65).values, [])
def abalone():
    d = pd.read_csv(get("abalone.data", UCI + "abalone/abalone.data"), header=None); y = d.pop(8).values; x, c = frame(d, [0]); shuffled("abalone", x, y, c)
def california():
    from sklearn.datasets import fetch_california_housing
    b = fetch_california_housing(data_home=DATA + "sklearn"); shuffled("california", b.data, b.target, [])
def ranked(name, parts, cols):
    from sklearn.datasets import load_svmlight_file
    xs, ys, gs, n = [], [], [], 0
    for k, f in enumerate(parts):
        x, y, q = load_svmlight_file(f, n_features=cols, query_id=True, dtype="f4"); xs.append(x.toarray()); ys.append(y)
        cut = np.flatnonzero(np.diff(q)) + 1; gs.append(np.diff(np.concatenate([[0], cut, [len(q)]])))
        if k == 0: n = len(y)
    save(name, np.concatenate(xs), np.concatenate(ys), [], n, group=np.concatenate(gs), group_train=len(gs[0]))
def mslr():
    # MSLR-WEB10K, fold 1, as repackaged by CatBoost: target, query, 136 features.
    with tarfile.open(get("msrank.tar.gz", "https://storage.mds.yandex.net/get-devtools-opensource/233854/msrank.tar.gz")) as t:
        parts = [np.concatenate([d.values.astype("f4") for d in pd.read_csv(t.extractfile(next(m for m in t.getmembers() if m.isfile() and m.name.endswith(f))), sep="\t", header=None, chunksize=100000)]) for f in ("train.tsv", "test.tsv")]
    sizes = lambda q: np.diff(np.concatenate([[0], np.flatnonzero(np.diff(q)) + 1, [len(q)]]))
    g = [sizes(p[:, 1]) for p in parts]
    save("mslr", np.concatenate([p[:, 2:] for p in parts]), np.concatenate([p[:, 0] for p in parts]), [], len(parts[0]), group=np.concatenate(g), group_train=len(g[0]))
def mq2008():
    z = zipfile.ZipFile(get("MQ2008.zip", "https://s3-us-west-2.amazonaws.com/xgboost-examples/MQ2008.zip"))
    ranked("mq2008", [io.BytesIO(z.read("MQ2008/Fold1/" + f)) for f in ("train.txt", "test.txt")], 46)
def epsilon():
    # The 100,000 rows of LIBSVM's test file stand for the whole set, which does not fit the memory limit.
    x, y = np.empty((100000, 2000), "f4"), np.empty(100000, "f4"); i = 0
    with bz2.open(get("epsilon_normalized.t.bz2", "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/epsilon_normalized.t.bz2"), "rt") as f:
        for l in f:
            v = l.split(); y[i] = float(v[0]) > 0; x[i] = [float(e.split(":")[1]) for e in v[1:]] if len(v) == 2001 else 0
            if len(v) != 2001: x[i, [int(e.split(":")[0]) - 1 for e in v[1:]]] = [float(e.split(":")[1]) for e in v[1:]]
            i += 1
    assert i == 100000; save("epsilon", x, y, [], 80000)
def higgs():
    # Written through maps, so that the whole set never sits in memory. The full set is used from these two files.
    x = np.lib.format.open_memmap(DATA + "higgs.x.npy", "w+", "f4", (11000000, 28)); y = np.lib.format.open_memmap(DATA + "higgs.y.npy", "w+", "f4", (11000000,)); at = 0
    for d in pd.read_csv(DATA + "higgs/HIGGS.csv.gz", header=None, dtype="f4", chunksize=500000): x[at:at + len(d)] = d.values[:, 1:]; y[at:at + len(d)] = d.values[:, 0]; at += len(d)
    assert at == 11000000
    save("higgs1m", np.concatenate([x[:1000000], x[-500000:]]), np.concatenate([y[:1000000], y[-500000:]]), [], 1000000)

ALL = dict(adult=adult, covertype=covertype, letters=letters, abalone=abalone, california=california,
    amazon=lambda: openml("amazon", 4135, "1", True), kick=lambda: openml("kick", 41162, "1"),
    appetency=lambda: openml("appetency", 1111, "1"), churn=lambda: openml("churn", 1112, "1"), upselling=lambda: openml("upselling", 1114, "1"), higgs=higgs, mslr=mslr, mq2008=mq2008, epsilon=epsilon)
if __name__ == "__main__":
    bad = []
    for n in sys.argv[1:] or ALL:
        try: ALL[n]()
        except Exception as e: bad.append(n); print("FAILED", n, repr(e)[:300], flush=True)
    sys.exit(bool(bad))
