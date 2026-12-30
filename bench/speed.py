"""The speed check: is a new build as fast as an old one? python bench/speed.py OLD NEW [--turns 5] [--threads 16] [--cpus 0-5] [--only TEXT] [--options]
OLD and NEW are directories with `orge` and `liborge.so` (.versions/reference and .build). Both run in turns, and the fastest runs are compared,
because a disturbance only ever makes a run slower. A result is marked when it is off by more than the usual spread, which `--spread` measures by
running one build against itself (bench/speed-spread.json). Without a measurement it is 3 % with 1 thread, 5 % with --cpus and otherwise 10 %.
`--options` adds a short case for most options. Needs an idle machine and about 20 minutes; holds .data/lock alone during each case. Training counts preparation and training. Prediction goes
through the C interface (bench/predict.c). For depth-wise growth with several threads trust covertype and sparse: higgs1m max_depth=8 is noisy."""
import argparse, fcntl, json, os, re, subprocess, sys, tempfile, time, numpy as np
import run
ROOT, HERE = run.ROOT, run.HERE; C = "objective=binary:logistic grow_policy=symmetric learning_rate=0.05 depth=6 rounds="; G = "objective=binary:logistic eta=0.1 max_bin=255 min_child_weight=100 "
TRAIN = [("adult", 16, C + "300"), ("kick", 16, C + "200"), ("churn", 16, C + "40"), ("covertype", 16, "objective=multi:softprob num_class=7 max_depth=6 max_bin=255 rounds=60"),
    ("higgs1m", 16, G + "grow_policy=lossguide max_leaves=255 max_depth=0 rounds=60"), ("higgs1m", 16, G + "grow_policy=lossguide max_leaves=255 max_depth=0 colsample_bytree=0.5 rounds=60"), ("higgs1m", 16, G + "max_depth=8 rounds=200"),
    ("california", 16, "objective=reg:squarederror max_depth=6 rounds=1000"), ("adult", 1, C + "200"), ("covertype", 1, "objective=multi:softprob num_class=7 max_depth=6 max_bin=255 rounds=15"), ("higgs1m", 1, G + "grow_policy=lossguide max_leaves=255 max_depth=0 rounds=20"), ("higgs1m", 1, G + "max_depth=8 rounds=20"),
    ("sparse", 16, G + "max_depth=8 rounds=100"), ("sparse", 1, G + "max_depth=8 rounds=20"), ("sparse", 16, G + "max_depth=8 rounds=100 cache=TMP/bins"), ("higgs1m", 16, G + "max_depth=8 rounds=100 cache=TMP/bins"),
    ("covertype", 16, "objective=multi:softprob num_class=7 multi_strategy=multi_output_tree max_depth=6 max_bin=255 rounds=60"), ("covertype", 1, "objective=multi:softprob num_class=7 multi_strategy=multi_output_tree max_depth=6 max_bin=255 rounds=10"),
    ("amazon", 16, "objective=binary:logistic max_depth=6 rounds=300"), ("amazon", 1, "objective=binary:logistic max_depth=6 rounds=300"), ("appetency", 16, "objective=binary:logistic max_depth=6 rounds=300"), ("appetency", 1, "objective=binary:logistic max_depth=6 rounds=50")]
# With --options: one short case for every option that has code of its own on the way. DIR is the directory of the data.
B = "objective=binary:logistic max_depth=6 "; R = "objective=reg:squarederror max_depth=6 "
OPTIONS = [("amazon", 16, B + "max_cat_to_onehot=4 rounds=200"), ("kick", 16, B + "rounds=300"), ("adult", 16, B + "rounds=300"), ("adult", 1, B + "cat_encoding=ctr rounds=100"), ("amazon", 16, B + "max_categories=255 rounds=300"), ("appetency", 16, B + "max_categories=255 rounds=100"),
    ("california", 16, R + "monotone_constraints=(1,0,-1,0,0,0,0,0) rounds=500"), ("california", 16, R + "interaction_constraints=[[0,1,2],[3,4,5,6,7]] rounds=500"), ("california", 16, R + "max_delta_step=1 alpha=0.5 rounds=500"),
    ("california", 16, R + "weight=DIR/w.npy rounds=500"), ("california", 16, R + "subsample=0.7 colsample_bynode=0.6 rounds=500"), ("california", 16, R + "num_parallel_tree=4 rounds=150"),
    ("california", 16, R + "booster=dart rate_drop=0.1 rounds=200"), ("california", 16, R + "tree_method=approx rounds=100"), ("california", 1, R + "tree_method=exact rounds=30"), ("california", 16, "objective=reg:squarederror booster=gblinear rounds=300"),
    ("california", 16, "objective=reg:absoluteerror max_depth=6 rounds=300"), ("california", 16, "objective=reg:squarederror grow_policy=lossguide max_leaves=63 max_depth=0 rounds=500"),
    ("mq2008", 16, "objective=rank:ndcg max_depth=6 group=DIR/group.npy rounds=200"), ("letters", 16, "objective=multi:softprob num_class=26 max_depth=6 rounds=30"),
    ("letters", 16, "objective=multi:softprob num_class=26 multi_strategy=multi_output_tree max_depth=6 rounds=60"), ("letters", 16, "objective=multi:softprob num_class=26 multi_strategy=multi_output_tree grow_policy=lossguide max_leaves=63 max_depth=0 rounds=40"),
    ("adult", 1, C + "50 weight=DIR/w.npy"), ("adult", 1, C + "50 boosting_type=Ordered"), ("adult", 1, C + "50 bootstrap_type=Bayesian rsm=0.6"), ("appetency", 1, C + "3")]
PREDICT = [(m, d, r, t) for m, d in [("f28m0-depth6-100", "f28m0"), ("f28m1-leaves255-100", "f28m1"), ("f380m0-leaves255-1000", "f380m0"), ("f28m0-leaves4095-100", "f28m0")] for r, t in [(1, 1), (64, 1), (4096, 1), (4096, 16)]] + [("adult-ctr", "adult-ctr", r, t) for r, t in [(1, 1), (64, 1), (4096, 1), (4096, 16)]]

a = argparse.ArgumentParser(); a.add_argument("old"); a.add_argument("new"); a.add_argument("--turns", type=int, default=5); a.add_argument("--threads", type=int, default=16); a.add_argument("--only", default=""); a.add_argument("--cpus", help="run on these processors only, such as 0-5; one-thread cases take the first of them"); a.add_argument("--options", action="store_true"); a.add_argument("--spread", action="store_true"); a.add_argument("--out", default=HERE + "/speed.jsonl"); o = a.parse_args()
pin = lambda n: ["taskset", "-c", o.cpus.split("-")[0].split(",")[0] if n == 1 else o.cpus] if o.cpus else []
F = HERE + "/speed-spread.json"; spread = json.load(open(F)) if os.path.exists(F) else {}; found = {}; slow = 0; busy = 0; sides = dict(old=os.path.abspath(o.old), new=os.path.abspath(o.new))

def sparse(file):
    """200 000 rows with 25 of 500 features each, as LibSVM text."""
    g = np.random.default_rng(1); w = g.normal(size=500)
    with open(file, "w") as f:
        for _ in range(200000):
            c = np.sort(g.choice(500, 25, replace=False)); v = g.normal(size=25).round(3); f.write(f"{int(v @ w[c] + g.normal() > 0)} " + " ".join(f"{a}:{b}" for a, b in zip(c, v)) + "\n")

def both(name, unit, one):
    """`one(directory)` gives (time, memory or None); both sides take turns and swap the order."""
    global slow, busy
    if o.only not in name: return
    if run.game(): sys.exit("a game is running")
    fcntl.flock(lock, fcntl.LOCK_UN); time.sleep(2); fcntl.flock(lock, fcntl.LOCK_EX)  # others get a turn between two cases
    got = dict(old=[], new=[])
    for turn in range(-1, o.turns):
        for s in ("old", "new")[::1 if turn % 2 else -1]:
            b = run.settle()
            if b > .12:
                if not busy: print(f"The machine is busy ({100 * b:.0f} % in use). Each run waits up to a minute for that to end, and the results will not count.", flush=True)
                busy += 1
            v = one(sides[s])
            if turn >= 0: got[s].append(v)
    t = {s: [v[0] for v in got[s]] for s in got}; m = {s: float(min(t[s])) for s in got}; ratio = m["new"] / m["old"]; within = max((max(v) - min(v)) / np.median(v) for v in t.values())
    usual = spread.get(name, .03 if " 1t" in name else .05 if o.cpus else .1); off = ratio > 1 + max(usual, .02); slow += off; note = "SLOWER" if off else "faster" if ratio < 1 - max(usual, .02) else ""
    mem = ""
    if got["old"][0][1]:
        k = [float(np.median([v[1] for v in got[s]])) for s in ("old", "new")]; mem = f"  memory {k[0]:.0f} -> {k[1]:.0f} MB"
        if k[1] > 1.05 * k[0] + 5: mem += " MORE"; slow += 1
    found[name] = max(abs(ratio - 1), abs(1 / ratio - 1)); open(o.out, "a").write(json.dumps(dict(case=name, old=o.old, new=o.new, times=got, ratio=ratio, at=time.strftime("%F %T"))) + "\n")
    print(f"{name:88s} {m['old']:9.3f} -> {m['new']:9.3f} {unit}  ratio {ratio:.3f}  (usual +-{usual:.3f}, single runs {within:.3f}) {note}{mem}", flush=True)

lock = open(ROOT + "/.data/lock", "a")
with tempfile.TemporaryDirectory(dir=ROOT + "/.data", prefix="run-") as tmp:
    ready = {}
    for name, threads, args in TRAIN + (OPTIONS if o.options else []):
        if name == "sparse" and name not in ready: sparse(tmp + "/sparse.txt"); ready[name] = (None, [])
        if name not in ready:
            d, _, _, cats, cols = run.prepare(name, tmp); np.save(d + "w.npy", np.random.default_rng(1).uniform(.5, 2, len(np.load(d + "y.npy"))).astype("f4")); ready[name] = (d, ["feature_types=" + ",".join("c" if i in cats else "q" for i in range(cols))] if cats else [])
        d, types = ready[name]; n = min(threads, o.threads)
        def train(where):
            r = subprocess.run(pin(n) + [where + "/orge", "train", *([f"data={d}x.npy", f"label={d}y.npy"] if d else [f"data={tmp}/sparse.txt"]), "timing=1", "verbose_eval=0", f"nthread={n}", *types, *args.replace("TMP", tmp).replace("DIR/", d or "").split()], capture_output=True, text=True)
            if r.returncode: raise RuntimeError(r.stderr[-300:])
            w = [l for l in r.stdout.splitlines() if l.startswith("load ")][-1].split(); return float(w[3]) + float(w[5]), (int(w[9]) - int(w[7])) / 1024
        if "max_categories" in args and "unknown parameter" in subprocess.run([sides["old"] + "/orge", "train", "data=none", "max_categories=1"], capture_output=True, text=True).stderr: print(f"train {name} {args}: left out, the old build does not have max_categories"); continue
        both(f"train {name} {n}t " + re.sub(r"objective=\S+ |learning_rate=\S+ |eta=\S+ |max_bin=\S+ |min_child_weight=\S+ ", "", args), "s ", train)
    stats = ROOT + "/.data/predict/adult-ctr"
    if o.only in "predict adult-ctr" and not os.path.exists(stats + ".orge"):
        # A model with target statistics, which rows have to be looked up for.
        d, _, _, cats, cols = run.prepare("adult", tmp); np.save(stats + ".npy", np.load(d + "xt.npy")); subprocess.run([sides["old"] + "/orge", "train", f"data={d}x.npy", f"label={d}y.npy", "verbose_eval=0", "feature_types=" + ",".join("c" if i in cats else "q" for i in range(cols)), f"model_out={stats}.orge", *(C + "100").split()], check=True, capture_output=True)
    for model, data, rows, threads in PREDICT:
        n = min(threads, o.threads)
        def predict(where):
            r = subprocess.run(pin(n) + [ROOT + "/.build/bench-predict", "orge", where + "/liborge.so", f"{ROOT}/.data/predict/{model}{'.orge' if model == 'adult-ctr' else '.ubj'}", f"{ROOT}/.data/predict/{data}.npy", str(rows), str(n), "0.5"], capture_output=True, text=True)
            if r.returncode: raise RuntimeError(r.stderr[-300:])
            return float(r.stdout.split()[2]), None
        both(f"predict {model} {rows} rows {n}t", "us", predict)
if o.spread and not busy: json.dump({k: round(v, 4) for k, v in {**spread, **{k: max(v, spread.get(k, 0)) for k, v in found.items()}}.items()}, open(F, "w"), indent=1)
if busy: print(f"NOT VALID: {busy} runs took place on a busy machine")
print("nothing is slower than usual" if not slow else f"{slow} results are worse than the usual spread"); sys.exit(slow > 0 or busy > 0)
