"""Prediction speed by batch size, number of trees, tree shape, features and missing values. `predict.py models DIR` trains the models (XGBoost's
trees, which orge loads too, and LightGBM's own with the same settings); `predict.py run DIR --orge TAG=LIBRARY.so ... ` times them with bench/predict.c.
One thread means one CPU, for all of them. The libraries take turns. Everything is synthetic: 100000 training rows, a tenth of the features matters."""
import argparse, json, os, subprocess, sys, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SHAPES = dict(depth6=(dict(max_depth=6), dict(max_depth=6, num_leaves=64)), leaves255=(dict(max_depth=0, max_leaves=255, grow_policy="lossguide"), dict(num_leaves=255)),
    leaves1023=(dict(max_depth=0, max_leaves=1023, grow_policy="lossguide"), dict(num_leaves=1023)), leaves4095=(dict(max_depth=0, max_leaves=4095, grow_policy="lossguide"), dict(num_leaves=4095)))
TREES, SIZES = [10, 100, 500, 1000], "1,2,4,8,16,32,64,256,4096,100000"
def data(w, missing, n, seed):
    r = np.random.default_rng(seed); x = r.normal(size=(n, w)).astype("f4"); k = max(w // 10, 8); q = np.random.default_rng(5); y = np.zeros(n)
    for j in range(k): y += q.normal() * x[:, j] + q.normal() * np.sin(3 * x[:, j]) * (x[:, (j + 1) % k] > q.normal())
    y = (y + r.normal(size=n) * y.std() * .5).astype("f4")
    if missing: x[r.random(x.shape, "f4") < .1] = np.nan
    return x, y
def models(d, threads):
    import xgboost as xgb, lightgbm as lgb
    os.makedirs(d, exist_ok=True)
    for w in (28, 380):
        for missing in (0, 1):
            x, y = data(w, missing, 100000, 1); np.save(f"{d}/f{w}m{missing}.npy", data(w, missing, 131072, 2)[0])
            for shape, (px, pl) in SHAPES.items():
                if os.path.exists(f"{d}/f{w}m{missing}-{shape}-1000.txt"): continue
                m = xgb.train(dict(px, eta=.05, max_bin=255, nthread=threads, min_child_weight=5), xgb.QuantileDMatrix(x, y, max_bin=255, nthread=threads), 1000)
                l = lgb.train(dict(pl, learning_rate=.05, max_bin=255, num_threads=threads, verbosity=-1, min_data_in_leaf=5, objective="regression"), lgb.Dataset(x, y), 1000)
                for t in TREES: m[:t].save_model(f"{d}/f{w}m{missing}-{shape}-{t}.ubj"); l.save_model(f"{d}/f{w}m{missing}-{shape}-{t}.txt", num_iteration=t)
                print(w, missing, shape, flush=True)
    chains(d)
def chains(d, levels=100):
    """The worst case for walks that always go to the deepest leaf: each split sends half of the rows to a leaf, so a row needs 2 steps on average and
    the tree has 100 levels. Made by hand in XGBoost's format; LightGBM has no such file."""
    import xgboost as xgb
    r = np.random.default_rng(9); x = r.normal(size=(100, 28)).astype("f4"); m = xgb.train(dict(max_depth=1), xgb.DMatrix(x, x[:, 0]), 1)
    j = json.loads(m.save_raw("json")); model = j["learner"]["gradient_booster"]["model"]; one = model["trees"][0]; n = 2 * levels + 1
    for t in TREES:
        trees = []
        for k in range(t):
            q = json.loads(json.dumps(one)); inner = lambda i: i % 2 == 0 and i < 2 * levels
            q.update(id=k, left_children=[i + 1 if inner(i) else -1 for i in range(n)], right_children=[i + 2 if inner(i) else -1 for i in range(n)], parents=[2147483647] + [(i - 1) // 2 * 2 for i in range(1, n)],
                split_indices=[int(r.integers(28)) if inner(i) else 0 for i in range(n)], split_conditions=[float(np.float32(r.normal() * .1)) if inner(i) else float(np.float32(r.normal() * .05)) for i in range(n)],
                default_left=[0] * n, split_type=[0] * n, base_weights=[0.0] * n, loss_changes=[1.0 if inner(i) else 0.0 for i in range(n)], sum_hessian=[1.0] * n, tree_param=dict(q["tree_param"], num_nodes=str(n), num_deleted="0"))
            trees.append(q)
        model.update(trees=trees, tree_info=[0] * t, iteration_indptr=list(range(t + 1)), gbtree_model_param=dict(num_parallel_tree="1", num_trees=str(t)), cats=model.get("cats", {}))
        b = xgb.Booster(); b.load_model(bytearray(json.dumps(j).encode())); b.save_model(f"{d}/f28m0-chain-{t}.ubj")
def main():
    a = argparse.ArgumentParser(); a.add_argument("what"); a.add_argument("dir"); a.add_argument("--orge", action="append", default=[]); a.add_argument("--threads", type=int, default=1); a.add_argument("--sizes", default=SIZES); a.add_argument("--trees", default="")
    a.add_argument("--only", default=""); a.add_argument("--libs", default="xgboost,lightgbm"); a.add_argument("--turns", type=int, default=3); a.add_argument("--seconds", default="0.3"); a.add_argument("--out", default=HERE + "/prof-predict.jsonl"); o = a.parse_args()
    if o.what == "models": return models(o.dir, o.threads)
    if o.what == "chains": return chains(o.dir)
    site = os.path.dirname(os.path.dirname(__import__("numpy").__file__)); libs = [(t.split("=")[0], "orge", os.path.abspath(t.split("=")[1])) for t in o.orge]
    libs += [(l, l, dict(xgboost=site + "/xgboost/lib/libxgboost.so", lightgbm=site + "/lightgbm/lib/lib_lightgbm.so")[l]) for l in o.libs.split(",") if l]
    out = open(o.out, "a")
    for f in sorted(x for x in os.listdir(o.dir) if x.endswith(".ubj")):
        name, shape, trees = f[:-4].split("-")
        if o.only not in f or (o.trees and trees not in o.trees.split(",")): continue
        got = {}
        for turn in range(o.turns):
            for tag, lib, so in libs[turn % len(libs):] + libs[:turn % len(libs)]:
                if lib == "lightgbm" and not os.path.exists(f"{o.dir}/{f[:-4]}.txt"): continue
                if subprocess.run(["pgrep", "-f", "SteamLaunch AppI[d]"], capture_output=True).returncode == 0: sys.exit("a game is running; stopped")
                m = f"{o.dir}/{f}" if lib != "lightgbm" else f"{o.dir}/{f[:-4]}.txt"
                t = subprocess.run((["taskset", "-c", "2"] if o.threads == 1 else []) + [ROOT + "/.build/bench-predict", lib, so, m, f"{o.dir}/{name}.npy", o.sizes, str(o.threads), o.seconds], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS=str(o.threads)))
                if t.returncode: sys.exit(tag + t.stderr)
                for l in t.stdout.splitlines(): w = l.split(); got.setdefault(tag, {}).setdefault(w[0], []).append([float(w[2]), float(w[3]), w[4]])
        # Any batch size must give the same predictions, and orge and XGBoost share their trees.
        for tag, g in got.items():
            s = {v[2] for x in g.values() for v in x}
            if len(s) > 1: print("DIFFERENT SUMS", tag, f, s)
        r = dict(model=f[:-4], threads=o.threads, at=time.strftime("%F %T"), us={t: {n: float(np.median([v[0] for v in x])) for n, x in g.items()} for t, g in got.items()}, p99={t: {n: float(np.median([v[1] for v in x])) for n, x in g.items()} for t, g in got.items()})
        out.write(json.dumps(r) + "\n"); out.flush()
        for t, g in r["us"].items(): print(f"{f[:-4]:24s} {t:9s}", " ".join(f"{n}:{v:.2f}" for n, v in g.items()), flush=True)
main()
