"""Loss-guided growth on many integer features with soft labels: 2 million rows, 382 features, 255 leaves, half the columns per tree.
wide.py DIR --orge TAG,... [--rounds 100] [--threads 14] [--turns 1] times orge and the others in turns, with the peak memory of each. DIR holds train.npy, train_y.npy, valid.npy, valid_y.npy."""
import argparse, json, os, subprocess, sys, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if len(sys.argv) > 1 and sys.argv[1] == "--one":
    lib, d, rounds, threads = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    x, y, xv, yv = (np.load(f"{d}/{f}.npy") for f in ("train", "train_y", "valid", "valid_y")); x, xv = x.astype("f4"), xv.astype("f4"); base = int(open("/proc/self/statm").read().split()[1]) * 4096
    if lib == "xgboost":
        import xgboost as xgb
        t = time.time(); m = xgb.QuantileDMatrix(x, y, max_bin=127, nthread=threads); t1 = time.time()
        b = xgb.train(dict(objective="binary:logistic", tree_method="hist", grow_policy="lossguide", max_leaves=255, max_depth=0, eta=.1, min_child_weight=10, reg_lambda=1, colsample_bytree=.5, max_bin=127, nthread=threads, seed=1), m, rounds); t2 = time.time(); p = b.predict(xgb.DMatrix(xv))
    else:
        import lightgbm as lgb
        q = dict(objective="cross_entropy", num_leaves=255, max_depth=-1, learning_rate=.1, min_sum_hessian_in_leaf=10, min_data_in_leaf=0, lambda_l2=1, feature_fraction=.5, max_bin=127, num_threads=threads, verbose=-1, seed=1)
        t = time.time(); m = lgb.Dataset(x, y, params=q).construct(); t1 = time.time(); b = lgb.train(q, m, rounds); t2 = time.time(); p = b.predict(xv)
    peak = int([l for l in open("/proc/self/status") if l.startswith("VmHWM")][0].split()[1]) * 1024; p = np.clip(p, 1e-7, 1 - 1e-7)
    print(json.dumps(dict(prepare=t1 - t, train=t2 - t1, base_gb=base / 1e9, peak_gb=peak / 1e9, logloss=float(-np.mean(yv * np.log(p) + (1 - yv) * np.log(1 - p)))))); sys.exit()
import run
a = argparse.ArgumentParser(); a.add_argument("dir"); a.add_argument("--orge", required=True); a.add_argument("--rounds", type=int, default=100); a.add_argument("--threads", type=int, default=14); a.add_argument("--turns", type=int, default=1); a.add_argument("--cpus"); a.add_argument("--others", type=int, default=1); a.add_argument("--out", default=HERE + "/wide.jsonl"); o = a.parse_args()
P = f"objective=binary:logistic eval_metric=logloss tree_method=hist grow_policy=lossguide max_leaves=255 max_depth=0 eta=0.1 min_child_weight=10 reg_lambda=1 colsample_bytree=0.5 max_bin=127 nthread={o.threads} seed=1 verbose_eval=0 timing=1 rounds={o.rounds}".split()
who = ["orge@" + t for t in o.orge.split(",")] + ["xgboost", "lightgbm"] * bool(o.others); pin = ["taskset", "-c", o.cpus] if o.cpus else []; got = {}
for turn in range(o.turns):
    for w in who if turn % 2 == 0 else who[::-1]:
        if run.game(): sys.exit("a game is running")
        run.settle()
        if w.startswith("orge"):
            m = f"/tmp/orge-wide-{w[5:]}.orge"; B = f"{ROOT}/.versions/orge-{w[5:]}"
            t = subprocess.run(pin + [B, "train", f"data={o.dir}/train.npy", f"label={o.dir}/train_y.npy", f"model_out={m}"] + P, capture_output=True, text=True); assert t.returncode == 0, t.stderr[-300:]
            z = [l for l in t.stdout.splitlines() if l.startswith("load ")][-1].split(); r = dict(prepare=float(z[3]), train=float(z[5]), base_gb=int(z[7]) * 1024 / 1e9, peak_gb=int(z[9]) * 1024 / 1e9)
            e = subprocess.run([B, "predict", f"model={m}", f"data={o.dir}/valid.npy", "out=/tmp/orge-wide.npy"], capture_output=True, text=True); assert e.returncode == 0, e.stderr[-300:]
            p = np.clip(np.load("/tmp/orge-wide.npy").ravel(), 1e-7, 1 - 1e-7); y = np.load(o.dir + "/valid_y.npy"); r["logloss"] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        else:
            t = subprocess.run(pin + [sys.executable, os.path.abspath(__file__), "--one", w, o.dir, str(o.rounds), str(o.threads)], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS=str(o.threads))); assert t.returncode == 0, t.stderr[-300:]
            r = json.loads(t.stdout.splitlines()[-1])
        got.setdefault(w, []).append(r); open(o.out, "a").write(json.dumps(dict(lib=w, rounds=o.rounds, threads=o.threads, cpus=o.cpus, at=time.strftime("%F %T"), **r)) + "\n")
        print(f"{w:16s} prepare {r['prepare']:6.2f} train {r['train']:7.2f} memory before {r['base_gb']:.2f} peak {r['peak_gb']:.2f} GB logloss {r['logloss']:.5f}", flush=True)
