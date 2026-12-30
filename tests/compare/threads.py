"""The number of threads must not change a model: trains with 1 to 16 threads and compares the files byte by byte. Data: .data (bench/fetch.py)."""
import hashlib, os, subprocess, sys, tempfile, numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); B = sys.argv[1] if len(sys.argv) > 1 else R + "/.build/orge"
SYM = "objective=binary:logistic grow_policy=symmetric learning_rate=0.05 depth=6 "; ok = bad = 0
CASES = [("adult", SYM + "rounds=250"), ("kick", SYM + "rounds=60"), ("amazon", SYM + "rounds=250"), ("appetency", SYM + "rounds=25"), ("churn", SYM + "rounds=25"), ("upselling", SYM + "rounds=25"),
    ("adult", SYM + "rounds=60 boosting_type=Ordered"), ("kick", SYM + "rounds=60 bootstrap_type=Bayesian rsm=0.6"), ("adult", "objective=binary:logistic cat_encoding=ctr rounds=60"),
    ("covertype", "objective=multi:softprob num_class=7 max_depth=6 rounds=8"), ("higgs1m", "objective=binary:logistic max_depth=8 rounds=15"),
    ("higgs1m", "objective=binary:logistic grow_policy=lossguide max_leaves=255 max_depth=0 min_child_weight=100 rounds=15"),
    ("higgs1m", "objective=binary:logistic grow_policy=lossguide max_leaves=100 max_depth=0 subsample=0.7 colsample_bytree=0.5 colsample_bynode=0.7 rounds=15"),
    ("higgs1m", "objective=binary:logistic grow_policy=lossguide max_leaves=100 max_depth=0 colsample_bytree=0.3 rounds=15"),
    ("covertype", "objective=multi:softprob num_class=7 grow_policy=lossguide max_leaves=60 max_depth=0 colsample_bytree=0.5 rounds=5"),
    ("california", "objective=reg:squarederror max_depth=6 rounds=100"), ("letters", "objective=multi:softprob num_class=26 max_depth=6 rounds=20")]
with tempfile.TemporaryDirectory(dir=R + "/.data", prefix="run-") as t:
    for name, args in CASES:
        z = np.load(f"{R}/.data/{name}.npz"); n = int(z["n_train"]); x = z["x"][:n]; cats = set(int(c) for c in z["cats"]) if "cats" in z else set()
        np.save(t + "/x.npy", np.ascontiguousarray(x, "f4")); np.save(t + "/y.npy", z["y"][:n].astype("f4")); seen = {}
        types = ["feature_types=" + ",".join("c" if i in cats else "q" for i in range(x.shape[1]))] if cats else []
        for k in (1, 2, 3, 7, 16):
            r = subprocess.run([B, "train", f"data={t}/x.npy", f"label={t}/y.npy", f"model_out={t}/m.orge", f"nthread={k}", "verbose_eval=0"] + types + args.split(), capture_output=True, text=True)
            seen[k] = hashlib.md5(open(t + "/m.orge", "rb").read()).hexdigest() if r.returncode == 0 else "failed: " + r.stderr[-200:]
        good = len(set(seen.values())) == 1 and "failed" not in seen[1]; ok += good; bad += not good
        print("OK " if good else "BAD", name, args, "" if good else seen, flush=True)
print("ok", ok, "bad", bad); sys.exit(bad > 0)
