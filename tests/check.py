"""The quick check after a change that should not alter any result: python tests/check.py [--fast] [--keep]
1. builds .build/orge and .build/liborge.so; 2. runs `blood test`; 3. runs tests/compare/*.py against XGBoost and CatBoost;
4. trains and predicts the cases below, with exact gradients unless they say otherwise, and compares the checksums with tests/sums.json. --fast leaves out steps 2 and 3.
--keep writes the checksums instead of comparing them; do that only for a change that is meant to alter results."""
import argparse, hashlib, json, os, re, subprocess, sys, tempfile, time, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PY = sys.executable
CTR = "objective=binary:logistic grow_policy=symmetric learning_rate=0.05 depth=6 "; LOSS = "objective=binary:logistic grow_policy=lossguide max_leaves=255 max_depth=0 "
CASES = [("adult", CTR + "rounds=250"), ("kick", CTR + "rounds=60"), ("amazon", CTR + "rounds=60"), ("churn", CTR + "rounds=15"), ("adult", CTR + "rounds=60 boosting_type=Ordered"),
    ("kick", CTR + "rounds=40 bootstrap_type=Bayesian rsm=0.6"), ("adult", "objective=binary:logistic cat_encoding=ctr rounds=60"), ("amazon", "objective=binary:logistic rounds=40"),
    ("covertype", "objective=multi:softprob num_class=7 max_depth=6 rounds=5"), ("letters", "objective=multi:softprob num_class=26 rounds=10"), ("letters", "objective=multi:softprob num_class=26 multi_strategy=multi_output_tree rounds=5"),
    ("higgs1m", "objective=binary:logistic max_depth=8 rounds=10"), ("higgs1m", LOSS + "min_child_weight=100 rounds=10"), ("higgs1m", LOSS + "colsample_bytree=0.3 rounds=10"),
    ("higgs1m", LOSS + "subsample=0.7 colsample_bytree=0.5 colsample_bynode=0.7 rounds=5"), ("mq2008", "objective=rank:ndcg rounds=40"),
    ("california", "objective=reg:squarederror rounds=100"), ("california", "objective=reg:absoluteerror rounds=30"), ("california", "objective=reg:squarederror tree_method=exact rounds=20"),
    ("california", "objective=reg:squarederror tree_method=approx rounds=20"), ("california", "objective=reg:squarederror booster=dart rate_drop=0.2 rounds=30"), ("california", "objective=reg:squarederror booster=gblinear rounds=30"),
    ("california", "objective=reg:squarederror monotone_constraints=(1,0,0,0,0,0,0,0) rounds=30"), ("abalone", "objective=count:poisson rounds=30"),
    ("higgs1m", "gradient_steps=127 " + LOSS + "rounds=10"), ("covertype", "gradient_steps=127 objective=multi:softprob num_class=7 max_depth=6 rounds=5")]

def run(*a, **k): return subprocess.run(a, capture_output=True, text=True, cwd=R, **k)
def sha(f): return hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]

def main():
    a = argparse.ArgumentParser(); a.add_argument("--fast", action="store_true"); a.add_argument("--keep", action="store_true"); a.add_argument("--binary", help="check this program instead of building one; implies --fast"); a.add_argument("--threads", default="8"); o = a.parse_args(); bad = 0; t0 = time.time()
    def say(name, ok, note=""):
        nonlocal bad; bad += not ok; print("OK  " if ok else "BAD ", name, note, flush=True)
    B = o.binary or R + "/.build/orge"
    if not o.binary:
        for x in (["orge_cli.main", "-o", ".build/orge"], ["orge_c", "--emit", "cdylib", "--emit-header", ".build/orge.h", "-o", ".build/liborge.so"]):
            r = run("blood", "build", x[0], "--release", *x[1:]); say("build " + x[0], r.returncode == 0, "" if r.returncode == 0 else r.stderr[-800:])
        if bad: return 1
    if not (o.fast or o.binary):
        r = run("blood", "test"); say("blood test", r.returncode == 0, (r.stdout.strip() or r.stderr.strip() or f"exit code {r.returncode}").splitlines()[-1])
        for f in ("training", "batches", "binned", "running", "explain", "catboost_exact", "capi", "limit", "files"):
            r = run(PY, f"tests/compare/{f}.py"); last = (r.stdout.strip().splitlines() or [""])[-1]; n = re.search(r"(?:bad|failed)\W+(\d+)", last)
            say(f"tests/compare/{f}.py", r.returncode == 0 and n is not None and n[1] == "0", last + (r.stderr[-300:] if r.returncode else ""))
    S = R + "/tests/sums.json"; old = json.load(open(S)) if os.path.exists(S) else {}; new = {}
    with tempfile.TemporaryDirectory(dir=R + "/.data", prefix="run-") as t:
        for name, args in CASES:
            z = np.load(f"{R}/.data/{name}.npz"); n = int(z["n_train"]); x = z["x"]; cats = set(int(c) for c in z["cats"]) if "cats" in z else set()
            np.save(t + "/x.npy", np.ascontiguousarray(x[:n], "f4")); np.save(t + "/y.npy", z["y"][:n].astype("f4")); np.save(t + "/z.npy", np.ascontiguousarray(x[n:n + 20000], "f4"))
            types = ["feature_types=" + ",".join("c" if i in cats else "q" for i in range(x.shape[1]))] if cats else []; extra = []
            if name == "mq2008": np.save(t + "/g.npy", np.asarray(z["group"][:int(z["group_train"])], "f4")); extra = [f"group={t}/g.npy"]
            r = run(B, "train", f"data={t}/x.npy", f"label={t}/y.npy", f"model_out={t}/m.orge", f"nthread={o.threads}", "verbose_eval=0", "gradient_steps=0", *types, *extra, *args.split())
            if r.returncode == 0: r = run(B, "predict", f"model={t}/m.orge", f"data={t}/z.npy", f"out={t}/p.npy", f"nthread={o.threads}")
            key = name + " " + args
            if r.returncode: say(key, False, (r.stderr or r.stdout)[-300:]); continue
            new[key] = [sha(t + "/m.orge"), sha(t + "/p.npy")]
            if not o.keep: say(key, new[key] == old.get(key), "" if new[key] == old.get(key) else "model " + ("same" if key in old and new[key][0] == old[key][0] else "differs") + ", predictions " + ("same" if key in old and new[key][1] == old[key][1] else "differ"))
    if o.keep and not bad: json.dump(new, open(S, "w"), indent=1); print("wrote", S)
    print(f"{'all good' if not bad else str(bad) + ' BAD'} in {time.time() - t0:.0f} s"); return bad > 0

if __name__ == "__main__": sys.exit(main())
