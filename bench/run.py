"""Runs the comparison: `run.py --data amazon,adult --libs orge-ctr,catboost --setting matched --seeds 5 --threads 16`.
Every run is a process of its own; libraries take turns. Results are appended to bench/results.jsonl. Metrics come from scikit-learn and
the saved predictions. Pass --timing only on an idle machine: other runs are marked, and their times are not used."""
import argparse, json, os, subprocess, sys, tempfile, time, resource, platform, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import settings as S
from sklearn import metrics as M

def prepare(name, tmp, valid=False):
    """Writes the arrays that all libraries read. With `valid`, the last fifth of the training rows stands in for the test set."""
    if name in S.SYNTHETIC:
        # Numbers of which a tenth matters; the label is a noisy sum of steps.
        n, m, cols = S.SYNTHETIC[name]; r = np.random.default_rng(7); x = r.random((n + m, cols), "f4"); w = r.normal(size=cols // 10); t = np.zeros(n + m)
        for j in range(cols // 10): t += w[j] * (x[:, j] > r.random())
        z = dict(x=x, y=(t + r.normal(size=n + m) * t.std() > t.mean()).astype("f4"), n_train=n, cats=[])
    elif name == "higgs": z = dict(x=np.load(ROOT + "/.data/higgs.x.npy", mmap_mode="r"), y=np.load(ROOT + "/.data/higgs.y.npy", mmap_mode="r"), n_train=10500000, cats=[])
    else: z = np.load(f"{ROOT}/.data/{name}.npz")
    x, y, n = z["x"], z["y"], int(z["n_train"]); end = len(y)
    rank = "group" in z; d = f"{tmp}/{name}{'-valid' if valid else ''}/"; os.makedirs(d, exist_ok=True); g = gt = None
    if rank: g, gt = z["group"][:int(z["group_train"])], z["group"][int(z["group_train"]):]
    if valid:
        end = n
        if rank: k = len(g) - len(g) // 5; g, gt = g[:k], g[k:]; n = int(g.sum())
        else: n -= n // 5
    for f, a in (("x", x[:n]), ("y", y[:n]), ("xt", x[n:end])): np.save(d + f + ".npy", np.ascontiguousarray(a, "f4"))
    if rank: np.save(d + "group.npy", g.astype("f4"))
    cats = [int(c) for c in z["cats"]]; json.dump(dict(cats=cats, rank=rank), open(d + "meta.json", "w"))
    return d, y[n:end], gt, cats, x.shape[1]

def ndcg10(y, p, groups):
    out, at = [], 0
    for g in groups:
        a, b = y[at:at + g], p[at:at + g]; at += g
        if a.max() > 0: out.append(M.ndcg_score([2 ** a - 1], [b], k=10) if g > 1 else 1.)
    return float(np.mean(out))

def score(task, y, p, groups):
    if task == "binary": return dict(auc=M.roc_auc_score(y, p), logloss=M.log_loss(y, np.clip(p.astype("f8"), 1e-15, 1 - 1e-15)))
    if task == "multi": q = p.reshape(len(y), -1).astype("f8"); return dict(auc_ovr=M.roc_auc_score(y, q / q.sum(1, keepdims=True), multi_class="ovr", average="macro"), logloss=M.log_loss(y, q / q.sum(1, keepdims=True)), error=float(np.mean(q.argmax(1) != y)))
    if task == "regression": return dict(rmse=float(np.sqrt(M.mean_squared_error(y, p))))
    return dict(ndcg10=ndcg10(y, p, groups))

def one(lib, name, d, cats, cols, setting, seed, threads, extra={}, keep=None):
    """One training and prediction. `orge@TAG` and `orge-ctr@TAG` run the build .versions/orge-TAG."""
    lib, _, tag = lib.partition("@")
    rounds, P = S.params(lib if lib not in ("orge-ctr", "orge-hist") else ("orge" if lib == "orge-hist" else lib), name, setting, seed, threads)
    P.update({k: v for k, v in extra.items() if k != "rounds"}); rounds = extra.get("rounds", rounds); out = d + "p.npy"
    if lib.startswith("orge"):
        if lib == "orge-hist" and cats: P["cat_encoding"] = "ctr"
        B = f"{ROOT}/.versions/orge-{tag}" if tag else f"{ROOT}/.build/orge-release"; types = ["feature_types=" + ",".join("c" if i in cats else "q" for i in range(cols))] if cats else []
        a = [B, "train", f"data={d}x.npy", f"label={d}y.npy", f"rounds={rounds}", f"model_out={d}m.orge", "timing=1", "verbose_eval=0"] + types + [f"{k}={v}" for k, v in P.items()]
        if os.path.exists(d + "group.npy"): a.append(f"group={d}group.npy")
        p = subprocess.Popen(a, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True); so, se = p.stdout.read(), p.stderr.read(); _, code, ru = os.wait4(p.pid, 0); p.returncode = code
        if code: raise RuntimeError(se[-400:])
        build = subprocess.run(["sha256sum", B], capture_output=True, text=True).stdout[:8]
        w = [l for l in so.splitlines() if l.startswith("load ")][-1].split()
        t = subprocess.run([B, "predict", f"model={d}m.orge", f"data={d}xt.npy", f"out={out}", "timing=1", "repeat=6", f"nthread={threads}"] + types, capture_output=True, text=True)
        if t.returncode: raise RuntimeError(t.stderr[-400:])
        r = dict(build=build, prepare=float(w[3]), train=float(w[5]), predict=float(t.stdout.split("predict ")[1].split()[0]), predict_again=float(t.stdout.split("again ")[1].split()[0]), mem_base_kb=int(w[7]), mem_peak_kb=int(w[9]))
    else:
        job = dict(lib=lib, params=P, rounds=rounds, dir=d, out=out, keep=keep)
        t = subprocess.run([sys.executable, HERE + "/worker.py", json.dumps(job)], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
        if t.returncode: raise RuntimeError(t.stderr[-400:])
        r = json.loads(t.stdout.splitlines()[-1])
    return dict(r, params=P, rounds=rounds), np.load(out)

def environment():
    """What a timing depends on besides the code."""
    import importlib.metadata as im
    def read(p):
        try: return open(p).read().strip()
        except OSError: return "?"
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    return dict(cpu=cpu, governor=read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"), kernel=platform.release(), python=platform.python_version(),
        versions={n: im.version(p) for n, p in (("xgboost", "xgboost-cpu"), ("lightgbm", "lightgbm"), ("catboost", "catboost"), ("scikit-learn", "scikit-learn"))},
        orge=subprocess.run(["sha256sum", f"{ROOT}/.build/orge-release"], capture_output=True, text=True).stdout[:12])

BEST = dict(binary=("auc", 1), multi=("logloss", -1), regression=("rmse", -1), rank=("ndcg10", 1))

def tune(lib, name, tmp, threads):
    """The best of the random trials on the validation split; saved, so that a rerun uses the same parameters."""
    file = HERE + "/tuned.json"; done = json.load(open(file)) if os.path.exists(file) else {}; key = f"{name}/{lib}"
    if key in done: return done[key]["params"]
    d, y, g, cats, cols = prepare(name, tmp, valid=True); r = np.random.default_rng(12345); m, sign = BEST[S.TASK[name]]; best, tried = None, []
    for _ in range(S.TRIALS):
        x = S.sample(lib, name, r); _, p = one(lib, name, d, cats, cols, "defaults", 0, threads, x); v = score(S.TASK[name], y, p, g)[m]; tried.append(v)
        if best is None or sign * v > sign * best[0]: best = (v, x)
    done = json.load(open(file)) if os.path.exists(file) else {}; done[key] = dict(params=best[1], valid=best[0], trials=tried); json.dump(done, open(file, "w"), indent=1)
    return best[1]

def game():
    """Whether a Steam game runs, which would distort the times."""
    return subprocess.run(["pgrep", "-f", "SteamLaunch AppId=[0-9]"], capture_output=True).returncode == 0

def busy(seconds=1):
    """The share of processor time in use, by anything."""
    def read(): return [int(v) for v in open("/proc/stat").readline().split()[1:]]
    a = read(); time.sleep(seconds); d = [y - x for x, y in zip(a, read())]; return 1 - (d[3] + d[4]) / sum(d)

def settle():
    """Waits up to a minute for other work to end; the share that is still busy goes into the record."""
    for _ in range(60):
        b = busy()
        if b < .06: break
    return round(b, 3)

def main():
    a = argparse.ArgumentParser(); a.add_argument("--data", required=True); a.add_argument("--libs", required=True); a.add_argument("--setting", default="matched", choices=["matched", "defaults", "tuned"])
    a.add_argument("--seeds", type=int, default=5); a.add_argument("--threads", type=int, default=16); a.add_argument("--timing", action="store_true"); a.add_argument("--fixed-auc", action="store_true")
    a.add_argument("--with", dest="more", default="", help="KEY=VALUE,... on top of the setting, for runs outside the protocol; they are recorded under another setting name")
    a.add_argument("--out", default=HERE + "/results.jsonl"); o = a.parse_args(); libs = o.libs.split(",")
    if o.timing and busy() > .12: sys.exit("the machine is not idle; times would not be valid")
    env = environment()
    def quiet():
        if o.timing and game(): sys.exit("a game is running; the last run is not recorded")
    quiet()
    idle = None
    def record(r, name, lib, y, p, g, **more):
        quiet()
        r.update(score(S.TASK[name], y, p, g), busy_before=idle, lib=lib, data=name, setting=o.setting + ("+" + o.more if o.more else ""), threads=o.threads, timing=o.timing, load=os.getloadavg()[0], at=time.strftime("%F %T"), env=env, **more)
        with open(o.out, "a") as f: f.write(json.dumps(r) + "\n")
        return r
    with tempfile.TemporaryDirectory(dir=ROOT + "/.data", prefix="run-") as tmp:
        for name in o.data.split(","):
            extra = {l: tune(l, name, tmp, o.threads) for l in libs} if o.setting == "tuned" else {l: dict(x.split("=") for x in o.more.split(",") if x) for l in libs}
            d, yt, gt, cats, cols = prepare(name, tmp); sums = {}
            if o.fixed_auc:
                for rounds in S.ROUND_STEPS:
                    for lib in libs:
                        idle = settle() if o.timing else None; r, p = one(lib, name, d, cats, cols, o.setting, 0, o.threads, dict(rounds=rounds)); record(r, name, lib, yt, p, gt, seed=0, kind="fixed-auc")
                        print(name, lib, rounds, "auc %.5f train %.2fs" % (r["auc"], r["train"]), flush=True)
                continue
            # With --timing: one run of each library that does not count, then the libraries take turns, each time in another order.
            for seed in range(-1 if o.timing else 0, o.seeds):
                for lib in libs[seed % len(libs):] + libs[:seed % len(libs)]:
                    idle = settle() if o.timing else None
                    try: r, p = one(lib, name, d, cats, cols, o.setting, max(seed, 0), o.threads, extra[lib])
                    except RuntimeError as e: print(name, lib, "FAILED", e, flush=True); continue
                    if seed >= 0: sums.setdefault(lib, []).append(record(r, name, lib, yt, p, gt, seed=seed, kind="run"))
            for lib, rs in sums.items():
                print(f"{name:11s} {lib:10s}", " ".join(f"{k} {np.mean([r[k] for r in rs]):.5f}±{np.std([r[k] for r in rs]):.5f}" for k in ("auc", "auc_ovr", "logloss", "error", "rmse", "ndcg10") if k in rs[0]),
                      " total %.2fs" % np.median([r["prepare"] + r["train"] for r in rs]), "" if o.timing else "(timing not valid)", flush=True)
if __name__ == "__main__": main()
