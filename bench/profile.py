"""Profiling for bench/notes.md, not part of the comparison. `profile.py PART [--orge BINARY] [--inst BINARY] [--out FILE]`.
Parts: phases (time per phase; needs a build with time measurements), scaling, counters (perf stat), spots (perf record), synthetic.
Never runs two things at once, and stops when a game starts."""
import argparse, json, os, subprocess, sys, tempfile, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
import run, settings as S
ROUNDS = dict(covertype=40, higgs1m=60)          # The categorical sets take 300: below 200 the defaults differ.
CATS, NUM = ["kick", "adult", "appetency", "churn", "amazon"], ["covertype", "higgs1m"]
PERF = [ROOT + "/.tools/perf/usr/bin/perf"]; ENV = dict(os.environ, LD_LIBRARY_PATH=ROOT + "/.tools/perf/usr/lib", XDG_CACHE_HOME="/tmp")

def cool():
    """Waits until the machine is nearly idle and not hot. Stops if a game runs."""
    if run.game(): sys.exit("a game is running; stopped")
    for _ in range(60):
        # The load average falls too slowly after a run, so look at how busy the processors are right now.
        a = [int(v) for v in open("/proc/stat").readline().split()[1:]]; time.sleep(1); b = [int(v) for v in open("/proc/stat").readline().split()[1:]]
        d = [y - x for x, y in zip(a, b)]
        if 1 - (d[3] + d[4]) / sum(d) < .12 and heat() < 65: return
        time.sleep(1)
    print("still busy", flush=True)

def heat():
    t = [int(open(f"/sys/class/thermal/thermal_zone{i}/temp").read()) for i in range(16) if os.path.exists(f"/sys/class/thermal/thermal_zone{i}/type") and open(f"/sys/class/thermal/thermal_zone{i}/type").read().startswith("x86_pkg")]
    return t[0] / 1000 if t else 0

def command(lib, name, d, cats, cols, threads, rounds, binary):
    """The command for one training, and the text it prints is parsed by `times`."""
    own = name if name in S.TASK else "adult"; _, P = S.params(lib, own, "matched", 0, threads)
    if lib.startswith("orge"):
        a = [binary, "train", f"data={d}x.npy", f"label={d}y.npy", f"rounds={rounds}", "timing=1", "verbose_eval=0"] + ["feature_types=" + ",".join("c" if i in cats else "q" for i in range(cols))] * bool(cats)
        return a + [f"{k}={v}" for k, v in P.items()]
    return [sys.executable, HERE + "/worker.py", json.dumps(dict(lib=lib, params=P, rounds=rounds, dir=d, out=d + "p.npy"))]

def times(text):
    l = [x for x in text.splitlines() if x.startswith("load ") or x.startswith('{"prepare')][-1]
    if l[0] == "{": r = json.loads(l); return r["prepare"], r["train"]
    w = l.split(); return float(w[3]), float(w[5])

def sh(a, threads, **more):
    cool(); u0 = os.times(); t = subprocess.run(a, capture_output=True, text=True, env=dict(ENV, OMP_NUM_THREADS=str(threads)), **more); u1 = os.times()
    if t.returncode: raise RuntimeError(t.stderr[-600:])
    return t, dict(user=round(u1.children_user - u0.children_user, 2), sys=round(u1.children_system - u0.children_system, 2), heat=heat())

def main():
    a = argparse.ArgumentParser(); a.add_argument("part"); a.add_argument("--orge", default=ROOT + "/.build/orge-release"); a.add_argument("--inst", default=ROOT + "/.versions/orge-inst"); a.add_argument("--sym", default=ROOT + "/.versions/orge-sym")
    a.add_argument("--data", default=",".join(CATS + NUM)); a.add_argument("--threads", default=""); a.add_argument("--out", default=""); a.add_argument("--repeat", type=int, default=3); o = a.parse_args()
    out = open(o.out or f"{HERE}/prof-{o.part}.jsonl", "a")
    def say(**r): r["part"] = o.part; r["at"] = time.strftime("%F %T"); out.write(json.dumps(r) + "\n"); out.flush(); print(json.dumps(r)[:400], flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT + "/.data", prefix="run-") as tmp:
        if o.part == "synthetic": return synthetic(tmp, o, say)
        for name in o.data.split(","):
            d, _, _, cats, cols = run.prepare(name, tmp); rounds = ROUNDS.get(name, 300); own = "orge-ctr" if cats else "orge"
            refs = ["catboost"] if cats else ["xgboost", "lightgbm"]; threads = [int(t) for t in o.threads.split(",")] if o.threads else {"phases": [16, 1], "scaling": [16, 8, 6, 4, 2, 1]}.get(o.part, [16, 1])
            for t in threads:
                if o.part == "phases":
                    x, u = sh(command(own, name, d, cats, cols, t, rounds, o.inst), t); ph = {}
                    for l in x.stdout.splitlines():
                        w = l.split()
                        if w[:1] == ["phase"]: ph[w[1]] = dict(wall=float(w[3]), calls=int(w[5]), busy=float(w[7]), tasks=int(w[9]))
                    say(data=name, threads=t, rounds=rounds, rows=int(np.load(d + "y.npy", mmap_mode="r").shape[0]), cols=cols, cats=len(cats), time=times(x.stdout), phases=ph, **u)
                if o.part == "scaling":
                    v = {l: [] for l in [own] + refs}
                    for r in range(o.repeat):
                        for l in v: x, u = sh(command(l, name, d, cats, cols, t, rounds, o.orge), t); v[l].append(sum(times(x.stdout)))
                    say(data=name, threads=t, rounds=rounds, seconds=v)
                if o.part in ("counters", "spots"):
                    for l in [own] + refs:
                        c = command(l, name, d, cats, cols, t, rounds, o.sym)
                        if o.part == "counters":
                            x, u = sh(PERF + ["stat", "-x", ";", "-e", "task-clock,page-faults,context-switches,cycles:u,instructions:u,cache-references:u,cache-misses:u,branch-misses:u"] + c, t)
                            ev = {}
                            for w in (q.split(";") for q in x.stderr.splitlines()):
                                if len(w) > 2 and w[0].replace(".", "").isdigit(): ev[w[2]] = float(w[0])
                            say(data=name, lib=l, threads=t, rounds=rounds, time=times(x.stdout), events=ev, **u)
                        else:
                            f = tmp + "/perf.data"; x, u = sh(PERF + ["record", "-q", "-e", "cpu-clock:u", "-F", "199", "-o", f] + c, t)
                            y = subprocess.run(PERF + ["report", "-i", f, "--stdio", "--percent-limit", "0.8", "--sort", "dso,symbol"], capture_output=True, text=True, env=ENV).stdout
                            say(data=name, lib=l, threads=t, rounds=rounds, time=times(x.stdout), spots=[" ".join(q.split())[:150] for q in y.splitlines() if q.strip() and q.strip()[0] != "#"][:25], **u)

def synthetic(tmp, o, say):
    """One thing at a time: rows, categorical columns, categories per column, numeric columns."""
    base = dict(rows=50000, cats=8, levels=100, nums=8)
    points = [base] + [dict(base, **{k: v}) for k, vs in dict(rows=[12500, 25000, 100000, 200000], cats=[0, 2, 4, 16], levels=[5, 1000, 10000], nums=[0, 32, 128, 256]).items() for v in vs]
    for p in points:
        r = np.random.default_rng(3); n = p["rows"]; c = r.integers(0, p["levels"], (n, p["cats"])).astype("f4"); q = r.normal(size=(n, p["nums"])).astype("f4"); z = np.zeros(n)
        for j in range(min(4, p["cats"])): z += r.normal(size=p["levels"])[c[:, j].astype(int)]
        for j in range(min(8, p["nums"])): z += .5 * np.sin(2 * q[:, j])
        if p["cats"] > 1: z += r.normal(size=(20, 20))[c[:, 0].astype(int) % 20, c[:, 1].astype(int) % 20]
        d = tmp + "/s/"; os.makedirs(d, exist_ok=True); x = np.hstack([c, q]); y = (z + r.normal(size=n) > np.median(z)).astype("f4")
        np.save(d + "x.npy", x); np.save(d + "y.npy", y); np.save(d + "xt.npy", x[:100]); cats = list(range(p["cats"])); json.dump(dict(cats=cats, rank=False), open(d + "meta.json", "w"))
        for t in [int(v) for v in (o.threads or "16,1").split(",")]:
            s = {l: [] for l in ("orge-ctr", "catboost")}
            for _ in range(o.repeat):
                for l in s: g, _u = sh(command(l, "s", d, cats, x.shape[1], t, 200, o.orge), t); s[l].append(sum(times(g.stdout)))
            say(point=p, threads=t, seconds=s, ratio=float(np.median(s["orge-ctr"]) / np.median(s["catboost"])))
if __name__ == "__main__": main()
