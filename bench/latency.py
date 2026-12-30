"""Latency of predicting one row at a time with one thread: `latency.py [--out FILE] [--quick]`. Appends to bench/latency.jsonl.
Models have the matched settings (settings.py) and come from training here, which is not timed. Each library runs in a process of its own; the libraries take
turns five times. A sample is one call for one test row. orge, XGBoost and LightGBM are called through their C interfaces with ctypes, so
all three carry the same overhead of the call; CatBoost's package has only the Python interface, whose overhead is part of its times."""
import argparse, ctypes as C, json, os, subprocess, sys, tempfile, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
SETS = dict(california=["orge", "xgboost", "lightgbm", "catboost"], higgs1m=["orge", "xgboost", "lightgbm", "catboost"], adult=["orge-ctr", "catboost"])
P, Z, U, I = C.c_void_p, C.c_size_t, C.c_uint64, C.c_int32

def caller(lib, file, row, out):
    """A function that predicts the values in `row` into `out` (binary: probability)."""
    ptr = lambda a: a.ctypes.data_as(P)
    if lib.startswith("orge"):
        L = C.CDLL(ROOT + "/.build/liborge.so"); err = C.create_string_buffer(300); text = open(file, "rb").read()
        L.orge_model_load.argtypes, L.orge_model_load.restype = [C.c_char_p, Z, P, Z], U
        L.orge_predictor_new.argtypes, L.orge_predictor_new.restype = [U, P, Z], U
        L.orge_predictor_row.argtypes, L.orge_predictor_row.restype = [U, P, Z, I, P, Z], I
        m = L.orge_model_load(text, len(text), err, 300); p = L.orge_predictor_new(m, err, 300) if m else 0
        if not p: raise RuntimeError(err.value.decode())
        a, b, f = ptr(row), ptr(out), L.orge_predictor_row
        def call():
            if not f(p, a, row.size, 0, b, 1): raise RuntimeError("orge_predictor_row")
        return call
    if lib == "xgboost":
        import xgboost as xgb
        m = xgb.Booster(model_file=file, params=dict(nthread=1)); f = xgb.core._LIB.XGBoosterPredictFromDense
        d = json.dumps(dict(data=[row.ctypes.data, True], shape=[1, row.size], typestr="<f4", version=3)).encode()
        c = json.dumps(dict(type=0, training=False, iteration_begin=0, iteration_end=0, strict_shape=False, missing=float("nan"), cache_id=0)).encode()
        shape, dim, res = C.POINTER(C.c_uint64)(), C.c_uint64(), C.POINTER(C.c_float)()
        a = (m.handle, d, c, None, C.byref(shape), C.byref(dim), C.byref(res))
        def call():
            if f(*a): raise RuntimeError(xgb.core._LIB.XGBGetLastError())
            out[0] = res[0]
        call.keep = m, shape  # The handle does not keep the model alive.
        return call
    if lib == "lightgbm":
        import lightgbm as lgb
        m = lgb.Booster(model_file=file); L = lgb.basic._LIB; fast, n, wide = P(), C.c_int64(), np.zeros(1, "f8")
        if L.LGBM_BoosterPredictForMatSingleRowFastInit(m._handle, 0, 0, -1, 0, row.size, C.c_char_p(b"num_threads=1"), C.byref(fast)): raise RuntimeError(L.LGBM_GetLastError())
        a = (fast, ptr(row), C.byref(n), ptr(wide)); f = L.LGBM_BoosterPredictForMatSingleRowFast
        def call():
            if f(*a): raise RuntimeError("LGBM_BoosterPredictForMatSingleRowFast")
            out[0] = wide[0]
        call.keep = m
        return call
    import catboost as cb
    m = cb.CatBoost(); m.load_model(file); cats = m.get_cat_feature_indices(); kind = "Probability" if json.load(open(file + ".kind")) == "binary" else "RawFormulaVal"
    def call():
        r = [(-1 if v != v else int(v)) if i in cats else v for i, v in enumerate(row.tolist())] if cats else row
        p = m.predict(r, prediction_type=kind, thread_count=1); out[0] = p[1] if kind == "Probability" else p
    return call

def measure(lib, file, d, rows):
    x = np.load(d + "xt.npy")[:rows]; want = np.load(file + ".want.npy")[:rows]; row, out = np.zeros(x.shape[1], "f4"), np.zeros(1, "f4")
    call, now, ns, worst = caller(lib, file, row, out), time.perf_counter_ns, np.zeros(rows), 0.
    for r in range(-min(rows, 500), rows):  # The first 500 calls do not count.
        row[:] = x[r]; a = now(); call(); b = now()
        if r >= 0: ns[r] = b - a; worst = max(worst, abs(float(out[0]) - float(want[r])))
    # A wrong argument would make a fast answer, so the rows must agree with the library's own batch prediction.
    if worst > 1e-5 * max(1., np.abs(want).max()): raise RuntimeError(f"{lib}: single rows differ from the batch by {worst}")
    print(json.dumps(dict(median_us=float(np.median(ns)) / 1e3, p99_us=float(np.percentile(ns, 99)) / 1e3)))

def train(lib, name, d, cats, cols, run, threads):
    """Trains with the benchmark's own code and keeps the model file and the batch predictions."""
    file = f"{d}{lib}" + (".ubj" if lib == "xgboost" else ".model"); _, p = run.one(lib, name, d, cats, cols, "matched", 0, threads, keep=file)
    if lib.startswith("orge"): os.rename(d + "m.orge", file)
    np.save(file + ".want.npy", p); json.dump(run.S.TASK[name], open(file + ".kind", "w")); return file

def main():
    a = argparse.ArgumentParser(); a.add_argument("--out", default=HERE + "/latency.jsonl"); a.add_argument("--quick", action="store_true", help="a check of the script: the small sets, 2 threads, times not valid"); o = a.parse_args()
    import run
    def quiet():
        if not o.quick and run.game(): sys.exit("a game is running; nothing more is recorded")
    quiet()
    with tempfile.TemporaryDirectory(dir=ROOT + "/.data", prefix="run-") as tmp:
        for name, libs in ({k: v for k, v in SETS.items() if k != "higgs1m"} if o.quick else SETS).items():
            d, _, _, cats, cols = run.prepare(name, tmp); files = {l: train(l, name, d, cats, cols, run, 2 if o.quick else 16) for l in libs}
            for turn in range(1 if o.quick else 5):
                # Training has warmed the machine up; let its threads end.
                time.sleep(0 if o.quick else 5)
                for l in libs[turn % len(libs):] + libs[:turn % len(libs)]:
                    t = subprocess.run([sys.executable, __file__, "--measure", l, files[l], d, "500" if o.quick else "4000"], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
                    if t.returncode: sys.exit(t.stderr[-600:])
                    quiet(); r = dict(json.loads(t.stdout.splitlines()[-1]), data=name, lib=l, turn=turn, timing=not o.quick, load=os.getloadavg()[0], at=time.strftime("%F %T"), env=run.environment())
                    with open(o.out, "a") as f: f.write(json.dumps(r) + "\n")
                    print(name, l, "median %.2f us, p99 %.2f us" % (r["median_us"], r["p99_us"]), flush=True)
if __name__ == "__main__":
    if sys.argv[1:2] == ["--measure"]: measure(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    else: main()
