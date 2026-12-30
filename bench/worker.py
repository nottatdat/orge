"""One run of one library, as a process of its own. Reads a job (JSON) from the command line, writes predictions to job["out"] and prints timings (JSON).
Times are in seconds: `prepare` builds the library's dataset from arrays in memory, `train` boosts, `predict` is the first prediction of the test rows,
with whatever the library sets up once, and `predict_again` the median of five more. Memory in KB: `mem_base_kb` is in use just before `prepare`, with
the library and the data loaded; `mem_peak_kb` is the highest from there to the end of training. Both come from /proc/self, because
the peak that getrusage reports includes that of the process that started this one."""
import sys, json, time, os, statistics, numpy as np
job = json.loads(sys.argv[1]); lib, P, rounds = job["lib"], job["params"], job["rounds"]
D = job["dir"]; x, y, xt = [np.load(D + f + ".npy", mmap_mode=None) for f in ("x", "y", "xt")]
meta = json.load(open(D + "meta.json")); cats = meta["cats"]; group = np.load(D + "group.npy") if meta["rank"] else None
now = time.perf_counter
def memory(field): return next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith(field))
def start():
    global mem
    with open("/proc/self/clear_refs", "w") as f: f.write("5")
    mem = memory("VmRSS"); return now()
if lib == "xgboost":
    import xgboost as xgb
    ft = ["c" if i in cats else "q" for i in range(x.shape[1])]; more = dict(feature_types=ft, enable_categorical=True) if cats else {}
    a = start(); d = xgb.QuantileDMatrix(x, y, max_bin=P.get("max_bin", 256), nthread=P["nthread"], **more)
    if meta["rank"]: d.set_group(group)
    b = now(); m = xgb.train(P, d, rounds); c = now(); top = memory("VmHWM")
    predict = lambda: m.predict(xgb.DMatrix(xt, nthread=P["nthread"], **more))
elif lib == "lightgbm":
    import lightgbm as lgb
    a = start(); d = lgb.Dataset(x, y, group=group, categorical_feature=cats or "auto", params=P, free_raw_data=True).construct(); b = now()
    m = lgb.train(P, d, rounds); c = now(); top = memory("VmHWM"); predict = lambda: m.predict(xt, num_threads=P["num_threads"])
else:
    import catboost as cb
    if cats:
        import pandas as pd
        def frame(z): return pd.DataFrame({i: (pd.Series(np.where(np.isnan(z[:, i]), -1, z[:, i]).astype("i4")).astype(str).astype("category") if i in cats else z[:, i]) for i in range(z.shape[1])}, copy=False)
        x, xt = frame(x), frame(xt)
    gid = np.repeat(np.arange(len(group)), group.astype("i8")) if meta["rank"] else None
    a = start(); d = cb.Pool(x, y, cat_features=cats or None, group_id=gid, thread_count=P["thread_count"]); d.quantize() if not cats else None; b = now()
    m = cb.train(d, dict(P, iterations=rounds, allow_writing_files=False, logging_level="Silent")); c = now(); top = memory("VmHWM")
    kind = {"Logloss": "Probability", "MultiClass": "Probability"}.get(P["loss_function"], "RawFormulaVal")
    def predict():
        p = m.predict(cb.Pool(xt, cat_features=cats or None), prediction_type=kind, thread_count=P["thread_count"]); return p[:, 1] if P["loss_function"] == "Logloss" else p
times = []
for _ in range(6): s = now(); p = predict(); times.append(now() - s)
np.save(job["out"], np.asarray(p, "f4"))
if job.get("keep"): m.save_model(job["keep"], **(dict(format="cbm") if lib == "catboost" else {}))
print(json.dumps(dict(prepare=b - a, train=c - b, predict=times[0], predict_again=statistics.median(times[1:]), mem_base_kb=mem, mem_peak_kb=top)))
