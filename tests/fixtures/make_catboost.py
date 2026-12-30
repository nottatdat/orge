"""Writes the small CatBoost reference files that `blood test` reads. Run with the reference Python environment (CatBoost 1.2.10).
All cases are without randomness: rows in their given order, no sampling, no random strength. Each case is NAME.txt (orge arguments)
and NAME.npy (raw predictions for the training rows, then for the test rows)."""
import os, numpy as np, pandas as pd, catboost as cb
out = os.path.dirname(os.path.abspath(__file__)) + "/catboost/"
os.makedirs(out, exist_ok=True)
r = np.random.RandomState(5); n = 400
X = r.normal(size=(n, 6)).astype("f4").round(2)
for c, k in ((3, 2), (4, 6), (5, 25)): X[:, c] = r.randint(0, k, n)
X[300:, 5][r.rand(100) < .1] = 40  # categories that training does not have
X[:, 0][r.rand(n) < .1] = np.nan
s = np.nan_to_num(X[:, 0]) + X[:, 1] * X[:, 3] + (X[:, 4] % 3 - 1) + .5 * (X[:, 5] % 4 - 1.5) + r.normal(size=n) * .3
labels = dict(real=s.round(3), bin=(s > 0) * 1., cls=np.digitize(s, [-.7, .7]) * 1.)
np.save(out + "x.npy", X[:300].astype("f4")); np.save(out + "xt.npy", X[300:].astype("f4"))
w = r.rand(300).astype("f4").round(3); np.save(out + "w.npy", w)
for k, v in labels.items(): np.save(out + k + ".npy", v[:300].astype("f4"))
def frame(X): return pd.DataFrame({i: [str(int(v)) for v in X[:, i]] if i > 2 else X[:, i] for i in range(6)})
OBJ = {"Logloss": "binary:logistic", "RMSE": "reg:squarederror", "MultiClass": "multi:softprob"}
C = {"max_ctr_complexity": 4}
cases = {
    "logloss": ("bin", "Logloss", {}, 0), "rmse": ("real", "RMSE", C, 0), "multiclass": ("cls", "MultiClass", C, 0), "combinations": ("bin", "Logloss", C, 0), "weights": ("bin", "Logloss", C, 1),
    "onehot": ("real", "RMSE", {"one_hot_max_size": 6, **C}, 0), "ordered": ("bin", "Logloss", {"boosting_type": "Ordered", **C}, 0), "ordered_rmse": ("real", "RMSE", {"boosting_type": "Ordered"}, 0),
    "kinds": ("real", "RMSE", {"simple_ctr": ["Buckets:TargetBorderCount=3", "BinarizedTargetMeanValue:TargetBorderCount=2"], "combinations_ctr": ["Borders:Prior=0.3", "Counter"], **C}, 0),
    "l2_score": ("bin", "Logloss", {"score_function": "L2", "l2_leaf_reg": 1, "depth": 4, "border_count": 20, "nan_mode": "Max", "leaf_estimation_iterations": 5}, 0),
}
for name, (y, loss, extra, weighted) in cases.items():
    p = dict(loss_function=loss, learning_rate=.2, has_time=True, random_strength=0, bootstrap_type="No", iterations=12, thread_count=1, allow_writing_files=False, logging_level="Silent", **extra)
    m = cb.train(cb.Pool(frame(X[:300]), labels[y][:300], cat_features=[3, 4, 5], weight=w if weighted else None), p)
    raw = np.concatenate([m.predict(frame(X[:300]), prediction_type="RawFormulaVal"), m.predict(frame(X[300:]), prediction_type="RawFormulaVal")])
    np.save(out + name + ".npy", raw.astype("f4"))
    lines = [f"label={y}", f"objective={OBJ[loss]}", "grow_policy=symmetric", "learning_rate=0.2", "has_time=1", "random_strength=0", "bootstrap_type=No", "planned_rounds=12"]
    if loss == "MultiClass": lines.append("num_class=3")
    if weighted: lines.append("weight=w")
    lines += [f"{k}={','.join(v) if isinstance(v, list) else v}" for k, v in extra.items()]
    open(out + name + ".txt", "w").write("\n".join(lines) + "\n")
