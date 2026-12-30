"""Writes small parts of public datasets, generated queries for ranking, and the scores that the reference libraries reach on them, for the quality tests in `blood test`.
Needs the files that bench/fetch.py makes. Scores are means over five seeds, computed by scikit-learn."""
import os, sys, numpy as np, pandas as pd, xgboost as xgb, catboost as cb
from sklearn import metrics as M
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = HERE + "/../../.data/"; out = HERE + "/quality/"; os.makedirs(out, exist_ok=True)
sys.path.insert(0, HERE + "/../../bench")
from run import ndcg10
def ranking(queries, r):
    """Generated queries of 5 to 30 documents with labels 0 to 2: steps in four of twelve features, products and noise."""
    g = r.integers(5, 31, queries); x = r.random((int(g.sum()), 12)).round(3); s = 2. * (x[:, 0] > .5) + x[:, 1] * x[:, 2] * 3 + (x[:, 3] > .7) + r.normal(size=len(x))
    return x, np.digitize(s, [2.2, 3.6]).astype("f8"), g
def part(name, n, m):
    if name == "ranking":
        r = np.random.default_rng(5); (x, y, g), (xt, yt, gt) = ranking(n, r), ranking(m, r)
        return x, y, xt, yt, [], dict(group=np.concatenate([g, gt]), group_train=n)
    z = np.load(DATA + name + ".npz"); a = int(z["n_train"])
    return z["x"][:n], z["y"][:n], z["x"][a:a + m], z["y"][a:a + m], [int(c) for c in z["cats"]], z
lines = []
def keep(name, x, y, xt, yt):
    for s, v in (("x", x), ("y", y), ("xt", xt), ("yt", yt)): np.save(f"{out}{name}.{s}.npy", v.astype("f4"))
def add(name, scores, args): lines.append(name + " " + " ".join(f"{k}={np.mean([s[k] for s in scores]):.6f}" for k in scores[0]) + " | " + " ".join(f"{k}={v}" for k, v in args.items()))
SEEDS = range(5)
def xgbs(name, n, m, p, rounds, metric):
    x, y, xt, yt, cats, z = part(name, n, m); keep(name, x, y, xt, yt); p = dict(p, tree_method="hist", subsample=.8, nthread=4); s = []
    d = xgb.DMatrix(x, y)
    if name == "ranking":
        g, k = z["group"], int(z["group_train"]); a, b = g[:n], g[k:k + m]; d.set_group(a); np.save(out + "ranking.g.npy", a.astype("f4")); np.save(out + "ranking.gt.npy", b.astype("f4")); f = lambda q: metric(yt, q, b)
    else: f = lambda q: metric(yt, q)
    for seed in SEEDS: s.append(f(xgb.train(dict(p, seed=seed), d, rounds).predict(xgb.DMatrix(xt)).astype("f8")))
    add(name, s, dict(p, rounds=rounds))
xgbs("abalone", 3342, 835, dict(objective="reg:squarederror", max_depth=4, eta=.1), 80, lambda y, q: dict(rmse=M.mean_squared_error(y, q) ** .5))
xgbs("letters", 3000, 1500, dict(objective="multi:softprob", num_class=26, max_depth=5, eta=.2), 40, lambda y, q: dict(mlogloss=M.log_loss(y, q / q.sum(1, keepdims=True), labels=range(26))))
xgbs("ranking", 200, 80, dict(objective="rank:ndcg", max_depth=4, eta=.1), 60, lambda y, q, g: {"ndcg@10": ndcg10(y, q, g)})
x, y, xt, yt, cats, _ = part("adult", 4000, 3000); keep("adult", x, y, xt, yt)
fr = lambda x: pd.DataFrame({i: [str(v) for v in x[:, i]] if i in cats else x[:, i] for i in range(x.shape[1])})
s = []
for seed in SEEDS:
    m = cb.train(cb.Pool(fr(x), y, cat_features=cats), dict(loss_function="Logloss", learning_rate=.2, iterations=100, max_ctr_complexity=2, random_seed=seed, thread_count=4, logging_level="Silent", allow_writing_files=False))
    q = m.predict(fr(xt), prediction_type="Probability")[:, 1]; s.append(dict(auc=M.roc_auc_score(yt, q), logloss=M.log_loss(yt, q)))
add("adult", s, dict(objective="binary:logistic", grow_policy="symmetric", learning_rate=.2, max_ctr_complexity=2, rounds=100, planned_rounds=100, feature_types=",".join("c" if i in cats else "q" for i in range(x.shape[1]))))
open(out + "scores.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
