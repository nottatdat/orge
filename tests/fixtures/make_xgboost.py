"""Writes the small XGBoost reference files that `blood test` reads. Run with the reference Python environment (XGBoost 3.5.0).
Each case is NAME.txt (orge arguments, then `= metric values` of the last round), NAME.json or NAME.ubj (the model),
NAME.margin.npy and, for some, NAME.shap.npy."""
import os, sys
import numpy as np, xgboost as xgb

out = os.path.dirname(os.path.abspath(__file__)) + "/xgboost/"
os.makedirs(out, exist_ok=True)
r = np.random.RandomState(11)
n = 240
X = r.normal(size=(n, 5)).astype("f4").round(2)
X[:, 4] = r.randint(0, 12, n)
X[:, :4][r.rand(n, 4) < 0.1] = np.nan
Z = np.nan_to_num(X)
s = Z[:, 0] + Z[:, 1] * (Z[:, 4] % 3 - 1) + r.normal(size=n) * 0.3
real, pos, bin_, cls = s.astype("f4").round(3), np.exp(s / 2).astype("f4").round(3), (s > 0).astype("f4"), np.digitize(s, [-0.7, 0.7]).astype("f4")
soft, count, rel = (1 / (1 + np.exp(-s))).astype("f4").round(3), np.floor(pos * 2), np.clip(np.floor(s + 1), 0, 3).astype("f4")
two = np.stack([real, -real + Z[:, 2]], 1).astype("f4")
w = r.rand(n).astype("f4").round(3)
up = np.where(r.rand(n) < 0.3, np.inf, pos * 1.5).astype("f4")
cens = np.where(r.rand(n) < 0.3, -pos, pos).astype("f4")
arrays = dict(x=X, real=real, pos=pos, bin=bin_, cls=cls, soft=soft, count=count, rel=rel, two=two, w=w, up=up, cens=cens, group=np.full(12, 20, "f4"))
for k, v in arrays.items(): np.save(out + k + ".npy", v.astype("f4"))
cat = "q,q,q,q,c"
cases = {
    "squared": ("real", {}, {}), "weights": ("real", {}, {"weight": "w"}), "logistic": ("bin", {"objective": "binary:logistic", "eval_metric": ["logloss", "auc", "aucpr", "error"]}, {"weight": "w"}),
    "soft_labels": ("soft", {"objective": "reg:logistic", "eval_metric": ["logloss", "rmse"]}, {}), "logitraw": ("bin", {"objective": "binary:logitraw"}, {}), "hinge": ("bin", {"objective": "binary:hinge"}, {}),
    "squaredlog": ("pos", {"objective": "reg:squaredlogerror"}, {}), "huber": ("real", {"objective": "reg:pseudohubererror", "huber_slope": 0.7}, {}), "absolute": ("real", {"objective": "reg:absoluteerror"}, {}),
    "quantile": ("real", {"objective": "reg:quantileerror", "quantile_alpha": "[0.2,0.8]"}, {}), "poisson": ("count", {"objective": "count:poisson"}, {}), "gamma": ("pos", {"objective": "reg:gamma", "eval_metric": ["gamma-nloglik", "gamma-deviance"]}, {}),
    "tweedie": ("pos", {"objective": "reg:tweedie", "tweedie_variance_power": 1.3}, {}), "softmax": ("cls", {"objective": "multi:softmax", "num_class": 3}, {}), "softprob": ("cls", {"objective": "multi:softprob", "num_class": 3, "eval_metric": ["mlogloss", "merror"]}, {}),
    "cox": ("cens", {"objective": "survival:cox"}, {}), "aft": (None, {"objective": "survival:aft", "aft_loss_distribution": "logistic"}, {"label_lower_bound": "pos", "label_upper_bound": "up"}),
    "ndcg": ("rel", {"objective": "rank:ndcg", "eval_metric": ["ndcg", "ndcg@5", "pre@3"][:2]}, {"group": "group"}), "pairwise": ("rel", {"objective": "rank:pairwise"}, {"group": "group"}),
    "categorical": ("real", {}, {"feature_types": cat}), "onehot": ("bin", {"objective": "binary:logistic", "max_cat_to_onehot": 20}, {"feature_types": cat}),
    "multi_target": ("two", {}, {}), "vector_leaf": ("two", {"multi_strategy": "multi_output_tree"}, {}),
    "exact": ("real", {"tree_method": "exact"}, {}), "approx": ("bin", {"tree_method": "approx", "objective": "binary:logistic"}, {}), "lossguide": ("real", {"grow_policy": "lossguide", "max_leaves": 9, "max_depth": 0}, {}),
    "sampled": ("real", {"subsample": 0.6, "colsample_bytree": 0.8, "colsample_bylevel": 0.8, "colsample_bynode": 0.8, "num_parallel_tree": 2}, {}), "dart": ("real", {"booster": "dart", "rate_drop": 0.4, "skip_drop": 0.2, "seed": 5}, {}),
    "linear": ("real", {"booster": "gblinear", "updater": "coord_descent", "alpha": 0.01}, {}), "monotone": ("real", {"monotone_constraints": "(1,0,-1,0,0)"}, {}),
    "interaction": ("real", {"interaction_constraints": "[[0,1],[2,3,4]]"}, {}), "penalties": ("real", {"alpha": 0.5, "lambda": 3, "gamma": 0.5, "min_child_weight": 4, "max_delta_step": 0.3}, {}),
}
names = []
for i, (name, (label, params, meta)) in enumerate(cases.items()):
    params = {"max_depth": 3, "seed": 1, "nthread": 1, **params}
    kw = {k: (v.split(",") if k == "feature_types" else arrays[v]) for k, v in meta.items()}
    d = xgb.DMatrix(X, label=None if label is None else arrays[label], **kw)
    res = {}
    b = xgb.train(params, d, 4, evals=[(d, "train")], evals_result=res, verbose_eval=False)
    args = [f"{k}={vv}" for k, v in params.items() for vv in (v if isinstance(v, list) else [v])]
    if label: args.append(f"label={label}")
    args += [f"{k}={v}" for k, v in meta.items()]
    ext = "ubj" if i % 2 else "json"
    b.save_model(f"{out}{name}.{ext}")
    np.save(f"{out}{name}.margin.npy", b.predict(d, output_margin=True).astype("f4"))
    if name in ("squared", "softprob", "categorical", "dart", "linear"): np.save(f"{out}{name}.shap.npy", b.predict(d, pred_contribs=True).astype("f4"))
    with open(f"{out}{name}.txt", "w") as f:
        f.write("\n".join(args) + "\n=" + ",".join(repr(float(v[-1])) for v in res["train"].values()) + "\n" + ext + "\n")
    names.append(name)
open(out + "cases.txt", "w").write("\n".join(names) + "\n")
