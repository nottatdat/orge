"""Datasets, metrics and parameters of the comparison. Fixed before any result was looked at."""
import numpy as np
TASK = dict(higgs1m="binary", higgs="binary", epsilon="binary", amazon="binary", adult="binary", kick="binary", appetency="binary", churn="binary", upselling="binary",
    covertype="multi", letters="multi", abalone="regression", california="regression", mslr="rank", mq2008="rank",
    tall="binary", wide="binary")
CATEGORICAL = ["amazon", "adult", "kick", "appetency", "churn", "upselling"]
LARGE = ["higgs1m", "higgs", "epsilon", "tall", "wide"]
# The synthetic sets stand for CatBoost's 10M x 100 and 100k x 5000, scaled down to the memory limit: 2M x 100 and 50k x 5000. They measure
# speed, so 100 rounds do. (rows for training, rows for testing, features)
SYNTHETIC = dict(tall=(2000000, 100000, 100), wide=(50000, 10000, 5000))
CLASSES = dict(covertype=7, letters=26)
LIBS = ["orge", "xgboost", "lightgbm", "catboost"]
XOBJ = dict(binary="binary:logistic", multi="multi:softprob", regression="reg:squarederror", rank="rank:ndcg")
LOBJ = dict(binary="binary", multi="multiclass", regression="regression", rank="lambdarank")
COBJ = dict(binary="Logloss", multi="MultiClass", regression="RMSE", rank="YetiRank")

# Time to a fixed test AUC: the targets and the numbers of rounds that are tried, with the matched settings otherwise.
FIXED_AUC = dict(higgs1m=.83, adult=.925, amazon=.87)
ROUND_STEPS = [25, 50, 100, 200, 300, 500, 1000]
# Tuning: random search on a validation split of the training rows. Every library gets the same number of trials over seven parameters
# with the same ranges; the best trial is then trained on all training rows with five seeds.
TRIALS = 20
def sample(lib, data, r):
    """One random point of the search space, for a numpy Generator `r`. The draws are the same for all libraries."""
    rate, depth, child, l2 = float(np.exp(r.uniform(np.log(.02), np.log(.3)))), int(r.integers(4, 11)), float(np.exp(r.uniform(0, np.log(100)))), float(np.exp(r.uniform(np.log(.1), np.log(30))))
    rows, cols, rounds = float(r.uniform(.5, 1)), float(r.uniform(.4, 1)), int(np.exp(r.uniform(np.log(100), np.log(1000))))
    if lib in ("orge", "orge-hist", "xgboost"): p = dict(eta=rate, max_depth=depth, min_child_weight=child, reg_lambda=l2, subsample=rows, colsample_bytree=cols)
    elif lib == "lightgbm": p = dict(learning_rate=rate, num_leaves=2 ** depth - 1, max_depth=depth, min_sum_hessian_in_leaf=child, min_data_in_leaf=0, lambda_l2=l2, bagging_fraction=rows, bagging_freq=1, feature_fraction=cols)
    else: p = dict(learning_rate=rate, depth=min(depth, 10), random_strength=child / 20, l2_leaf_reg=l2, bootstrap_type="Bernoulli", subsample=rows, rsm=cols)
    return dict(p, rounds=rounds)

def params(lib, data, setting, seed, threads):
    """(rounds, parameters) for one run. `orge-ctr` is orge with symmetric trees and target statistics, `orge-hist` with the other growers."""
    task = TASK[data]; large = data in LARGE
    if lib in ("orge", "xgboost"):
        p = dict(objective=XOBJ[task], seed=seed, nthread=threads, tree_method="hist")
        if task == "multi": p["num_class"] = CLASSES[data]
        rounds = 100
        if setting == "matched":
            p.update(eta=.1, max_bin=255); rounds = 100 if data in SYNTHETIC else 500 if large else 300
            p.update(dict(grow_policy="lossguide", max_leaves=255, max_depth=0, min_child_weight=100) if large else dict(max_depth=6))
        return rounds, p
    if lib == "lightgbm":
        p = dict(objective=LOBJ[task], seed=seed, num_threads=threads, verbosity=-1)
        if task == "multi": p["num_class"] = CLASSES[data]
        rounds = 100
        if setting == "matched":
            p.update(learning_rate=.1, max_bin=255); rounds = 100 if data in SYNTHETIC else 500 if large else 300
            p.update(dict(num_leaves=255, min_data_in_leaf=0, min_sum_hessian_in_leaf=100) if large else dict(num_leaves=64, max_depth=6, min_data_in_leaf=0, min_sum_hessian_in_leaf=1, lambda_l2=1))
        return rounds, p
    # CatBoost and orge's symmetric trees share their parameters.
    p = dict(random_seed=seed, thread_count=threads)
    p["loss_function" if lib == "catboost" else "objective"] = COBJ[task] if lib == "catboost" else XOBJ[task]
    if lib == "orge-ctr":
        p["grow_policy"] = "symmetric"
        if task == "multi": p["num_class"] = CLASSES[data]
    rounds = 1000
    if setting == "matched": p.update(learning_rate=.1 if data not in CATEGORICAL else .05, depth=6); rounds = 1000 if data in CATEGORICAL else 100 if data in SYNTHETIC else 500 if large else 300
    return rounds, p
