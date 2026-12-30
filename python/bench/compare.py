"""Training and prediction through Python: orge, XGBoost, LightGBM and CatBoost, and orge's command for the package's own share.

    python bench/compare.py [--data higgs1m,adult] [--threads 8] [--rounds 200] [--repeats 5] [--cli PATH] > results.jsonl

One JSON line per measurement; a table on stderr at the end. Needs the project's `.data/*.npz`, all four packages and an idle machine: pin it with
`taskset` to cores of one kind. Every library gets depth 6, learning rate 0.1, 255 bins, L2 of 1 and a minimum hessian of 1. CatBoost grows symmetric
trees, so its models differ; the AUC says what a time is worth. Categorical features are codes for all four, and no library encodes them itself
differently from its default. Libraries take turns within a repeat, so that slow changes of the machine hit all alike. The median counts.
"""

import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
ROWS = [1, 10, 100, 1000, 100_000]


def clock(f):
    begin = time.perf_counter()
    out = f()
    return time.perf_counter() - begin, out


def orge_(X, y, cats, rounds, threads):
    import orge

    params = dict(objective="binary:logistic", max_depth=6, eta=0.1, max_bin=255, nthread=threads)
    model = orge.train(params, orge.Dataset(X, y, feature_types=["c" if i in cats else "q" for i in range(X.shape[1])]), rounds)
    return lambda rows: model.predict(rows, nthread=threads)


def xgboost_(X, y, cats, rounds, threads):
    import xgboost

    types = ["c" if i in cats else "q" for i in range(X.shape[1])]
    params = dict(objective="binary:logistic", max_depth=6, eta=0.1, max_bin=255, nthread=threads)
    model = xgboost.train(params, xgboost.QuantileDMatrix(X, y, feature_types=types, enable_categorical=True, max_bin=255, nthread=threads), rounds)
    if cats:  # inplace_predict wants a table for categorical features.
        return lambda rows: model.predict(xgboost.DMatrix(rows, feature_types=types, enable_categorical=True, nthread=threads))
    return model.inplace_predict


def lightgbm_(X, y, cats, rounds, threads):
    import lightgbm

    params = dict(objective="binary", max_depth=6, num_leaves=64, learning_rate=0.1, max_bin=255, lambda_l2=1, min_data_in_leaf=0,
                  min_sum_hessian_in_leaf=1, num_threads=threads, verbosity=-1)
    model = lightgbm.train(params, lightgbm.Dataset(X, y, categorical_feature=cats), rounds)
    return lambda rows: model.predict(rows, num_threads=threads)


def catboost_(X, y, cats, rounds, threads):
    import catboost

    def table(rows):  # Categorical features must be whole numbers or texts, so a matrix of floats does not do.
        if not cats:
            return rows
        import pandas as pd

        return pd.DataFrame(rows).astype({i: "int64" for i in cats})

    model = catboost.CatBoostClassifier(iterations=rounds, depth=6, learning_rate=0.1, border_count=254, l2_leaf_reg=1, thread_count=threads, verbose=False,
                                        allow_writing_files=False)
    model.fit(catboost.Pool(table(X), y, cat_features=cats))
    return lambda rows: model.predict(table(rows), prediction_type="Probability", thread_count=threads)[:, 1]


LIBRARIES = {"orge": orge_, "xgboost": xgboost_, "lightgbm": lightgbm_, "catboost": catboost_}


def command(cli, folder, X, y, test, cats, rounds, threads):
    """Seconds for training (with preparing the data, without reading files) and for repeated prediction of `test`, by the command's own clock."""
    np.save(folder / "x.npy", X), np.save(folder / "y.npy", y), np.save(folder / "t.npy", test)
    types = ",".join("c" if i in cats else "q" for i in range(X.shape[1]))

    def run(*words):
        out = subprocess.run([cli, *words, f"nthread={threads}", "timing=1"], capture_output=True, text=True, check=True).stdout
        return {k: float(v) for k, v in re.findall(r"(\w+) ([\d.e+-]+)", out.splitlines()[-1])}

    t = run("train", f"data={folder}/x.npy", f"label={folder}/y.npy", f"feature_types={types}", "objective=binary:logistic", "max_depth=6", "eta=0.1", "max_bin=255",
            f"rounds={rounds}", f"model_out={folder}/m.orge")
    p = run("predict", f"model={folder}/m.orge", f"data={folder}/t.npy", "repeat=5")
    return t["prepare"] + t["train"], p["again"]


def auc(y, p):
    from sklearn.metrics import roc_auc_score

    return roc_auc_score(y, p)


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("--data", default="higgs1m,adult")
    ask.add_argument("--threads", type=int, default=8)
    ask.add_argument("--rounds", type=int, default=200)
    ask.add_argument("--repeats", type=int, default=5)
    ask.add_argument("--cli", default=str(ROOT / ".versions/reference/orge"), help="built from the same source as the package's library")
    a = ask.parse_args()
    seen = {}

    def note(data, who, what, seconds, **more):
        seen.setdefault((data, what), {}).setdefault(who, []).append(seconds)
        print(json.dumps(dict(data=data, library=who, what=what, seconds=seconds, threads=a.threads, rounds=a.rounds, **more)), flush=True)

    for data in a.data.split(","):
        z = np.load(ROOT / f".data/{data}.npz")
        n, cats = int(z["n_train"]), z["cats"].tolist()
        X, y = np.ascontiguousarray(z["x"][:n], "f4"), z["y"][:n]
        test, truth = np.ascontiguousarray(z["x"][n:], "f4"), z["y"][n:]
        many = np.resize(test, (ROWS[-1], test.shape[1]))
        for name, train in LIBRARIES.items():  # Once unmeasured: imports, thread pools and pages.
            train(X[:2000], y[:2000], cats, 2, a.threads)(test[:10])
        for repeat in range(a.repeats):
            order = list(LIBRARIES)[repeat % 4 :] + list(LIBRARIES)[: repeat % 4]
            for name in order:
                seconds, predict = clock(lambda: LIBRARIES[name](X, y, cats, a.rounds, a.threads))
                scores = predict(test)
                note(data, name, "train", seconds, auc=auc(truth, scores))
                for rows in ROWS:
                    calls = max(3, 2000 // rows)
                    parts = [many[i * rows % (len(many) - rows + 1) :][:rows] for i in range(calls)]
                    predict(parts[0]), predict(parts[0])
                    note(data, name, f"predict {rows}", float(np.median([clock(lambda: predict(p))[0] for p in parts])))
            with tempfile.TemporaryDirectory() as folder:
                seconds, predicting = command(a.cli, pathlib.Path(folder), X, y, many, cats, a.rounds, a.threads)
                note(data, "orge command", "train", seconds)
                note(data, "orge command", f"predict {ROWS[-1]}", predicting)

    names = [*LIBRARIES, "orge command"]
    print("| data | what | " + " | ".join(names) + " |\n|---|---|" + "---|" * len(names), file=sys.stderr)
    for (data, what), times in seen.items():
        cells = [f"{np.median(times[n]):.3g} s" if n in times else "" for n in names]
        print(f"| {data} | {what} | " + " | ".join(cells) + " |", file=sys.stderr)


if __name__ == "__main__":
    main()
