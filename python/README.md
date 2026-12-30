# orge for Python

Gradient-boosted decision trees: XGBoost's training and CatBoost's categorical features in one library, for the CPU.

```sh
pip install orge-0.1.0-py3-none-manylinux_2_34_x86_64.whl      # needs only numpy; scikit-learn, pandas, scipy, polars and pyarrow are optional
```

## Start

```python
import numpy as np
import pandas as pd
import orge

rng = np.random.default_rng(0)
X = pd.DataFrame({"size": rng.normal(size=2000), "rooms": rng.integers(1, 6, 2000), "city": rng.choice(["Huế", "Oslo", "Lima"], 2000)})
y = (X["size"] + X["rooms"] * 0.3 + (X["city"] == "Oslo") > 1.4).astype(int)
X_train, X_test, y_train, y_test = X[:1500], X[1500:], y[:1500], y[1500:]

train = orge.Dataset(X_train, y_train)
valid = orge.Dataset(X_test, y_test)
params = {"objective": "binary:logistic", "eval_metric": "auc", "max_depth": 4, "learning_rate": 0.1}
model = orge.train(params, train, 200, evals=[(valid, "valid")], early_stopping_rounds=20, verbose_eval=50)

print(model.best_iteration, model.best_score)
print(model.predict(X_test[:3]))            # arrays and tables directly, without a Dataset
model.save_model("model.ubj")               # XGBoost can read this file
```

With scikit-learn:

```python
from orge import OrgeClassifier

clf = OrgeClassifier(n_estimators=200, learning_rate=0.1, early_stopping_rounds=20, eval_metric="logloss")
clf.fit(X_train, y_train, eval_set=[(X_test, y_test)])
print(clf.score(X_test, y_test), clf.best_iteration_, clf.predict_proba(X_test[:2]))
```

`OrgeRegressor` and `OrgeRanker` work alike, also in `Pipeline`, `GridSearchCV` and `clone`.

## Categories

Text columns and columns of a categorical type are categorical by themselves; name others in `cat_features`. There is nothing to encode:

```python
# XGBoost's way: splits on sets of categories. The default.
a = orge.train({"objective": "binary:logistic"}, train, 50)
# Target statistics, on the same kind of trees.
b = orge.train({"objective": "binary:logistic", "cat_encoding": "ctr"}, train, 50)
# CatBoost's way: symmetric trees, target statistics and their combinations.
c = orge.train({"objective": "binary:logistic", "grow_policy": "symmetric"}, train, 50)
c.save_model("model.orge")                  # XGBoost's formats cannot hold target statistics

# Numbers that are names, here in a NumPy array.
numbers = np.column_stack([X["size"], X["rooms"]])
d = orge.train({}, orge.Dataset(numbers, y, cat_features=[1]), 20)

new = pd.DataFrame({"size": [0.5], "rooms": [2], "city": ["Rome"]})
print(c.predict(new))                                   # target statistics accept a new category
print(a.predict(new, unseen_categories="missing"))      # with set splits it is an error, unless you ask for this

# Columns with many categories: keep the 255 most frequent ones of each; all others are missing values.
e = orge.train({"objective": "binary:logistic", "max_categories": 255}, train, 50)
print(e.predict(new))
```

- The model keeps the categories. A value always means itself: `3` and `"3"` are the same category, and new data may list them in any order.
- `None`, NaN and the empty text are missing values.
- A category that training did not see is an error for a model with set splits. `unseen_categories="missing"` (in `predict` and in the estimators)
  treats it as missing; for evaluation data use `Dataset(..., reference=train)`.
- **`max_categories=255`** is recommended for set splits when a column has more categories than that: it makes training faster, and rare categories
  rarely help. Every categorical feature keeps its most frequent categories. The others, and those that training did not see, count as missing, also in
  evaluation data; nothing else has to be asked for. Off by default. Target statistics do not take it, because they handle rare categories themselves.
- `enable_categorical=False` turns the automatic part off: a text or categorical column that `cat_features` does not name is then an error.
- For codes 0, 1, 2 and so on without names, as in XGBoost, use `feature_types=["c", "q", ...]`.

## Your own objective, metric and callbacks

```python
def squared(predictions, data):             # margins; returns gradients and hessians
    return predictions - data.label, np.ones(len(predictions))

def worst(predictions, data):
    return "worst", float(np.abs(predictions - data.label).max())

class Stop(orge.callback.TrainingCallback):
    def after_iteration(self, model, epoch, evals_log):
        return evals_log["train"]["worst"][-1] < 0.6     # True stops

model = orge.train({}, train, 30, evals=[(train, "train")], obj=squared, custom_metric=worst, callbacks=[Stop()], verbose_eval=False)
print(orge.cv({"objective": "binary:logistic"}, train, 10, nfold=5, metrics="auc").tail(1))
```

## Coming from XGBoost, LightGBM or CatBoost

| orge | XGBoost | LightGBM | CatBoost |
|---|---|---|---|
| `Dataset(X, y)` | `DMatrix(X, y)` | `Dataset(X, y)` | `Pool(X, y)` |
| `train(params, data, 100, evals=[(d, "name")])` | the same | `valid_sets=[d]` | `fit(..., eval_set=d)` |
| `cv(...)` | the same, same folds | `cv` | `cv` |
| `Booster.predict(X)` | `inplace_predict(X)`, `predict(DMatrix)` | `predict(X)` | `predict(X, prediction_type="Probability")` |
| `predict(X, output_margin=True)` | the same | `raw_score=True` | `prediction_type="RawFormulaVal"` |
| `predict(X, pred_contribs=True)` | the same | the same | `get_feature_importance(type="ShapValues")` |
| `predict(X, iteration_range=(0, n))` | the same | `num_iteration=n` | `ntree_end=n` |
| `get_score(importance_type="total_gain")` | the same | `feature_importance("gain")` | `get_feature_importance()`, another measure |
| `OrgeClassifier`, `OrgeRegressor`, `OrgeRanker` | `XGBClassifier`, ... | `LGBMClassifier`, ... | `CatBoostClassifier`, ... |
| `best_iteration_`, `best_score_` | `best_iteration`, `best_score` | the same | the same |
| `cat_features=` | `enable_categorical`, category columns | `categorical_feature=` | the same |
| `learning_rate`, `eta` | the same | `learning_rate` | `learning_rate` |
| `max_leaves` | the same | `num_leaves` | `max_leaves` |
| `grow_policy="lossguide"` | the same | how it always grows | `"Lossguide"` |
| `grow_policy="symmetric"` | none | none | `"SymmetricTree"`, its default |
| `min_child_weight` | the same | `min_sum_hessian_in_leaf` | none |
| `reg_lambda`, `lambda`, `l2_leaf_reg` | the first two | `reg_lambda`, `lambda_l2` | `reg_lambda`, `l2_leaf_reg` |
| `reg_alpha`, `alpha` | the same | `reg_alpha`, `lambda_l1` | none |
| `subsample` | the same | `subsample` with `subsample_freq=1` | the same |
| `colsample_bytree` | the same | the same | none; `rsm` samples for each level |
| `max_bin` | the same | the same (its default is 255) | `border_count` |
| `n_jobs`, `nthread`, `thread_count` | the first two | `n_jobs`, `num_threads` | `thread_count` |

Good to know:

- Parameters have XGBoost's names, meanings and defaults, and with `grow_policy="symmetric"` CatBoost's. LightGBM's own names, such as
  `num_leaves`, are not accepted. An unknown name is always an error.
- As in XGBoost, `Booster.predict` uses all rounds even after early stopping, and the estimators use those up to the best one.
- The estimators print nothing unless you pass `verbose=True`.
- With the same parameters, trees equal those of XGBoost 3.5.0 and margins agree within 1e-5 wherever this was compared (`tests/test_xgboost.py` here, `PARITY.md`
  in the project). Models can be exchanged in its JSON and UBJSON formats. LightGBM's and CatBoost's model files are not read.
- Results do not depend on the number of threads. Predictions are 32-bit floats.

## Speed

- C-contiguous float32 arrays are used without a copy. `Dataset` makes one copy.
- The booster keeps a packed form of its trees, so calls are cheap from the second one on. All threads share it.
- Training and prediction release the interpreter lock. Any number of threads may predict with one model at the same time. Threads that train on
  the same `Dataset` take turns for each round; give each its own to avoid that.
- `fork` works, also after training. As always with threads, do not fork while another thread is using the same model or dataset.

## Requirements

- Linux with glibc 2.34 or newer (RHEL 9, Ubuntu 22.04, Debian 12), Python 3.10 or newer.
- An x86-64-v3 processor (AVX2, BMI2, FMA: Intel since Haswell, AMD since Excavator and Zen). On an older one, `import orge` raises an ImportError that says so.

Other platforms need a build of `liborge.so` and their own wheel tag in `setup.py`: Linux on ARM a build with Blood for that target; Alpine a build against
musl; macOS and Windows also the library's name (`.dylib`, `.dll`) in `_lib.py` and in `pyproject.toml`. None of these has been tried.

## Not there

`trees_to_dataframe`, plots, `coef_` and `intercept_` of linear models, scoring a finished model with orge's metrics (`Booster.eval`), training on data that does not fit in
memory (the command line program can), random-forest estimators, Dask and Spark, GPUs.

## Development

```sh
sh native/build.sh                    # makes src/orge/liborge.so; needs Blood and cc
python -m pytest                      # with the package installed, or PYTHONPATH=src
python -m build --wheel
```
