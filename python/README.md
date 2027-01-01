# orge for Python

The package is called `pyorge`, the module `orge`. Two parts in one library, for the CPU, that need no other package:

- **`import orge`**: gradient-boosted decision trees with XGBoost's training and CatBoost's categorical features. It reads lists, buffers, and what numpy, pandas, SciPy, polars and Arrow have.
- **`orge.linear_model`, `orge.tree`, `orge.ensemble`**: scikit-learn's linear models, decision trees, forests and boosting under the same names, see [below](#scikit-learns-models).

```sh
pip install pyorge                      # everything; uses numpy, SciPy and scikit-learn if they are there
pip install "pyorge[scikit-learn]"      # brings them along
```

### With and without other packages

Models and predictions are the same either way. What changes:

| Installed | Results are | Estimators |
|---|---|---|
| nothing | `ndarray` objects of our own: `tolist()`, `shape`, indexing, comparisons and simple arithmetic; Python 3.12 and newer also read them as buffers | `fit`, `predict`, `score`, `get_params`; with checks of input and parameters |
| numpy | numpy's arrays | the same |
| scikit-learn | numpy's arrays | also work in scikit-learn's pipelines, searches and metadata routing, with its scorers |

Without numpy, large data loads a little more slowly: 200,000 rows of 20 numbers in a buffer take 8 ms instead of 5. Large data is best given as a buffer, such as
Python's `array` in a `memoryview` with two dimensions: as lists, the same data takes 0.1 s with and without numpy. `patch_sklearn`, `plot_tree` and `export_graphviz` need scikit-learn. Without SciPy, the linear models use our own kernels, see
[the matrix library](#the-matrix-library).

## Boosted trees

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

Take these for XGBoost's parameters, text categories, ranking, early stopping on data of your own, or models that XGBoost can read. Take `orge.ensemble.HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`
where a program already uses scikit-learn's classes, or should be able to go back to them: they have scikit-learn's parameters, defaults and attributes.

## Data from files

`Dataset` also takes the path of a file: Parquet, Arrow, CSV, `.npy`, LibSVM, or what XGBoost's `save_binary` wrote. No other package is needed for it.
Columns have their names in Parquet and Arrow files, and in CSV files with `header=True`:

```python
X_train.assign(sold=y_train).to_csv("train.csv", index=False)
X_test.assign(sold=y_test).to_csv("test.csv", index=False)

# The same for "train.parquet", without `header` and `cat_features`: such a file says itself which columns hold text.
sold = orge.Dataset("train.csv", label="sold", cat_features=["city"], header=True)
sold_later = orge.Dataset("test.csv", label="sold", header=True, reference=sold)  # finds the features by name
model = orge.train(params, sold, 100)
print(model.predict("test.csv")[:3])
```

If you train on the same data more than once, save what training needs. Loading that takes a fraction of the time, and the models are the same:

```python
sold.save("train.orgedata", bins=True)
sold_later.save("test.orgedata", bins=True, reference=sold)

sold, sold_later = orge.Dataset("train.orgedata"), orge.Dataset("test.orgedata")
model = orge.train(params, sold, 100, evals=[(sold_later, "test")], verbose_eval=50)
```

Such a file has one `max_bin`, and its weights, groups and feature types are fixed. `slice`, `cv`, linear models and target statistics need the values,
which `keep_values=True` keeps in the file. The command line program reads and writes the same files, and makes them from data that does not fit in memory.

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

## More accuracy: symmetric trees and folds

`train_folds` trains one model per fold, stops each early on the rows that it did not see, and returns their mean as one ordinary model. So no data has to be set aside for early stopping:

```python
params = {"objective": "binary:logistic", "grow_policy": "symmetric", "eta": 0.05}
scores = {}
mean = orge.train_folds(params, train, 2000, nfold=5, early_stopping_rounds=50, evals_result=scores)
print(mean.best_score, [len(s["logloss"]) for s in scores.values()])    # the folds' mean score, and how many rounds each was trained
print(mean.predict(X_test[:3]))
mean.save_model("mean.orge")
```

It takes as long as training five models, and a prediction goes through the trees of all five. Symmetric trees are the first thing to try with up to some ten thousand rows; with many more, trees with many leaves
(`grow_policy="lossguide"`, `max_leaves=128`, `max_depth=0`) are often better and faster. The project's tuning guide, `TUNING.md`, has the measurements.
`folds` takes a scikit-learn splitter or your own pairs of rows, for example for data ordered by time. Not for `max_categories`, whose categories differ between folds, and `booster="gblinear"`.

## A model on one page

```python
mean.report(valid, "report.html")          # or: html = mean.report(valid)
```

`valid` is a `Dataset` here; anything that `predict` takes works too. The page shows which features matter, the effect of each over its values, what pairs of features do together, and how single predictions come about; for a model
of `train_folds` also how far the folds disagree. It needs no network and no plotting package. `rows=2000` sets how many rows are explained, `show=[17, 42]` adds rows of your choice.
It contains values from the explained rows, so share it only with people who may see the data.

![Importance of the features of a bike rental model, and the effect of each hour](https://raw.githubusercontent.com/nottatdat/orge/main/docs/report-effects.png)

Data of the picture: Hadi Fanaee-T, [Bike Sharing](https://doi.org/10.24432/C5W894), UCI Machine Learning Repository, CC BY 4.0.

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
| `train_folds(...)`, the mean of the folds' models | none | `cv(..., return_cvbooster=True)`, several models | `sum_models` |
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

## scikit-learn's models

These follow scikit-learn, from which the names, parameters and much of the methods come. orge is an independent project, not affiliated with it.

```python
from orge.linear_model import Ridge              # was: from sklearn.linear_model import Ridge
from orge.ensemble import RandomForestClassifier # was: from sklearn.ensemble import ...
```

Nothing else in your program changes: 50 estimators, 7 path functions and the tree exports of `sklearn.linear_model`, `sklearn.tree` and `sklearn.ensemble` have the parameters, defaults, attributes, shapes,
number types and errors of scikit-learn 1.10, and take the older names of 1.6 to 1.9. They work inside its pipelines, searches, ensembles, metadata routing and inspection tools, with pandas and SciPy's sparse matrices, and with pickle and joblib.
For everything else, such as scalers, metrics and `train_test_split`, go on using scikit-learn. It is needed anyway.

### Three ways to switch
1. **Change the import**, as above. `from orge.ensemble import IsolationForest` tells you that this one stays in scikit-learn.
2. **Run a program unchanged:** `python -m orge script.py`, or `python -m orge -m package.module`.
3. **Replace the classes in a running program:**

```python
import orge
orge.patch_sklearn()             # or patch_sklearn(["Ridge", "Lasso"])
...
orge.unpatch_sklearn()

with orge.patched():
    ...
```

   This changes the three public modules of scikit-learn and every module that had already imported a class from them. Objects that exist stay what they are.
   scikit-learn's own parts keep their classes: the default models inside `StackingClassifier`, for instance. Processes that joblib starts do not inherit the patch, but estimators sent to them stay ours.

Importing alone never changes scikit-learn.

### The matrix library
Linear models multiply and factorize matrices with the BLAS and LAPACK that SciPy uses, as numpy programs do: OpenBLAS with pip, OpenBLAS or Intel's MKL with conda.

```python
orge.show_backend()                      # library, version, threads, file
orge.set_config(backend="builtin")       # or the environment variable ORGE_BACKEND, or `with orge.config_context(backend=...)`
```

- `"auto"`, the default, takes SciPy's library. If its functions are not what we expect, it takes `"builtin"`, and `show_backend()` gives the reason. The last digits can depend on the library and on the number of threads.
- `"builtin"` is our own code: the same result with any number of threads.
- Small products, and shapes for which our own code was clearly faster, always use our own code.
- `"mkl"` loads Intel's library although SciPy uses another one: `pip install mkl` is enough. `pip install mkl` alone changes nothing in SciPy.

A process that forks while another of its threads computes with OpenBLAS can hang, with numpy too; not with `"builtin"`. Processes of joblib read the environment variable, not `set_config`.
Trees, forests and boosting do not multiply matrices, so this does not concern them.

Which one is fastest depends on the shape: in our measurements (`bench/backends.py` in the project, 3 threads, AMD processor) OpenBLAS won with many columns, and `"builtin"` with few columns and many rows.

### Threads
`n_jobs=None` means all processors, or `OMP_NUM_THREADS`, as in scikit-learn's histogram boosting; inside a joblib job it means that job's share. Random forests therefore use threads without being asked.
Other Python threads run during a fit. Calls on the same model wait for each other.

### From older versions of scikit-learn
The interface is always that of 1.10, whatever version is installed. Names that 1.10 removed and that 1.6 to 1.9 took still work. They give the same model as the new spelling and one `FutureWarning` that names it
(not if your scikit-learn is so old that the name is still the normal one). `get_params`, `clone` and `GridSearchCV` keep the names that you wrote. If the old and the new parameter contradict each other, `fit` raises an error.

| before | the same with 1.10 |
|---|---|
| `LogisticRegression(penalty="l2")`, `"l1"` | nothing, `l1_ratio=1` |
| `LogisticRegression(penalty="elasticnet", l1_ratio=0.5)` | `l1_ratio=0.5` |
| `LogisticRegression(penalty=None)` | `alpha=0` |
| `LogisticRegression(l1_ratio=None)`, `(n_jobs=2)` | leave it out |
| `LogisticRegressionCV(penalty="l1")`, `(l1_ratios=None)` | `l1_ratios=[1]`, leave it out |
| `LogisticRegression*(multi_class="auto")`, `"multinomial"` for three classes or more, `"ovr"` for two | leave it out |
| `LogisticRegression(C=10)`, `LogisticRegressionCV(Cs=[1, 10])` | `alpha=0.1`, `alphas=[1, 0.1]` (1.10 takes the old names too) |
| `LassoCV`, `ElasticNetCV`, `MultiTaskLassoCV`, `MultiTaskElasticNetCV`: `(n_alphas=50)`, `(alphas=None)` | `alphas=50`, `alphas=100` |
| `RidgeCV`, `RidgeClassifierCV`: `(store_cv_values=True)`, then `cv_values_` | `store_cv_results=True`, `cv_results_` |
| `TheilSenRegressor(copy_X=...)`, `AdaBoostClassifier(algorithm="SAMME")` | leave it out |
| `SGDClassifier(eta0=0.0)` with the "optimal" learning rate, `SGD*(average=0)`, `SGD*(power_t=-0.5)` | leave it out, `average=False`, no negative exponent |

These are errors that say what to use, because no parameter gives that model any more:

| before | instead |
|---|---|
| `LogisticRegression*(multi_class="ovr")` for three classes or more | `OneVsRestClassifier(LogisticRegression())` |
| `LogisticRegression*(multi_class="multinomial")` for two classes | leave it out; with an L2 penalty, half the `alpha` gives the same probabilities |
| `AdaBoostClassifier(algorithm="SAMME.R")` | leave it out; the rounds are then those of "SAMME" |
| `PassiveAggressiveClassifier(C=1)` | `SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=1)` |

Two things to know: `LogisticRegression("l1")` without the name of the parameter is an error, and `penalty="l1"` together with an `l1_ratio` other than 1 is one too, where older versions ignored `l1_ratio`.

### Differences from scikit-learn
Where something is not possible, `fit` raises an error with the parameter and its value. Nothing falls back to scikit-learn silently.

**Errors instead of a result**
- Python functions inside a fit: a scorer that is not one of scikit-learn's named ones, `RANSACRegressor(is_data_valid=, is_model_valid=, loss=<function>)`, `GradientBoosting*.fit(monitor=)`.
- `RANSACRegressor`, `Bagging*`, `AdaBoost*` and `init` of `GradientBoosting*` take only estimators of this package: RANSAC the linear ones, Bagging and AdaBoost the trees. No pipelines, no subclasses of yours.

**Other results**
- Random numbers come from another generator. The same `random_state` gives the same model every time, but not scikit-learn's: forests, bagging, subsampling, SGD, RANSAC and Theil-Sen agree in quality, not number by number.
- Iterative solvers stop within the same tolerance, not at the same digits. `n_iter_` can differ, and is 0 if a start from the last fit was already good enough.
- `max_features` in histogram boosting, and in gradient boosting, does not replace drawn features that are constant in a node.
- `max_leaf_nodes` together with `min_samples_split` or `min_impurity_decrease` in `GradientBoosting*` cuts nodes afterwards.
- A named scorer for early stopping in histogram boosting sees all training rows, not 10 000 of them.

**No effect**
- `verbose` prints nothing, and `solver_options` of `QuantileRegressor` is ignored; both warn. `copy_X=False` never overwrites X.

**Attributes**
- `estimators_` holds our trees and is read-only: `forest.estimators_ = ...` is an error, and changing the list does not change the forest. Arrays of `tree_` are read-only too.
- `init_` of gradient boosting and `eps_` of the multi-task models do not exist, nor do names that start with an underscore.
- `coef_` and `intercept_` can be changed after a fit, but not set on a model that was never fitted.
- Callbacks (`set_callbacks`) and array API input such as CuPy are not supported.
- `isinstance(model, sklearn.linear_model.Ridge)` is false. `is_classifier`, `is_regressor` and tags work.
- `partial_dependence` uses its general method, which is slower than the special one for trees, and gives the average with `response_method` instead of the raw one.

### Small calls
Microseconds for one call, median, one thread, one set of runs (`bench/overhead.py`):

| | predict 1 row, here / scikit-learn | predict 100 rows | fit 100 rows |
|---|---|---|---|
| Ridge | 67 / 46 | 69 / 47 | 251 / 351 |
| LogisticRegression | 72 / 77 | 73 / 80 | 436 / 1199 |
| DecisionTreeClassifier | 61 / 57 | 65 / 60 | 503 / 552 |
| RandomForestRegressor, 100 trees | 67 / 3654 | 246 / 4002 | 8637 / 57212 |
| GradientBoostingRegressor | 63 / 124 | 142 / 180 | 3428 / 32958 |
| HistGradientBoostingClassifier | 64 / 531 | 249 / 847 | 2667 / 15121 |

## Speed of boosting

- C-contiguous float32 arrays are used without a copy. `Dataset` makes one copy.
- The booster keeps a packed form of its trees, so calls are cheap from the second one on. All threads share it.
- Training and prediction release the interpreter lock. Any number of threads may predict with one model at the same time. Threads that train on
  the same `Dataset` take turns for each round; give each its own to avoid that.
- `fork` works, also after training. As always with threads, do not fork while another thread is using the same model or dataset.

## Requirements

- Linux with glibc 2.34 or newer (RHEL 9, Ubuntu 22.04, Debian 12), Python 3.10 or newer.
- No other package. If scikit-learn is installed, it must be 1.6 to 1.10. Tested with 1.10.0 (Python 3.12, 3.13, 3.14), 1.9.1 (3.13), 1.8.0 (3.12), 1.7.2 (3.11) and 1.6.1 (3.10); with OpenBLAS from pip and conda-forge, and MKL from conda-forge and pip.
- An x86-64-v3 processor (AVX2, BMI2, FMA: Intel since Haswell, AMD since Excavator and Zen). On an older one, `import orge` raises an ImportError that says so.

Other platforms need a build of `liborge.so` and their own wheel tag in `setup.py`: Linux on ARM a build with Blood for that target; Alpine a build against
musl; macOS and Windows also the library's name (`.dylib`, `.dll`) in `_lib.py` and in `pyproject.toml`. None of these has been tried.

## Not there

Of XGBoost's Python package: `trees_to_dataframe`, the `plot_*` functions (`Booster.report` makes a page of its own), `coef_` and `intercept_` of linear models, scoring a finished model with orge's metrics (`Booster.eval`), training on data that does not fit in
memory (the command line program can), Dask and Spark, GPUs. Of scikit-learn: see "Differences" above.

## Development

```sh
sh native/build.sh                    # makes src/orge/liborge.so; needs Blood and cc
python -m pytest                      # with the package installed, or PYTHONPATH=src
python -m build --wheel
```

`tests/learn/` checks scikit-learn's models: signatures and attributes against the installed scikit-learn, its `check_estimator` for every class, copies, processes, threads, patches and matrix libraries.
scikit-learn's own test files run against them with `learn/sktests/all.sh` in the project; `learn/sktests/expected.txt` names every failure and its reason.
