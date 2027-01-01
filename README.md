# orge

Boosted trees, linear models and forests, written in [Blood](https://blood-lang.org/) for one machine and its CPU. There are two parts:

- **Boosting** follows XGBoost 3.5.0 closely: the same parameters and model files, and with `gradient_steps=0` the same trees apart from rare small differences. By default, data with
  100,000 rows or more is trained with rounded gradients, as LightGBM can do: that is faster, with equally good but not identical trees. For categorical data it adds target statistics and
  symmetric trees as in CatBoost, and a limit on the number of categories as in LightGBM. There is a library, a command, a C interface, a Python package, and extensions for DuckDB and ClickHouse.
- **[learn/](learn)** has scikit-learn's linear models, decision trees, forests, bagging, AdaBoost and gradient boosting, with the names, parameters, defaults and fitted attributes of scikit-learn 1.10.0.
  In Python they are `orge.linear_model`, `orge.tree` and `orge.ensemble`; there is also a library, a command and a C interface.

## Why

We wanted to know whether boosted trees could take the place of the neural network inside a chess engine. An engine like Stockfish judges one
position at a time, up to a million times a second, so the model has to answer for a single row within microseconds. Most boosting libraries are made for
large batches. We built orge for this: training on a par with the established libraries, and prediction that is fast for one row.
Large batches are fast as well: 4096 rows through 1000 trees of depth 6 take 4.4 ms on one core, and 30 ms with XGBoost ([measurements](bench/notes.md)).

## What it does

Boosting:

- With the same parameters and exact gradients, orge reached the same scores as XGBoost 3.5.0 on 13 of 15 datasets and slightly different ones on the other two. It reads and writes XGBoost's JSON and UBJSON models.
- Categories can be text. They are split natively as in XGBoost or turned into target statistics as in CatBoost.
- A model can be explained [on one HTML page](#a-model-on-one-page).
- Results do not depend on the number of threads.
- Model and data files are checked before use; a damaged file gives an error.

[PARITY.md](PARITY.md) lists every feature with its test, and what is missing. [DESIGN.md](DESIGN.md) explains how it works.

Scikit-learn's methods:

- 50 estimators and 7 path functions. scikit-learn's own test files run against them; the 318 cases that fail are listed with their reasons in [learn/sktests/expected.txt](learn/sktests/expected.txt).
- Random methods have their own random numbers: a seed gives other draws than in scikit-learn, of similar quality. Python functions as scorers inside a fit do not work.
- In Python, matrix products use the library that SciPy uses, such as OpenBLAS or Intel's MKL, or our own kernels. With our own, results do not depend on the number of threads.

[learn/PARITY.md](learn/PARITY.md) has a row for every parameter, [learn/DESIGN.md](learn/DESIGN.md) describes the code.

Both parts run on Linux on x86-64 with AVX2. There is no GPU support, and one machine is the limit.

## A model on one page

One call turns a model and some data into an HTML page that explains it. The page needs no network, no plotting package and no other file.

```python
model = orge.train_folds({"eta": 0.1}, train, 3000)
model.report(test, "report.html", show=[5], title="Bike rentals")
```

Here a model predicts how many bikes are rented in an hour. **What matters, and how:** the hour matters most, with peaks at 8 and at 17 o'clock.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/report-effects-dark.png">
  <img src="docs/report-effects.png" alt="Importance of 12 features with the hour first, and the effect of each hour on the prediction: low at night, high at 8 and at 17 to 18 o'clock">
</picture>

**What two features do together:** the peaks belong to working days. On other days, rentals around noon are higher than the hour alone suggests.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/report-pairs-dark.png">
  <img src="docs/report-pairs.png" alt="Heat map of hour and working day: on working days 7, 8, 17 and 18 o'clock raise the prediction further, on other days the hours from 10 to 16">
</picture>

**Why one prediction came out as it did:** an hour after midnight in the rain. The thin lines show how far the models of the five folds disagree.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/report-prediction-dark.png">
  <img src="docs/report-prediction.png" alt="Waterfall from the average of 188 to a prediction of 53.1, with one bar for each feature; the hour lowers it by 140 and the rain by 32.5">
</picture>

On the page you choose the feature, the pair and the row; every chart also has a table. It works with every kind of model (linear ones have no pairs), on phones, and in light and dark mode. The effects are SHAP values.

- **The page contains values from the explained rows.** Share it only with people who may see the data.
- The models of the folds share most of their training rows, so the real uncertainty is larger than their disagreement.

The command line has it as [`orge report`](#report). Data: Hadi Fanaee-T, [Bike Sharing](https://doi.org/10.24432/C5W894), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); feature names changed.

## Speed

This is about boosting; [learn/SPEED.md](learn/SPEED.md) compares the other models with scikit-learn: most take less time, and those that take longer are listed there with the reasons that are known.

Training time in seconds and ROC AUC on the test set, with matched settings on 16 threads. orge was measured with exact gradients, before rounded ones and a faster loop for exact ones were added. The best values of a row are **bold**.

| Dataset | orge | orge, `max_categories=255` | orge, symmetric trees | XGBoost | LightGBM | CatBoost |
|---|---:|---:|---:|---:|---:|---:|
| adult | **0.20** s · **0.9285** | **0.20** s · **0.9285** | 6.38 s · 0.9282 | 0.22 s · **0.9285** | 0.28 s · 0.9269 | 8.14 s · **0.9285** |
| amazon | 0.37 s · 0.8126 | **0.16** s · 0.8178 | 7.47 s · 0.8772 | 0.72 s · 0.8126 | 0.22 s · 0.8303 | 13.2 s · **0.8860** |
| churn | 2.49 s · 0.7352 | **0.95** s · 0.7389 | 23.5 s · 0.7442 | 5.10 s · 0.7352 | 1.33 s · 0.6767 | 41.4 s · **0.7455** |
| higgs | **124** s · **0.8456** | – | – | 175 s · **0.8456** | 146 s · **0.8456** | 274 s · 0.8225 |
| epsilon | 69.5 s · 0.9439 | – | – | 296 s · 0.9439 | 150 s · 0.9445 | **60.2** s · **0.9460** |
| letters | 4.01 s · **0.9996** | – | – | 3.09 s · **0.9996** | 3.12 s · **0.9996** | **2.38** s · 0.9993 |
| covertype | 12.5 s · 0.9879 | – | – | 18.0 s · 0.9879 | **8.13** s · **0.9912** | 19.4 s · 0.9757 |

These are 7 of 15 datasets. Plain orge is the counterpart of XGBoost: it reached the same scores and was faster on 13 of the 15. On letters and mslr XGBoost was faster, and the scores differ slightly.
Symmetric trees are the counterpart of CatBoost and train more trees here (1000 instead of 300).
LightGBM is faster on several sets, covertype for example. [BENCHMARKS.md](BENCHMARKS.md) has all results, the method, and where orge is slower.

## Build

orge needs [Blood](https://blood-lang.org/) 0.0.26; the Python and SQL parts also need a C compiler. Blood's installer:

```sh
curl -fsSL https://blood-lang.org/install.sh | sh
```

## Command

```sh
blood build orge_cli.main --release -o orge
./orge train data=train.csv eval.valid.data=valid.csv objective=binary:logistic eval_metric=auc \
    rounds=1000 early_stopping_rounds=50 model_out=model.ubj
./orge predict model=model.ubj data=test.csv label_column=none out=predictions.npy
```

### Data files

| File | Read as |
|---|---|
| `.parquet`, `.pq` | Parquet, with every encoding and Snappy, GZIP, ZSTD, LZ4_RAW or no compression |
| `.arrow`, `.arrows`, `.feather`, `.ipc` | Arrow files (Feather version 2) and streams, with LZ4, ZSTD or no compression |
| `.csv` | CSV without a header line; with `header=1` the first line names the columns, and cells may stand in quotation marks |
| `.npy`, `.orgedata` | a NumPy array; orge's own format |
| any other name | XGBoost's binary format, otherwise LibSVM text |

In Parquet and Arrow files, and in CSV files with a header line, columns go by name:

```sh
./orge train data=train.parquet label_column=price weight_column=w ignore=id,comment eval.data=valid.parquet model_out=model.ubj
./orge predict model=model.ubj data=new.parquet out=predictions.npy
./orge train data=train.csv header=1 label_column=price text_features=city,kind model_out=model.ubj
```

The model keeps the names. Prediction and evaluation data can have the columns in any order and further ones besides; if one is missing, the error names it.
`qid_column` names the query id for ranking; rows with the same id must follow each other.
Values become numbers of 32 bits like all data in orge:

- texts and dictionaries of texts are categories; an empty text is missing, like a null
- booleans are 0 and 1, decimals their value
- dates are days since 1970-01-01, times of day seconds since midnight, timestamps seconds since 1970-01-01. A number of 32 bits holds today's timestamps
  only to about two minutes, so make features such as the hour or the age beforehand if they matter
- a member of a struct is a column of its own, such as `address.city`
- lists, maps, unions and binary data cannot be used; the error names the column, and `ignore` leaves it out

A small file that claims very many rows is refused; `any_size=1` reads it all the same, such as one with long runs of equal values.

Not supported: Brotli, LZO and the LZ4 of old Parquet files, encryption, Feather version 1.
Parquet, Arrow and CSV files also work in batches (`batch_mb`, `cache`) if all features are numbers; Parquet and Arrow files then come in whole row groups.

Time from the file to one matrix of 32-bit floats, row by row, and the labels, with 3,000,000 rows and 20 features if nothing else is said. Each run is a new process with 4 threads on a desktop
processor; the file is in the system's cache. Medians of 5 to 7 runs in milliseconds, and the highest memory use of the process in MB:

| File | orge, ms | MB | fastest of the others | ms | MB |
|---|---|---|---|---|---|
| Parquet, Snappy | 95 | 296 | polars | 141 | 974 |
| Parquet, ZSTD | 126 | 291 | polars | 155 | 964 |
| Parquet, GZIP | 213 | 290 | polars | 227 | 971 |
| Parquet from polars | 143 | 268 | polars | 165 | 871 |
| Parquet from DuckDB | 128 | 266 | polars | 133 | 875 |
| Parquet with nulls | 130 | 295 | polars | 196 | 1260 |
| Parquet, 10 of the columns texts | 144 | 311 | pyarrow | 198 | 962 |
| Parquet, 120,000 rows and 500 features, few distinct values | 58 | 241 | polars | 87 | 632 |
| the same, every value different, yet with dictionaries | 107 | 273 | polars | 102 | 623 |
| Arrow | 61 | 251 | pyarrow | 121 | 835 |
| Arrow, LZ4 | 114 | 256 | polars | 135 | 944 |
| CSV, numbers with few digits | 218 | 272 | polars | 495 | 1015 |
| CSV, numbers with all digits | 303 | 275 | polars | 630 | 1119 |
| CSV, 10 of the columns texts | 521 | 267 | polars | 745 | 1934 |
| `.npy` | 39 | 244 | NumPy | 43 | 270 |
| LibSVM | 231 | 561 | XGBoost | 866 | 603 |
| Parquet, Snappy, 400,000 rows | 16 | 65 | polars | 29 | 274 |
| Arrow, 400,000 rows | 11 | 43 | pyarrow | 20 | 231 |
| CSV, numbers with few digits, 400,000 rows | 37 | 44 | polars | 73 | 234 |
| `.npy`, 400,000 rows | 6 | 36 | NumPy | 7 | 62 |
| LibSVM, 400,000 rows | 40 | 80 | XGBoost | 156 | 192 |

The matrix of 3,000,000 rows takes 240 MB. The others are the fastest of polars 2.2.0 and pyarrow 27.0.0 for tables, and NumPy 2.6.0 and XGBoost 3.5.0. polars and pyarrow read into
columns, and turning these into a matrix is part of their time: for the first file, polars had its columns after 73 ms, and for the CSV file with few digits after 448 ms. Their memory includes Python with its modules, about 140 MB.
With one thread, orge was behind only for `.npy` files of 32-bit floats (63 ms, NumPy 50 ms); with 4 and 8 threads only for the file with
500 features whose dictionaries are as large as the columns. Without dictionaries, the same 500 features took 61 ms, and polars 88 ms.

Files that XGBoost's `DMatrix.save_binary` wrote are recognized under any name but those in the table, and `./orge convert data=train.csv out=train.buffer`
writes one for XGBoost 3.1 or newer. `out=train.orgedata` writes orge's own format, which is half as large for dense data.

Prepare data once if you train on it often:

```sh
./orge convert data=train.parquet label_column=price bins=1 out=train.orgedata # the bins for max_bin=256, a byte per value
./orge convert data=valid.parquet label_column=price like=train.orgedata out=valid.orgedata # the same cuts, for evaluation
./orge train data=train.orgedata eval.valid.data=valid.orgedata objective=binary:logistic model_out=model.ubj
./orge predict model=model.ubj data=valid.orgedata out=predictions.npy
```

Models and predictions are the same as from the values. Such a file has one `max_bin`, and its weights, groups and feature types are fixed. It
works with `tree_method=hist` and with models whose thresholds are among its cuts; anything else is an error. `keep_values=1` keeps the values
in the file as well, which then does for everything. For data larger than memory, convert with `batch_mb=64` and train with `mmap=1`. Do not
change a file while it is mapped: training may fail or give another model, and if the file gets shorter, the system ends the program.

Without `header=1`, the first CSV column is the label unless `label_column` says otherwise. `./orge help` lists all commands and options; every training
parameter of XGBoost is accepted under its own name.

Categorical data, with text in the columns 0 and 3:

```sh
./orge train data=train.csv text_features=0,3 grow_policy=symmetric objective=binary:logistic rounds=1000 model_out=model.orge
```

| Setting | Trees | Categories |
|---|---|---|
| `text_features` or `feature_types=c,q,...` | XGBoost's | XGBoost's native category splits |
| and `cat_encoding=ctr` | XGBoost's | target statistics, from one random order |
| and `grow_policy=symmetric` | CatBoost's | target statistics and their combinations, as in CatBoost |

With native splits, `max_categories=255` keeps the 255 most frequent categories of every feature. The others, and those that training did not see, count
as missing. That is much faster for features with thousands of categories, and unseen categories are no longer an error. XGBoost can load such a model, but gives rows with
rare or unseen codes other predictions, because it does not take them for missing.

XGBoost's formats cannot hold target statistics, so such models are saved as `.orge` files.

### Better accuracy

**With up to some ten thousand rows, try `grow_policy=symmetric` first.** On 41 small data sets set aside for this test it was better than the default trees on 38, typically by 4 to 5 %, for about 4.6 times the training time.
On large data, trees with many leaves (`grow_policy=lossguide max_leaves=128 max_depth=0`) are often as good or much better, and faster. The default stays XGBoost's.

In Python, `orge.train_folds` trains a model per fold with early stopping and returns their mean as one model, which gains a little more for regression.
[TUNING.md](TUNING.md) has the measurements, the cases where symmetric trees lose, and what to change for faster training.

### Report

```sh
./orge report model=model.ubj data=test.parquet label_column=price out=report.html show=17,42
```

writes the page of [A model on one page](#a-model-on-one-page). `show` adds rows of your choice, `rows` sets how many are explained (2,000 by default, spread over the data), `title` names the page.

### Scikit-learn's methods

```sh
blood build orge_learn_cli.main --release -o orge-learn
./orge-learn cv estimator=Ridge data=learn/examples/flats.csv label=rent ignore=garden scale=1 'grid.alpha=0.1|1|10' model=rent.model
./orge-learn show model=rent.model name=coef_
./orge-learn predict model=rent.model data=learn/examples/flats.csv label=rent ignore=garden out=rent.txt
```

`train`, `cv`, `predict`, `rules`, `show` and other commands are described by `./orge-learn help`. Text in the label column means class names. Columns are matched by their names at prediction, in any order; a missing or unknown one is an error.
Model files are checked when they are read, but this format can still change.

## Library

```blood
let p = orge.param.Params {}
p.set("objective", "binary:logistic")?
let run = orge.fit.Run.new(p, train, orge.fit.Options { rounds: 200, early_stop: .Some(orge.fit.EarlyStop { rounds: 20 }) })?
run.watch("valid", valid)?
while run.next()? {}
let model = run.finish()?
let predictions = orge.predict.predict(model, test)?
```

[examples/main.blood](examples/main.blood) is a complete program. Main entry points:

| | |
|---|---|
| `orge.data.Dataset`, `orge.data.Matrix`, `orge.io`, `orge.dmatrix` | data from arrays, NumPy, CSV and LibSVM files, and XGBoost's binary files; `orge.table.File` for Parquet and Arrow, `orge.io.Header` for CSV with names; `set_strings` for text categories |
| `orge.param.Params` | parameters by name |
| `orge.fit.Run`, `orge.fit.cross_validate` | training round by round with evaluation and early stopping; cross-validation |
| `orge.predict.predict`, `margins`, `Predictor` | batches; `Predictor` keeps the packed trees, for single rows with low latency and for repeated small batches |
| `orge.explain`, `orge.dump` | contributions, interactions, leaf indices; text, JSON and DOT dumps; importance |
| `orge.report` | a model explained on one HTML page |
| `orge.model.load`, `Model.to_json`, `to_ubjson`, `to_native` | model files |
| `orge.batches` | training on data that does not fit in memory |

`provide { orge.Threads(4) } { ... }` limits the threads. Labels of `binary:logistic` may be anything from 0 to 1 (soft labels).

Scikit-learn's methods are in the package `orge-learn`:

```blood
let p = learn.param.Params.read("RandomForestRegressor", "n_estimators=50\nmax_depth=8")?
let m = learn.fit(p, learn.data.Data { x: learn.data.Matrix.dense(values, rows, cols)?, y })?
let out = m.predict(learn.data.Matrix.dense(more, 1, cols)?)?
```

The caller also provides the matrix kernels, `learn.la.Math.Own`. [learn/examples/main.blood](learn/examples/main.blood) is a complete program: `blood run orge_learn_examples.main`.

## C

```sh
blood build orge_c --release --emit cdylib --emit-header orge.h -o liborge.so
```

[examples/example.c](examples/example.c) trains, saves, loads and predicts. For repeated small requests make one `orge_predictor_new` and
call `orge_predictor_row` or `orge_predictor_rows`: they need no dataset and pack the trees only once.

This library has the boosting part only. `blood build orge-c`, with a dash, adds the functions `ol_*` for scikit-learn's methods; [learn/DESIGN.md](learn/DESIGN.md) describes them.

## Python

The package is called `pyorge`, the module `orge`. For Linux with glibc 2.34 or newer on x86-64 with AVX2, and Python 3.10 or newer:

```sh
pip install pyorge
```

It needs no other package, and works with numpy, pandas, SciPy and scikit-learn where they are installed. From source, with Blood and a C compiler:

```sh
cd python && sh native/build.sh && pip install .
```

```python
import orge

train = orge.Dataset(X_train, y_train)          # NumPy, pandas, polars, Arrow or SciPy; text columns are categories
model = orge.train({"objective": "binary:logistic", "max_categories": 255}, train, 200)
model.predict(X_test)
```

```python
from orge.linear_model import Ridge               # was: from sklearn.linear_model import Ridge
from orge.ensemble import RandomForestClassifier
```

`orge.OrgeClassifier`, `OrgeRegressor` and `OrgeRanker` are scikit-learn estimators for the boosting part: take them for XGBoost's parameters, categories, ranking, early stopping on data of your own, or models that XGBoost can read.
Take `orge.ensemble.HistGradientBoostingClassifier` and `Regressor` where a program already uses scikit-learn's classes, or should be able to go back to them. See [python/README.md](python/README.md).

## DuckDB and ClickHouse

```sql
SELECT orge_train(label, {'age': age, 'job': job}, {'objective': 'binary:logistic', 'rounds': 100, 'order': id}) AS model FROM people;
SELECT id, orge_predict(model, people) FROM people, models;
```

This is DuckDB. For ClickHouse there is a program that the server runs. See [integrations/README.md](integrations/README.md).

## Tests and benchmarks

`tests/all.sh` runs everything, and `tests/all.sh blood python` only the named parts. It needs the two Python environments and the datasets below, and for `integrations` the tools that [integrations/README.md](integrations/README.md) names. The single steps:

```sh
blood check
blood test                                  # also --release --guard, --asan, --tsan
blood run orge_bench.main --release         # micro-benchmarks
```

The comparisons with the installed XGBoost and CatBoost need Python with `xgboost-cpu==3.5.0`, `catboost==1.2.10`, `lightgbm==4.7.0`,
`scikit-learn` and `pandas` in `.venv-ref`, and some of them need datasets that `bench/fetch.py` downloads:

```sh
python -m venv .venv-ref && .venv-ref/bin/pip install xgboost-cpu==3.5.0 catboost==1.2.10 lightgbm==4.7.0 scikit-learn pandas pyarrow polars duckdb
.venv-ref/bin/python bench/fetch.py NAME...
.venv-ref/bin/python tests/check.py         # tests, comparisons, and checksums of models that must not change
.venv-ref/bin/python bench/speed.py OLD NEW # two builds in turns, on an idle machine
```

The tests of the Python package and scikit-learn's own test files need the version that `learn/` follows:

```sh
python -m venv .venv-sk && .venv-sk/bin/pip install scikit-learn==1.10.0 pandas pytest
python/native/build.sh
PYTHONPATH=$PWD/python/src .venv-sk/bin/python -m pytest python/tests
learn/sktests/all.sh builtin                # or scipy; see learn/DESIGN.md
```

[BENCHMARKS.md](BENCHMARKS.md) says how the table above was measured.

## Credits

orge stands on the work of others:

- **[XGBoost](https://github.com/dmlc/xgboost)** (Apache 2.0): the training algorithm, the parameters and the model formats. orge is tested against it, tree by tree.
- **[LightGBM](https://github.com/microsoft/LightGBM)** (MIT): bundling features that are never set in the same row, and the ideas of keeping only the most frequent categories and of rounding gradients.
- **[CatBoost](https://github.com/catboost/catboost)** (Apache 2.0): target statistics, ordered boosting and symmetric trees.
- **[scikit-learn](https://github.com/scikit-learn/scikit-learn)** (BSD 3-Clause): the methods, parameters and attributes of everything in `learn/`, and the test suite that it runs against.

Details are in [NOTICE](NOTICE). orge is an independent project and is not affiliated with any of them.

## License

[Apache License 2.0](LICENSE)
