# orge

Boosting tree written in [Blood](https://blood-lang.org/).

orge trains gradient-boosted decision trees on one machine, on the CPU. It follows XGBoost 3.5.0 closely: the same parameters,
the same trees apart from rare small differences, and the same model files. For categorical data it adds target statistics and symmetric trees as in CatBoost, and a limit on the
number of categories as in LightGBM. There is a library, a command, a C interface, a Python package, and extensions for DuckDB and ClickHouse.

## Why

We wanted to know whether boosted trees could take the place of the neural network inside a chess engine. An engine like Stockfish judges one
position at a time, up to a million times a second, so the model has to answer for a single row within microseconds. Most boosting libraries are made for
large batches. We built orge for this: training on a par with the established libraries, and prediction that is fast for one row.

## What it does

- With the same parameters, orge reached the same scores as XGBoost 3.5.0 on 13 of 15 datasets and slightly different ones on the other two. It reads and writes XGBoost's JSON and UBJSON models.
- Categories can be text. They are split natively as in XGBoost or turned into target statistics as in CatBoost.
- Results do not depend on the number of threads.
- Model and data files are checked before use; a damaged file gives an error.
- Linux on x86-64 with AVX2. There is no GPU support, and one machine is the limit.

[PARITY.md](PARITY.md) lists every feature with its test, and what is missing. [DESIGN.md](DESIGN.md) explains how it works.

## Speed

Training time in seconds and ROC AUC on the test set, with matched settings on 16 threads. The best values of a row are **bold**.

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

The first CSV column is the label unless `label_column` says otherwise. `./orge help` lists all commands and options; every training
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
| `orge.data.Dataset`, `orge.data.Matrix`, `orge.io` | data from arrays, NumPy, CSV and LibSVM files; `set_strings` for text categories |
| `orge.param.Params` | parameters by name |
| `orge.fit.Run`, `orge.fit.cross_validate` | training round by round with evaluation and early stopping; cross-validation |
| `orge.predict.predict`, `margins`, `Predictor` | batches; `Predictor` keeps the packed trees, for single rows with low latency and for repeated small batches |
| `orge.explain`, `orge.dump` | contributions, interactions, leaf indices; text, JSON and DOT dumps; importance |
| `orge.model.load`, `Model.to_json`, `to_ubjson`, `to_native` | model files |
| `orge.batches` | training on data that does not fit in memory |

`provide { orge.Threads(4) } { ... }` limits the threads. Labels of `binary:logistic` may be anything from 0 to 1 (soft labels).

## C

```sh
blood build orge_c --release --emit cdylib --emit-header orge.h -o liborge.so
```

[examples/example.c](examples/example.c) trains, saves, loads and predicts. For repeated small requests make one `orge_predictor_new` and
call `orge_predictor_row` or `orge_predictor_rows`: they need no dataset and pack the trees only once.

## Python

```sh
cd python && sh native/build.sh && pip install .
```

```python
import orge

train = orge.Dataset(X_train, y_train)          # NumPy, pandas, polars, Arrow or SciPy; text columns are categories
model = orge.train({"objective": "binary:logistic", "max_categories": 255}, train, 200)
model.predict(X_test)
```

There are scikit-learn estimators, too. See [python/README.md](python/README.md).

## DuckDB and ClickHouse

```sql
SELECT orge_train(label, {'age': age, 'job': job}, {'objective': 'binary:logistic', 'rounds': 100, 'order': id}) AS model FROM people;
SELECT id, orge_predict(model, people) FROM people, models;
```

This is DuckDB. For ClickHouse there is a program that the server runs. See [integrations/README.md](integrations/README.md).

## Tests and benchmarks

```sh
blood check
blood test                                  # also --release --guard, --asan, --tsan
blood run orge_bench.main --release         # micro-benchmarks
```

The comparisons with the installed XGBoost and CatBoost need Python with `xgboost-cpu==3.5.0`, `catboost==1.2.10`, `lightgbm==4.7.0`,
`scikit-learn` and `pandas` in `.venv-ref`, and some of them need datasets that `bench/fetch.py` downloads:

```sh
python -m venv .venv-ref && .venv-ref/bin/pip install xgboost-cpu==3.5.0 catboost==1.2.10 lightgbm==4.7.0 scikit-learn pandas
.venv-ref/bin/python bench/fetch.py NAME...
.venv-ref/bin/python tests/check.py         # tests, comparisons, and checksums of models that must not change
.venv-ref/bin/python bench/speed.py OLD NEW # two builds in turns, on an idle machine
```

[BENCHMARKS.md](BENCHMARKS.md) says how the table above was measured.

## Credits

orge stands on the work of others:

- **[XGBoost](https://github.com/dmlc/xgboost)** (Apache 2.0): the training algorithm, the parameters and the model formats. orge is tested against it, tree by tree.
- **[LightGBM](https://github.com/microsoft/LightGBM)** (MIT): bundling features that are never set in the same row, and the idea of keeping only the most frequent categories.
- **[CatBoost](https://github.com/catboost/catboost)** (Apache 2.0): target statistics, ordered boosting and symmetric trees.

Details are in [NOTICE](NOTICE). orge is an independent project and is not affiliated with any of them.

## License

[Apache License 2.0](LICENSE)
