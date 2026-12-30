# orge in SQL

Train and use orge's boosted trees inside DuckDB (a loadable extension) and ClickHouse (a program that the server runs). Both give the same models
and predictions as the `orge` command, bit for bit, for the same rows, order and parameters.

`make` builds `.build/orge.duckdb_extension` and `.build/orge-clickhouse`; `make test` runs the tests. It needs Blood 0.0.26, gcc, orge's source in
the directory above, and DuckDB's C headers (`make DUCKDB=DIRECTORY`; by default `.tools/duckdb-2.0.1/src`). Linux only: glibc 2.34 or newer and a processor with x86-64-v3 (AVX2).

## DuckDB

DuckDB 1.5.6 or newer, tested with 1.5.6 and 2.0.1. The extension is not signed, so start DuckDB with `-unsigned`.

```sql
LOAD '.build/orge.duckdb_extension';

CREATE TABLE models AS
SELECT orge_train(label, {'age': age, 'job': job}, {'objective': 'binary:logistic', 'rounds': 100, 'order': id}) AS model FROM people;

SELECT id, orge_predict(model, people) FROM people, models;
```

> **`ORDER BY` inside `orge_train(...)` has no effect, and DuckDB gives no warning.** The extension cannot see it. To choose the order of the rows, use
> the option `'order': column`.

| function | result |
|---|---|
| `orge_train(label, features [, options])` | aggregate; the model as `BLOB`, one per group with `GROUP BY`; NULL without rows |
| `orge_predict(model, features [, output])` | `FLOAT`; for `multi:softmax` the class. `output` is `value` or `margin` |
| `orge_predict_list(model, features [, output])` | `FLOAT[]`; also for multiclass. `output` may also be `contribs`, `approx_contribs`, `interactions`, `leaf` |
| `orge_model_info(model)` | `STRUCT(booster, objective, rounds, trees, outputs, features, feature_names, feature_types)` |
| `orge_importance(model)` | list of `STRUCT(feature, weight, gain, cover, total_gain, total_cover)`; a linear model is an error |

- **model**: a `BLOB`, also one per row, or the path of a file as a constant. Paths follow DuckDB's own rules, such as `enable_external_access`. Models of
  XGBoost (JSON or UBJSON) work.
- **features**: a `STRUCT` (matched by name, more columns than needed are allowed, so a whole row such as `people` works) or a list (matched by position).
- **options**: orge's own parameter names, and `rounds` (default 10), `model` (go on from this model), and per row: `weight`, `group` (the query of
  a ranking), `order`, `base_margin`, `label_lower_bound`, `label_upper_bound`.
- With several labels for each row, pass a list as label.

`examples/duckdb.sql` is a longer example on the public adult census data.

## ClickHouse

Copy `.build/orge-clickhouse` to the server's `user_scripts`, and `clickhouse/orge_function.xml` to its configuration directory. Set the directory of
the models in that file (`models=`). The program is static, so it needs nothing else. Tested with 26.8.80.15.

```sql
INSERT INTO FUNCTION file('orge_models/people.ubj', 'RawBLOB', 'model String')   -- the directory of the models, here inside user_files
SELECT model FROM executable('orge-clickhouse train label=label order=id objective=binary:logistic rounds=100',
    'Native', 'model String', (SELECT id, label, age, job FROM people))
SETTINGS engine_file_truncate_on_insert = 1;                                     -- replace an older file

SELECT orge_predict_map('people', map('age', toString(age), 'job', job)) FROM people;
```

| function | result |
|---|---|
| `orge_predict(model, [a, b, ...])` | `Float32`, as in DuckDB; the features by position, numbers only |
| `orge_predict_map(model, map('a', toString(a), ...))` | the same; features by name, numbers and text |
| `orge_predict_list(model, [...], output)`, `orge_predict_map_list(model, map(...), output)` | `Array(Float32)` with the outputs listed above |
| `executable('orge-clickhouse train ...', 'Native', 'model String', (SELECT ...))` | the model |

- **Training**: every column of the query is a feature, except those named by `label=`, `weight=`, `group=`, `order=`, `base_margin=`,
  `label_lower_bound=`, `label_upper_bound=` and `by=`. `by=COLUMN` (a String) trains one model for each value; the structure is then
  `'COLUMN String, model String'`. All other arguments are orge's parameters. `model=NAME models=DIR` goes on from a model. Without `GROUP BY`, all
  rows are in the memory of one program. The server's memory limits do not count them.
- **Names** of model files have letters, digits, `_`, `-` and `.` only. Paths, hidden files and links are refused. A new version of a file is noticed.
- **Give models by file name.** The first argument may also be the bytes of a model, but ClickHouse copies them for every row of a block: a model of
  200 KB takes 13 GB for 65,000 rows, and the query fails at the memory limit. That is only good for small models and few rows.
- **Many models**: `examples/clickhouse.sql` shows how one `INSERT ... PARTITION BY` writes a file for each group, and how each row then names its own.
- ClickHouse's functions have fixed argument types, so the functions differ from DuckDB's here: the variants with `map`, and `output` is not optional in
  the `_list` functions. `orge_model_info` and `orge_importance` do not exist.

`examples/clickhouse.sql` is a longer example.

### WebAssembly

ClickHouse can also run functions in WebAssembly, without a program beside the server. orge does not use this. Blood 0.0.26 cannot build orge's library
for `wasm32` ("supported for arm64 Apple and Linux ELF targets only"). Besides, the feature is experimental in ClickHouse and must be switched on, a module has
32-bit memory, no threads and no files, so models would have to come as arguments with each block, and training would not be possible: these functions
get one block at a time and never see all rows. For prediction alone it could become attractive, because it needs no file on the server; a small predictor
in C that reads UBJSON would be enough.

## The same in both

**Order of the rows.** Sampling and target statistics depend on the order, and databases deliver rows in any order. orge therefore sorts: by `group`, then `order`,
then a hash of the row's content. So the same rows give the same model, byte for byte, for any number of threads. Rows with the same `order` fall back to the
hash; NULL in `order` is an error. To get the model of the command, give the row number as `order`. `has_time` needs `order`. The default order is as good
as a random one: it does not leak labels into target statistics (`tests/order.py`).

**Text** columns are categories; numbers are numbers, also whole ones (cast them to text to make categories). A model from elsewhere can have categories that
are whole numbers, such as postcodes in the Python package: for those, pass the number itself, up to 16777216. `feature_types` in `orge_model_info` calls them `integer`.

**Missing** values are NULL, NaN, and the empty text. A missing label and infinite features are errors.

**Unseen categories** at prediction are accepted by models with target statistics (`cat_encoding=ctr`, `grow_policy=symmetric`); other models give an error.

**Many categories.** With the option `max_categories` a model keeps only so many of the most frequent categories of each feature. All others, also unseen ones,
count as missing. 255 is a good value, as in `orge_train(label, features, {'max_categories': 255})`. It makes training faster and does not go together with target statistics.
**Model bytes** are XGBoost's UBJSON if that can hold the model, otherwise (target statistics) orge's own format.

**Threads.** orge uses all processors for training unless `nthread` is given; it does not know the database's own limit. With many groups `nthread=1` is
best in DuckDB, which trains groups in parallel by itself. Prediction uses the database's threads, one each. For models with text features, linear models and
outputs other than `value` and `margin`, the blocks that run at the same time share all processors.

**Not supported**: early stopping and evaluation while training; stopping a training in DuckDB (Ctrl-C works
when it is done; in ClickHouse `KILL QUERY` works within about a second). Training data lie outside DuckDB's `memory_limit`, and are held
about three times while the training starts.
