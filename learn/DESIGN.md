# Design of `learn/`

Scikit-learn's methods on top of orge. Paths are relative to this folder unless they start with `capi/` or `python/`, which are in the project's folder. [../DESIGN.md](../DESIGN.md) is about orge itself.

Every estimator is a function `(Params, Data) -> Model`. Names, parameters and fitted attributes are scikit-learn 1.10.0's. `learn.fit` in `src/lib.blood` picks the
function by the estimator's name. The command line, the C interface, cross-validation and nested estimators (`estimator__x=..`) all go through it.

## Modules (`src/`)
- `la`: vector kernels, Gram matrices, Cholesky, symmetric eigenvalues, SVD. `la.tasks` and `la.pieces` run work in parallel. The service `la.Math` has the matrix operations that a BLAS can do too.
- `exp`: `exp` and the losses with it, four numbers at a time, with a relative error below 1e-15.
- `stats`: ordering and (weighted) quantiles. `metrics`: scorers by scikit-learn's names. `folds`: k-fold and stratified k-fold.
- `param`: parameters as text with typed readers (`num`, `count`, `flag`, `choice`, `nums`). `registry`: every estimator's parameters and defaults.
- `data`: `Matrix` (f64, dense by rows or CSR; knows whether it has NaN or infinite values), `Columns` (dense by columns or CSC), `Data` (x, y with several targets per row,
  row weights, `init` coefficients to start from, folds), label encoding, class weights.
- `centred`: a view of the data as least squares sees it: centred and multiplied by the root of the weights, without filling in sparse data.
- `model`: `Model` = parameters + `Body` (linear, trees, boosted) + named facts + warnings; prediction.
- `least` (least squares, ridge), `sag`, `cd` (lasso, elastic net), `glm` (logistic, Poisson, gamma, Tweedie), `sgd`, `robust` (Huber, quantile, RANSAC, Theil-Sen),
  `bayes`, `lars` (LARS, OMP).
- `grow` (growing one CART tree), `tree` (the finished tree, pruning), `export` (text rules), `forest` (single trees and forests), `ensemble` (bagging, AdaBoost), `boost` (gradient boosting).
- `file`: model files. `table`: CSV and LibSVM files, matching of columns. `search`: scaling, cross-validation, grid search.
- `cli/`: the command line. `examples/`: a program that uses the library. `tools/parity.py` writes `PARITY.md`. `capi/learn/`: the C interface, see below.

## Matrix backends and lent memory
- Models call matrix products, Cholesky, eigenvalues and SVD through the service `learn.la.Math`, and need `learn.Work` (`Tasks` and `Math`). None of them knows who does the work.
  `Math.Own` has our kernels: the choice of the library's tests, the command line and the examples. `capi/learn/blas.blood` calls the functions whose addresses come with a call of the C interface.
- The backend uses our own kernels for small work, where they are faster ([SPEED.md](SPEED.md) has the rule), for sides above 2^31-1, for input that is not finite, and if LAPACK reports a failure.
  BLAS is called from the calling thread only, never in our parallel pieces: `Math` cannot be captured there.
- Only `Math.Own` gives the same digits with any number of threads.
- Eigenvalues and SVD: reduction by reflections in blocks, then implicit QL or QR steps. Their rotations are recorded and applied to blocks of 64 columns in parallel.
- `Matrix.lend` is a matrix in the caller's memory. The view lives in fields of type `Option<[f64]>`, and Blood refuses to store such a value in a handle, so no model can keep it.
- NaN and infinity are looked for where the values are read anyway: in the result of a product (`model.linear`) or while a block is converted (`Trees.fill_block`), and in a pass of its own only when something was found.

## Two kinds of trees
- **CART trees** (`grow`) sort the values of a feature in every node and search all thresholds by impurity. In sparse columns, all zeros of a node are one entry: its sums are those of the node
  minus the stored entries, so a node costs as much as its stored values. The absolute error needs medians and looks at every row.
- **Boosted trees** (`boost`) are grown by orge from gradients and hessians on bin numbers: for `GradientBoosting*` a bin for every distinct value, for `HistGradientBoosting*` scikit-learn's bins.
  It calls `orge.single.grow` for each tree and reads every row's leaf from the grower's segments. This file has the losses, start values (or another model, `init`), leaf values, stopping, and cuts nodes that scikit-learn would not have split. Gradients are scaled by powers of 2, which change no digits.
  A least number of rows per leaf costs nothing if all hessians are equal. Otherwise orge counts the rows of the best split (`min_child_rows`).
  orge counts rows with a gradient or a hessian, so a row that takes part and has neither gets the smallest number there is as its gradient.

- **Prediction** converts blocks of 512 rows to single precision and passes 8 rows at a time through a tree. Without categories a step has no branch.
- A node with random thresholds on dense numbers finds its splits from the smallest and largest value and sums on both sides, without sorting (`Grower.try_direct`).

## C interface (`capi/learn/`)
The functions `ol_*`. `blood build orge-c --emit cdylib --emit-header FILE` builds them together with `orge_*`; the Python package uses that library. `blood build orge_c` builds `orge_*` alone.
Both are in one package because blood exports only the functions of the package or namespace that it builds, not those of its dependencies.

- `ol_data` makes a handle for targets, weights, start values and folds, and `ol_data_set` copies them into it. The features are lent to each call: `ol_fit_lent`, `ol_ask_lent`, `ol_predict_lent`, `ol_score_lent`.
  They belong to the caller, who keeps them alive and unchanged until the call returns. Blood only reads them and keeps no reference. The functions without `_lent` copy the features into a handle instead.
- Every array and text is a pointer and a length. Features: `f64` values, `u64` row pointers, `u32` columns, C order, no gaps; dense if both `indptr` and `indices` are empty.
- `backend` goes with every call: no addresses for our own kernels, or 6 addresses in this order: `dsyrk`, `dgemm`, `dgemv`, `dpotrf`, `dsyevd`, `dgesdd`, with 32-bit integers. There is no global setting.
  The caller checks that the functions have these signatures, because a wrong address crashes the process (`_addresses` in `python/src/orge/_backend.py` does), and sets the number of the library's threads.
- NaN and infinity: Blood reports them where it reads the values, and the Python package turns that into scikit-learn's error (`_heard` in `python/src/orge/_estimator.py`). Trees take NaN as a missing value and do not complain,
  so the caller must check for an estimator over trees that refuses NaN, such as AdaBoost.

## Rules
- All computing is in f64. With `Math.Own`, results do not depend on the number of threads: work is cut by fixed sizes, and partial sums are added in the order of the pieces.
- Invalid input returns an `orge.Error` with scikit-learn's wording where its tests look at it. Data, parameters and model files can be hostile: check sizes, indices and finiteness.
- Randomness comes from `orge.num.Mt19937` and the parameter `random_state`; it is not scikit-learn's stream.
- Code is original. A routine that follows scikit-learn's code closely says so in its doc comment and is listed in `../NOTICE`.

## scikit-learn's tests (`sktests/`)
They run against `orge.linear_model`, `orge.tree` and `orge.ensemble` in `python/src/orge`. The package converts types and shapes, validates input with scikit-learn's helpers, and raises exceptions. It never
computes a result, calls scikit-learn's solvers, or inherits a fitting or predicting method.

`plugin.py` puts the package's classes in the place of scikit-learn's before its unmodified test files are imported. `adapter.py` lists these classes and adds the few private attributes that only
scikit-learn's tests look at. `blood.py` chooses the matrix library and counts the calls. The scripts take the package from `python/src`. `$SK_PYTHON` is the Python to use, with scikit-learn 1.10.0, pandas and pytest; by default `.venv-sk` in the project's folder.

- `sktests/try.sh linear_model/tests/test_ridge.py` builds the package's library, runs a file and lists the failures; `NO_BUILD=1` skips the build.
- `ORGE_BACKEND` is `builtin`, `scipy` or the path of a library such as MKL's (the package itself calls them `builtin`, `auto` and `mkl`): `ORGE_BACKEND=scipy sktests/run.sh ours FILE`.
- `sktests/run.sh theirs FILE` runs the same file against scikit-learn itself.
- `sktests/expected.txt` has every test that does not pass, with its reason. `sktests/all.sh BACKEND` runs all files, `sktests/check.py BACKEND` compares with that list and counts per estimator.
  The logs are in `sktests/log/ours-BACKEND`, and every line names the library that was used. `check.py` fails if a log is missing, incomplete or older than the package, its library or the adapter.
- Did a test reach Blood? `blood.py` counts every training and prediction, with the estimator's name and the parameters that differ from their defaults. `plugin.py` sets the counts to zero before each
  test and writes them to `sktests/log/`. A test that passes without any training in Blood is "not applicable".
- `test_honest.py` replaces scikit-learn's solvers, tree builders, losses and the `fit` and `predict` of all its estimators by functions that raise, and trains ours. The same traps stop scikit-learn's.
- `test_looser.py` has our own version of each test that asks for equal random streams or private parts. `soft.sh` runs the listed tests with every check on its own, to see that no other failure hides behind the first.
- `test_refuse.py`: NaN, infinity and numbers too large for single precision are refused where scikit-learn refuses them, by every method that predicts.
- `compare_*.py` compare with scikit-learn over many data sets, parameters and seeds. `time.py` gives rough times.

## Adding an estimator
1. `src/NAME.blood`: `pub fn estimator(p, d) -> learn.model.Model needs { std.tasks.Tasks } fails { orge.Error }`. Linear models return `learn.model.regression(p, d, coef, intercept)`
   or a `Model.new` with `Body.Linear` and a `Link`, then `m.put(name, shape, values)` for other fitted attributes and `m.warnings.push(..)`. `least.blood` is the example.
2. A line in `learn.fit`; parameters are already in `registry`.
3. A class in `python/src/orge/`, written with `python/tools/signatures.py`, and its name in `__all__` of its module; `sktests/adapter.py` finds it there.
4. `tests/NAME_tests.blood`: optimality conditions, weights = repeated rows, dense = sparse, thread counts, invalid input.
