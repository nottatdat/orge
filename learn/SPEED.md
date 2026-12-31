# Speed of `learn/` against scikit-learn

The ratio of our time to that of scikit-learn 1.10.0, so below 1 is faster. Repeated runs differ, so up to 1.1 counts as equal; values above that are **bold** and explained below.

**How it was measured:** `sktests/time.py` gives both the same data, type, number of threads and stopping rule, and takes the best of 5 runs, fewer if they need more than 5 s together. The machine did nothing else.
One processor, a Ryzen 9 5950X with AVX2, in December 2026. Other processors, data and versions will give other numbers. "Builtin", "OpenBLAS" and "MKL" name our matrix library; scikit-learn used SciPy's OpenBLAS in all runs. Trees and boosting use none.

2 threads unless marked:

| model, data, parameters | fit: builtin | OpenBLAS | MKL | 1 thread: builtin | OpenBLAS | predict: builtin | OpenBLAS | 1 thread: builtin |
|---|---|---|---|---|---|---|---|---|
| LinearRegression 20000x50 | 0.17 | 0.17 | 0.20 | 0.21 | 0.20 | 0.43 | 0.53 | 0.41 |
| LinearRegression 2000x500 | 0.57 | 0.31 | 0.42 | 0.63 | 0.36 | 0.40 | 0.30 | 0.33 |
| LinearRegression 2000x100 positive=True | 0.23 | 0.23 | 0.28 | 0.28 | 0.26 | 0.94 | 1.01 | 0.94 |
| LinearRegression 20000x5000 sparse | 0.58 | 0.59 | 0.62 | 1.06 | 1.08 | **1.18** | **1.17** | **1.61** |
| Ridge 20000x50 | 0.57 | 0.58 | 0.57 | 0.83 | 0.75 | 0.59 | 0.68 | 0.64 |
| Ridge 20000x5000 sparse | 0.59 | 0.59 | 0.58 | 1.01 | 1.01 | **1.18** | **1.17** | **1.52** |
| Ridge 20000x50 solver=sag | 0.20 | 0.21 | 0.20 | 0.20 | 0.20 | 0.41 | 0.49 | 0.50 |
| Ridge 2000x500 solver=svd | 0.10 | 0.09 | 0.11 | 0.14 | 0.10 | 0.29 | 0.19 | 0.33 |
| RidgeCV 20000x50 | 0.65 | 0.72 | 0.71 | 0.71 | 0.63 | 0.29 | 0.38 | 0.42 |
| RidgeCV 2000x500 | **1.16** | 0.60 | 0.70 | 1.00 | 0.53 | 0.48 | 0.37 | 0.46 |
| RidgeClassifier 10000x30 | 0.47 | 0.50 | 0.50 | 0.50 | 0.50 | 0.88 | 0.87 | 0.96 |
| Lasso 20000x50 | 0.83 | 0.89 | 0.89 | 0.71 | 0.74 | 0.65 | 0.73 | 0.68 |
| Lasso 2000x500 alpha=0.1 | 0.78 | 0.79 | 0.76 | 0.74 | 0.78 | 0.69 | 0.54 | 0.59 |
| Lasso 20000x5000 sparse alpha=0.0001 | 0.09 | 0.09 | 0.09 | 0.10 | 0.10 | **1.70** | **1.80** | **2.06** |
| ElasticNet 20000x50 alpha=0.01 | 0.86 | 0.93 | 0.94 | 0.74 | 0.75 | 0.67 | 0.74 | 0.72 |
| LassoCV 20000x50 | 0.60 | 0.57 | 0.44 | 0.73 | 0.75 | 0.83 | 0.92 | 0.59 |
| LassoCV 2000x500 | 0.70 | 0.69 | 0.68 | 0.90 | 0.92 | 0.63 | 0.45 | 0.49 |
| ElasticNetCV 2000x500 | 0.89 | 0.84 | 0.83 | 0.96 | 0.96 | 0.56 | 0.48 | 0.60 |
| MultiTaskLasso 2000x500 | 0.84 | 0.85 | 0.85 | 0.95 | 0.86 | 0.44 | 0.81 | 0.37 |
| LogisticRegression 20000x50 | 0.40 | 0.43 | 0.66 | 0.53 | 0.54 | 0.67 | 0.68 | 0.71 |
| LogisticRegression 10000x30 | 0.65 | 0.71 | 0.68 | 0.89 | 0.88 | 0.94 | 0.92 | 0.93 |
| LogisticRegression 20000x5000 sparse | 0.40 | 0.40 | 0.39 | 0.62 | 0.62 | **1.12** | **1.12** | **1.44** |
| LogisticRegression 20000x50 solver=newton-cholesky | 0.50 | 0.52 | 0.58 | 0.64 | 0.58 | 0.64 | 0.74 | 0.68 |
| LogisticRegression 20000x50 solver=saga l1_ratio=1.0 alpha=0.001 | 0.20 | 0.21 | 0.21 | 0.20 | 0.20 | 0.68 | 0.72 | 0.73 |
| LogisticRegression 20000x50 solver=liblinear | 0.12 | 0.13 | 0.13 | 0.18 | 0.18 | 0.36 | 0.39 | 0.34 |
| LogisticRegressionCV 20000x50 | 0.21 | 0.16 | 0.28 | 0.43 | 0.44 | 0.80 | 0.75 | 0.85 |
| PoissonRegressor 20000x50 | 0.71 | 0.85 | 1.09 | 0.84 | 0.85 | 0.71 | 0.73 | 0.73 |
| GammaRegressor 20000x50 | 0.67 | 0.75 | **1.13** | 0.82 | 0.83 | 0.71 | 0.73 | 0.76 |
| SGDClassifier 20000x50 | 0.56 | 0.57 | 0.55 | 0.58 | 0.56 | 0.72 | 0.74 | 0.59 |
| SGDClassifier 20000x5000 sparse | 0.91 | 0.91 | 0.89 | 0.90 | 0.91 | **1.27** | **1.30** | **1.46** |
| SGDRegressor 20000x50 | 0.52 | 0.52 | 0.52 | 0.52 | 0.51 | 0.66 | 0.81 | 0.67 |
| Perceptron 20000x50 | 1.03 | 1.01 | 1.01 | 1.06 | 1.01 | 0.66 | 0.75 | 0.66 |
| HuberRegressor 20000x50 | 0.78 | 0.81 | 0.87 | **1.29** | **1.21** | 0.58 | 0.66 | 0.66 |
| QuantileRegressor 2000x20 alpha=0.01 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.53 | 0.61 | 0.53 |
| RANSACRegressor 20000x50 | 0.29 | 0.28 | 0.32 | 0.31 | 0.30 | 0.27 | 0.37 | 0.27 |
| TheilSenRegressor 2000x5 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 | 0.63 | 0.66 | 0.69 |
| BayesianRidge 20000x50 | 1.07 | **1.17** | 1.06 | 1.06 | **1.15** | 0.35 | 0.39 | 0.38 |
| ARDRegression 20000x50 | 0.08 | 0.08 | 0.12 | 0.10 | 0.09 | 0.35 | 0.39 | 0.31 |
| Lars 2000x500 | 0.26 | 0.23 | 0.25 | 0.29 | 0.26 | 0.41 | 0.29 | 0.33 |
| LassoLars 2000x500 | 0.65 | 0.58 | 0.72 | 0.86 | 0.66 | 0.51 | 0.33 | 0.46 |
| LassoLarsIC 20000x50 | 0.31 | 0.35 | 0.61 | 0.45 | 0.46 | 0.24 | 0.25 | 0.27 |
| LarsCV 20000x50 | 0.13 | 0.07 | 0.06 | 0.32 | 0.31 | 0.34 | 0.41 | 0.30 |
| LassoLarsCV 20000x50 | 0.07 | 0.12 | 0.06 | 0.32 | 0.31 | 0.35 | 0.41 | 0.31 |
| OrthogonalMatchingPursuit 2000x500 | 0.78 | 0.78 | 0.98 | **1.13** | 0.81 | 0.64 | 0.36 | 0.54 |
| OrthogonalMatchingPursuitCV 2000x500 | 0.16 | 0.17 | 0.18 | 0.80 | 0.77 | 0.74 | 0.55 | 0.50 |
| HistGradientBoostingClassifier 20000x50 | 0.81 |  |  | 0.73 |  | 0.56 |  | 0.57 |
| HistGradientBoostingRegressor 20000x50 | 0.77 |  |  | 0.75 |  | 0.49 |  | 0.50 |
| HistGradientBoostingClassifier 10000x30 max_iter=50 | 0.75 |  |  | 0.66 |  | 0.52 |  | 0.53 |
| HistGradientBoostingRegressor 20000x50 loss=poisson | 0.71 |  |  | 0.76 |  | 0.61 |  | 0.63 |
| HistGradientBoostingRegressor 20000x50 loss=gamma | 0.77 |  |  | 0.70 |  | 0.52 |  | 0.53 |
| HistGradientBoostingClassifier 75000x30 early_stopping=False | 0.94 |  |  | 0.91 |  | 0.51 |  | 0.51 |
| HistGradientBoostingClassifier 300000x30 early_stopping=False | 1.09 |  |  | 1.05 |  | 0.49 |  | 0.51 |
| DecisionTreeClassifier 20000x50 | 0.31 |  |  | 0.31 |  | 0.49 |  | 0.79 |
| DecisionTreeRegressor 20000x50 | 0.37 |  |  | 0.37 |  | 0.30 |  | 0.46 |
| DecisionTreeRegressor 5000x500 sparse | 0.96 |  |  | 0.97 |  | **1.14** |  | **2.18** |
| DecisionTreeRegressor 3000x50 criterion=absolute_error max_depth=6 | 0.67 |  |  | 0.67 |  | 0.77 |  | 0.76 |
| DecisionTreeClassifier 20000x50 max_leaf_nodes=50 | 0.24 |  |  | 0.24 |  | 0.60 |  | 0.89 |
| ExtraTreeClassifier 20000x50 | 0.79 |  |  | 0.78 |  | 0.47 |  | 0.82 |
| RandomForestClassifier 20000x50 n_estimators=50 | 0.34 |  |  | 0.34 |  | 0.43 |  | 0.54 |
| RandomForestRegressor 5000x50 n_estimators=50 | 0.43 |  |  | 0.43 |  | 0.29 |  | 0.50 |
| ExtraTreesClassifier 20000x50 n_estimators=50 | 0.60 |  |  | 0.61 |  | 0.50 |  | 0.58 |
| ExtraTreesRegressor 5000x50 n_estimators=50 | 0.45 |  |  | 0.45 |  | 0.40 |  | 0.57 |
| BaggingClassifier 20000x20 | 0.34 |  |  | 0.33 |  | 0.26 |  | 0.49 |
| AdaBoostClassifier 20000x50 | 0.19 |  |  | 0.19 |  | 0.20 |  | 0.38 |
| AdaBoostRegressor 5000x50 | 0.14 |  |  | 0.14 |  | 0.49 |  | 0.93 |
| GradientBoostingClassifier 20000x20 n_estimators=50 | 0.08 |  |  | 0.14 |  | 0.55 |  | 0.94 |
| GradientBoostingRegressor 20000x20 n_estimators=50 | 0.09 |  |  | 0.16 |  | 0.44 |  | 0.75 |

ElasticNet 20000x200 with `alpha=0.1` is not in the table: 20.2 ms here and 16.0 in scikit-learn with 3 threads (**1.26**). The reason is not known.

## Histogram boosting and threads
HistGradientBoostingClassifier on `make_classification(n, 30, n_informative=12)`, 100 iterations, `early_stopping=False`, `float64`; seconds, scikit-learn / ours:

| threads | 75,000 rows | ratio | 300,000 rows | ratio |
|---|---|---|---|---|
| 1 | 0.948 / 0.867 | 0.91 | 2.890 / 3.038 | 1.05 |
| 2 | 0.566 / 0.534 | 0.94 | 1.597 / 1.738 | 1.09 |
| 4 | 0.371 / 0.340 | 0.92 | 0.942 / 0.997 | 1.06 |
| 8 | 0.269 / 0.257 | 0.95 | 0.588 / 0.668 | **1.14** |

With 8 threads and 300,000 rows, about 90 ms of a fit are spent waiting in and between the 53 parallel sections of each tree: tasks of unequal length, and threads that must be woken. scikit-learn's threads spin between their sections. Ours sleep, so that they do not
disturb the program around them. At the lowest priority on a shared machine this costs more: in the idle scheduling class of Linux, the same fit took 1.1 s.

## Above 1.1, with reasons
Measured by calling the parts alone, unless "not explained" or "suspected".

| line | ratio | reason |
|---|---|---|
| prediction of linear models on sparse data | 1.12 to 1.8; 1 thread up to 2.1 | 0.05 to 0.3 ms per call. Ridge: SciPy's product alone takes 0.26 ms and scikit-learn's check 0.10; our call does both in 0.36 ms (1 thread 0.54), and Python around it adds 0.10. Lasso's `predict` in scikit-learn does not check sparse input at all; we refuse NaN there too |
| prediction with about 2000 rows or fewer | 1.1 to 1.3 | the whole call takes about 0.1 ms, most of it Python on both sides; we are 10 to 30 us slower |
| DecisionTreeRegressor, prediction, 5000x500 sparse | 1.14; 1 thread 2.18 | the tree is 885 levels deep, and our way through several rows at a time does not pay there. The same rows as a dense array take as long |
| RidgeCV 2000x500 and 200x500, builtin | 1.16; 1.73 | our eigenvalue routine takes 1.45 times as long as LAPACK's. With OpenBLAS 0.60 and 0.93 |
| BayesianRidge 20000x50, OpenBLAS | 1.17 | the same SVD of LAPACK is 13 of 18 ms on our side and 13 of 16 on theirs. Suspected for the rest: we keep a copy of the matrix in case LAPACK fails |
| LinearRegression 200x500 | 1.96; OpenBLAS 1.43 | we compute the full SVD (LAPACK alone 8.0 ms); scikit-learn's `gelsd` solves without the singular vectors (5.5 ms) |
| SGDClassifier 2000x5000 sparse | 2.2 | scikit-learn stops after 15.7 epochs, we after 45.8 (12 seeds); per epoch we need 96 us, they 138. On the same data as a dense array scikit-learn needs 47.6. Its running penalty for sparse rows misses columns (`WeightVector.add`), so the stopping rule sees another objective. Its objective at the end is 0.084, ours 0.033 |
| Perceptron 100000x50 | 1.75 | chance of one seed: over 12 seeds 10.9 epochs against our 10.4, 144 ms against 121 |
| HuberRegressor, 1 thread | 1.29; OpenBLAS 1.21 | not explained: 10 iterations on both sides. With 2 threads 0.78 |
| OrthogonalMatchingPursuit, 1 thread, builtin | 1.13 | not stable: 1.00 when repeated |
| GammaRegressor, MKL | 1.13 | not explained: 2.5 against 2.3 ms; 0.67 builtin, 0.75 OpenBLAS |
| HistGradientBoostingRegressor 100000x50 | 1.15 | suspected: the hessian is 1 for every row, and scikit-learn then leaves it out of the histograms, which orge does not |
| HistGradientBoostingClassifier 300000x30, 8 threads | 1.14 | waiting, see above |

## Which kernels do what
With a library such as OpenBLAS, operation, shape and threads decide whether it or our own code does the work. Measured call by call with SciPy's OpenBLAS: 317 shapes for each of 1, 2 and 3 threads, 200 to 100,000 rows and 5 to 1000 columns; best times.
What is not named here goes to the library once it has 20,000 multiplications to do.

| our kernels do | where | why |
|---|---|---|
| Gram matrix | below 16 columns; with several threads also below 100 columns from a million multiplications on | the library needs the centred rows copied first; the copy and its small blocks do not get faster with threads |
| `X'R`, and `X W` for several columns of `W` | from 500,000 values and 40 rows per column on; with one thread not `X'R` for several columns | OpenBLAS splits tall data badly: 100000x20 235 us, ours 109 us, 2 threads |
| SVD | at most 20 columns and at least 50 rows per column | 15 to 25 % faster |

Time over the faster of the two, geometric mean over the shapes. The rule was chosen on 1 and 3 threads; 2 threads were its test.

| operation | 1 thread: rule / library / ours | 2 threads | 3 threads |
|---|---|---|---|
| Gram, centred | 1.00 / 1.12 / 1.14 | 1.04 / 1.31 / 1.07 | 1.03 / 1.32 / 1.14 |
| Gram, not centred | 1.01 / 1.02 / 1.26 | 1.02 / 1.09 / 1.11 | 1.03 / 1.13 / 1.23 |
| `X'r` | 1.02 / 1.02 / 1.02 | 1.01 / 1.19 / 1.02 | 1.01 / 1.25 / 1.04 |
| `X'R`, 5 columns | 1.05 / 1.04 / 1.10 | 1.05 / 1.19 / 1.04 | 1.07 / 1.16 / 1.11 |
| `X w` | 1.01 / 1.00 / 1.05 | 1.03 / 1.03 / 1.07 | 1.05 / 1.05 / 1.11 |
| `X W`, 5 columns | 1.17 / 1.28 / 1.05 | 1.07 / 1.29 / 1.04 | 1.07 / 1.32 / 1.09 |
| Cholesky | 1.01 / 1.01 / 1.39 | 1.00 / 1.00 / 1.47 | 1.01 / 1.01 / 1.55 |
| eigenvalues and vectors | 1.03 / 1.00 / 1.45 | 1.02 / 1.00 / 1.45 | 1.02 / 1.00 / 1.53 |
| SVD | 1.02 / 1.07 / 1.26 | 1.02 / 1.06 / 1.21 | 1.01 / 1.05 / 1.28 |

The limits hold for that processor and OpenBLAS. MKL, AVX-512 and other processors may have others.
