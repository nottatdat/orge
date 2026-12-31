# Parity with scikit-learn 1.10.0

Made by `tools/parity.py`; do not edit by hand. 643 parameters of 56 estimators and functions:
539 done, 26 partial, 38 missing, 40 excluded.

- **done**: works, and a test or comparison proves it. **partial**: works except for what the last column says. **missing**: has no effect or gives an error.
  **excluded**: deprecated in scikit-learn or a matter of Python.
- `compare_params` is `sktests/compare_params.py`: the parameter with another value than its default, against scikit-learn. `sktests` are scikit-learn's own tests that train with this
  parameter in Blood and pass; those that fail are in `sktests/expected.txt`, each with its reason. `tests/` are our own.

## Everywhere
- Random methods have their own random stream. The same seed gives other draws than in scikit-learn; quality is compared over seeds.
- Of several convergence warnings of one fit, only the first is kept.
- Python's metadata routing, callbacks, `set_output`, joblib backends and the array API do not exist in Blood; `../python/README.md` says what the package adds.
- LibSVM files are read with single precision (orge's reader).

## Excluded
Kernel SVM, LinearSVC, nearest neighbours, naive Bayes, LDA and QDA, neural networks, Gaussian processes, isolation forest, `SGDOneClassSVM`, `RandomTreesEmbedding`, stacking and voting,
GPU and several machines.

## Least squares, ridge

### LinearRegression

`positive=True`: an exact active set method where scikit-learn uses scipy's `nnls`.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_fit_intercept and 10 more |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| tol | 1e-06 | done | compare_params: `tol=0.001`; sktests: test_estimators and 1 more |  |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| positive | False | done | compare_params: `positive=True`; sktests: test_linear_regression_positive and 4 more |  |

### Ridge

`solver=svd` takes the Cholesky factor if the condition is surely below 1e6, and the SVD otherwise. `solver=lbfgs` (with `positive`) is an exact active set method.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alpha | 1.0 | done | compare_params: `alpha=7.0`; sktests: test_ridge_vs_lstsq and 32 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_ridge_vs_lstsq and 20 more |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| max_iter | None | done | compare_params: `max_iter=3000`; sktests: test_sparse_cg_max_iter and 11 more |  |
| tol | 0.0001 | done | compare_params: `tol=1e-09`; sktests: test_ridge_regression and 25 more |  |
| solver | auto | done | compare_params: `solver=svd` and 5 more; sktests: test_solver_consistency and 34 more |  |
| positive | False | done | compare_params: `positive=True`; sktests: test_positive_ridge_loss and 9 more |  |
| random_state | None | done | sktests: test_ridge_vs_lstsq and 40 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |

### RidgeCV

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alphas | (0.1, 1.0, 10.0) | done | compare_params: `alphas=[0.5, 3.0]`; sktests: test_ridgecv_int_alphas and 9 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_ridge_gcv_sample_weights and 3 more |  |
| scoring | None | partial | compare_params: `scoring=neg_mean_absolute_error`; sktests: test_ridge_loo_cv_asym_scoring and 7 more | no Python function as scorer: use a named scorer, or write a loop over `learn.folds` in Blood |
| cv | None | done | compare_params: `cv=3`; sktests: test_ridgecv_alphas_zero and 5 more |  |
| gcv_mode | None | done | compare_params: `gcv_mode=svd` and 1 more; sktests: test_ridge_gcv_sample_weights and 4 more |  |
| store_cv_results | False | done | compare_params: `store_cv_results=True`; sktests: test_ridgecv_store_cv_results and 5 more |  |
| alpha_per_target | False | done | compare_params: `alpha_per_target=True`; sktests: test_ridge_cv_individual_penalties |  |

### RidgeClassifier

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alpha | 1.0 | done | compare_params: `alpha=50.0`; sktests: test_model_pipeline_same_dense_and_sparse |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False` |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| max_iter | None | done | compare_params: `max_iter=3000`; sktests: test_estimators |  |
| tol | 0.0001 | done | compare_params: `tol=1e-09` |  |
| class_weight | None | done | compare_params: `class_weight=balanced`; sktests: test_class_weights and 2 more |  |
| solver | auto | done | compare_params: `solver=svd` and 1 more; sktests: test_estimators and 1 more |  |
| positive | False | done | compare_params: `positive=True` |  |
| random_state | None | done | sktests: test_ridgeclassifier_multilabel and 5 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |

### RidgeClassifierCV

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alphas | (0.1, 1.0, 10.0) | done | compare_params: `alphas=[5.0, 300.0]`; sktests: test_ridgecv_alphas_zero and 3 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_regularization_limits_ridge_classifier_gcv |  |
| scoring | None | partial | compare_params: `scoring=accuracy`; sktests: test_ridge_classifier_with_scoring and 1 more | no Python function as scorer: use a named scorer, or write a loop over `learn.folds` in Blood. With two classes, scikit-learn scores the argmax of one column, so all rows get class 0; ours scores the predictions |
| cv | None | done | compare_params: `cv=3`; sktests: test_ridgecv_alphas_zero and 2 more |  |
| class_weight | None | done | compare_params: `class_weight=balanced`; sktests: test_class_weights_cv and 2 more |  |
| store_cv_results | False | done | compare_params: `store_cv_results=True`; sktests: test_ridge_classifier_cv_store_cv_results |  |


## Lasso and elastic net

### Lasso

Sparse data converge along a slightly other way than dense data; both meet the duality gap. Lasso path attributes of several targets are stored as `name.0`, `name.1`, ... in Blood.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alpha | 1.0 | done | compare_params: `alpha=0.7`; sktests: test_lasso_alpha_warning and 15 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_lasso_dual_gap and 9 more |  |
| precompute | False | done | compare_params: `precompute=True`; sktests: test_lasso_positive_constraint and 1 more |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| max_iter | 1000 | done | compare_params: `max_iter=50000`; sktests: test_estimators and 2 more |  |
| tol | 0.0001 | done | compare_params: `tol=1e-08`; sktests: test_lasso_lars_vs_lasso_cd and 9 more |  |
| warm_start | False | done | test_looser: test_warm_start_from_the_solution | `Data.init` in Blood |
| positive | False | done | compare_params: `positive=True`; sktests: test_lasso_positive_constraint and 1 more |  |
| random_state | None | done | sktests: test_lasso_toy and 19 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| selection | cyclic | done | compare_params: `selection=random` | `random` draws its own stream; the optimum is the same |

### LassoCV

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| eps | 0.001 | done | compare_params: `eps=0.05`; sktests: test_lasso_cv_positive_constraint and 1 more |  |
| alphas | 100 | done | compare_params: `alphas=9`; sktests: test_sparse_input_dtype_enet_and_lassocv and 4 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_sparse_dense_equality and 1 more |  |
| precompute | auto | done | compare_params: `precompute=True` and 1 more; sktests: test_lasso_cv and 1 more |  |
| max_iter | 1000 | done | compare_params: `max_iter=50000`; sktests: test_lasso_cv and 4 more |  |
| tol | 0.0001 | done | compare_params: `tol=1e-08`; sktests: test_sparse_dense_equality and 4 more |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| cv | None | done | compare_params: `cv=3`; sktests: test_lasso_cv and 5 more |  |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| positive | False | done | compare_params: `positive=True`; sktests: test_lasso_cv_positive_constraint |  |
| random_state | None | done | sktests: test_sparse_input_dtype_enet_and_lassocv and 12 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| selection | cyclic | done | compare_params: `selection=random` | `random` draws its own stream; the optimum is the same |

### ElasticNet

`alpha=0` with `positive=True` never converges in scikit-learn if a coefficient ends at 0; ours stops.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alpha | 1.0 | done | compare_params: `alpha=0.7`; sktests: test_enet_alpha_max and 22 more |  |
| l1_ratio | 0.5 | done | compare_params: `l1_ratio=0.9`; sktests: test_elasticnet_convergence and 9 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_elasticnet_convergence and 6 more |  |
| precompute | False | done | compare_params: `precompute=True`; sktests: test_elasticnet_precompute_gram and 8 more |  |
| max_iter | 1000 | done | compare_params: `max_iter=50000`; sktests: test_enet_toy and 3 more |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| tol | 0.0001 | done | compare_params: `tol=1e-08`; sktests: test_enet_alpha_max and 10 more |  |
| warm_start | False | done | sktests: test_warm_start, test_warm_start_convergence; test_looser: test_warm_start_from_the_solution | `Data.init` in Blood |
| positive | False | done | compare_params: `positive=True`; sktests: test_enet_positive_constraint and 2 more |  |
| random_state | None | done | sktests: test_elasticnet_convergence and 30 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| selection | cyclic | done | compare_params: `selection=random`; sktests: test_random_descent | `random` draws its own stream; the optimum is the same |

### ElasticNetCV

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| l1_ratio | 0.5 | done | compare_params: `l1_ratio=0.9`; sktests: test_enet_l1_ratio and 4 more |  |
| eps | 0.001 | done | compare_params: `eps=0.05`; sktests: test_enet_path and 3 more |  |
| alphas | 100 | done | compare_params: `alphas=9`; sktests: test_enet_path and 8 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_enet_alpha_max and 4 more |  |
| precompute | auto | done | compare_params: `precompute=True` and 1 more; sktests: test_enet_path and 1 more |  |
| max_iter | 1000 | done | compare_params: `max_iter=50000`; sktests: test_enet_path and 5 more |  |
| tol | 0.0001 | done | compare_params: `tol=1e-08`; sktests: test_sparse_dense_equality and 5 more |  |
| cv | None | done | compare_params: `cv=3`; sktests: test_enet_cv_grid_search and 6 more |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| positive | False | done | compare_params: `positive=True`; sktests: test_enet_cv_positive_constraint and 1 more |  |
| random_state | None | done | sktests: test_enet_path and 16 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| selection | cyclic | done | compare_params: `selection=random` | `random` draws its own stream; the optimum is the same |

### MultiTaskLasso

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alpha | 1.0 | done | compare_params: `alpha=0.7`; sktests: test_estimators and 4 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False` |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| max_iter | 1000 | done | compare_params: `max_iter=50000`; sktests: test_estimators and 2 more |  |
| tol | 0.0001 | done | compare_params: `tol=1e-08`; sktests: test_multi_task_lasso_and_enet and 2 more |  |
| warm_start | False | done | sktests: test_warm_start_multitask_lasso; test_looser: test_warm_start_from_the_solution | `Data.init` in Blood |
| random_state | None | done | sktests: test_estimators and 4 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| selection | cyclic | done | compare_params: `selection=random` | `random` draws its own stream; the optimum is the same |

### MultiTaskLassoCV

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| eps | 0.001 | done | compare_params: `eps=0.05`; sktests: test_1d_multioutput_lasso_and_multitask_lasso_cv |  |
| alphas | 100 | done | compare_params: `alphas=9`; sktests: test_uniform_targets and 4 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_enet_cv_sample_weight_consistency |  |
| max_iter | 1000 | done | compare_params: `max_iter=50000`; sktests: test_estimators and 2 more |  |
| tol | 0.0001 | done | compare_params: `tol=1e-08`; sktests: test_multi_task_lasso_cv_dtype and 3 more |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| cv | None | done | compare_params: `cv=3`; sktests: test_multitask_enet_and_lasso_cv and 2 more |  |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| random_state | None | done | sktests: test_estimators and 7 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| selection | cyclic | done | compare_params: `selection=random` | `random` draws its own stream; the optimum is the same |

### MultiTaskElasticNet

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alpha | 1.0 | done | compare_params: `alpha=0.7`; sktests: test_enet_alpha_max and 6 more |  |
| l1_ratio | 0.5 | done | compare_params: `l1_ratio=0.9`; sktests: test_enet_cv_grid_search and 1 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_enet_alpha_max and 2 more |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| max_iter | 1000 | done | compare_params: `max_iter=50000`; sktests: test_estimators and 2 more |  |
| tol | 0.0001 | done | compare_params: `tol=1e-08`; sktests: test_enet_alpha_max and 4 more |  |
| warm_start | False | done | test_looser: test_warm_start_from_the_solution | `Data.init` in Blood |
| random_state | None | done | sktests: test_estimators and 8 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| selection | cyclic | done | compare_params: `selection=random`; sktests: test_random_descent | `random` draws its own stream; the optimum is the same |

### MultiTaskElasticNetCV

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| l1_ratio | 0.5 | done | compare_params: `l1_ratio=0.9`; sktests: test_enet_l1_ratio and 5 more |  |
| eps | 0.001 | done | compare_params: `eps=0.05`; sktests: test_enet_path and 2 more |  |
| alphas | 100 | done | compare_params: `alphas=9`; sktests: test_enet_path and 7 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_enet_alpha_max and 2 more |  |
| max_iter | 1000 | done | compare_params: `max_iter=50000`; sktests: test_enet_path and 3 more |  |
| tol | 0.0001 | done | compare_params: `tol=1e-08`; sktests: test_multitask_enet_and_lasso_cv and 3 more |  |
| cv | None | done | compare_params: `cv=3`; sktests: test_enet_cv_grid_search and 5 more |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| random_state | None | done | sktests: test_enet_path and 11 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| selection | cyclic | done | compare_params: `selection=random` | `random` draws its own stream; the optimum is the same |

### lasso_path

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| eps | 0.001 | done | test_looser: test_path_functions |  |
| n_alphas | deprecated | excluded |  | deprecated in 1.10; `alphas` takes a number |
| alphas | warn | done | sktests: test_path_function_deprecated_n_alphas and 2 more |  |
| precompute | auto | done | test_looser: test_path_functions |  |
| Xy | None | partial | sktests: the path tests that pass `Xy` | a ready product of X and y is used by the `_gram` functions; the others compute it again. The result is the same |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| coef_init | None | done | tests/cd_tests: screening and warm starts do not change the solution | `Data.init` in Blood |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |
| positive | False | done | sktests: test_enet_path_positive |  |
| params |  | done | sktests: test_enet_path_check_input_false and others | `max_iter`, `tol`, `selection`, `random_state`: as for ElasticNet |

### enet_path

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| l1_ratio | 0.5 | done | test_looser: test_path_functions |  |
| eps | 0.001 | done | test_looser: test_path_functions |  |
| n_alphas | deprecated | excluded |  | deprecated in 1.10; `alphas` takes a number |
| alphas | warn | done | sktests: test_path_function_deprecated_n_alphas and 2 more |  |
| precompute | auto | done | sktests: test_enet_path_check_input_false and 1 more |  |
| Xy | None | partial | sktests: the path tests that pass `Xy` | a ready product of X and y is used by the `_gram` functions; the others compute it again. The result is the same |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| coef_init | None | done | tests/cd_tests: screening and warm starts do not change the solution | `Data.init` in Blood |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |
| positive | False | done | sktests: test_enet_path_positive |  |
| check_input | True | excluded |  | input is always checked |
| params |  | done | sktests: test_enet_path_check_input_false and others | `max_iter`, `tol`, `selection`, `random_state`: as for ElasticNet |


## LARS and matching pursuit

### Lars

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_lars_add_features and 1 more |  |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |
| precompute | auto | done | compare_params: `precompute=True` and 1 more; sktests: test_lars_precompute | a Gram matrix of data that are not centred, with an intercept, gives wrong results in scikit-learn without a word |
| n_nonzero_coefs | 500 | done | compare_params: `n_nonzero_coefs=4`; sktests: test_lars_n_nonzero_coefs |  |
| eps | 2.220446049250313e-16 | done | compare_params: `eps=1e-12` |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| fit_path | True | done | compare_params: `fit_path=False` |  |
| jitter | None | done | test_looser: test_jitter_changes_little | own random stream |
| random_state | None | done | sktests: test_lars_precompute and 6 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |

### LarsCV

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| fit_intercept | True | done | compare_params: `fit_intercept=False` |  |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |
| max_iter | 500 | done | compare_params: `max_iter=5`; sktests: test_estimators |  |
| precompute | auto | done | compare_params: `precompute=True` and 1 more; sktests: test_lars_precompute |  |
| cv | None | done | compare_params: `cv=3`; sktests: test_estimators |  |
| max_n_alphas | 1000 | done | compare_params: `max_n_alphas=20` |  |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| eps | 2.220446049250313e-16 | done | compare_params: `eps=1e-12` |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |

### LassoLars

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alpha | 1.0 | done | compare_params: `alpha=0.5`; sktests: test_estimators and 8 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_multitarget and 3 more |  |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |
| precompute | auto | done | compare_params: `precompute=True` and 1 more |  |
| max_iter | 500 | done | compare_params: `max_iter=5`; sktests: test_estimators |  |
| eps | 2.220446049250313e-16 | done | compare_params: `eps=1e-12` |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| fit_path | True | done | compare_params: `fit_path=False` | scikit-learn's `coef_` has the shape (1, p) with False; ours has (p,) |
| positive | False | done | compare_params: `positive=True`; sktests: test_lasso_lars_vs_lasso_cd_positive and 1 more |  |
| jitter | None | done | test_looser: test_jitter_changes_little | own random stream |
| random_state | None | done | sktests: test_estimators and 11 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |

### LassoLarsCV

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_estimatorclasses_positive_constraint |  |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |
| max_iter | 500 | done | compare_params: `max_iter=5`; sktests: test_lars_cv_max_iter and 4 more |  |
| precompute | auto | done | compare_params: `precompute=True` and 1 more |  |
| cv | None | done | compare_params: `cv=3`; sktests: test_lasso_cv and 2 more |  |
| max_n_alphas | 1000 | done | compare_params: `max_n_alphas=20` |  |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| eps | 2.220446049250313e-16 | done | compare_params: `eps=1e-12` |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| positive | False | done | compare_params: `positive=True`; sktests: test_estimatorclasses_positive_constraint | scikit-learn's path misses the optimum by up to 1%; ours equals coordinate descent |

### LassoLarsIC

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| criterion | aic | done | compare_params: `criterion=bic`; sktests: test_lassolarsic_alpha_selection and 1 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_lassolarsic_noise_variance and 1 more |  |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |
| precompute | auto | done | compare_params: `precompute=True` and 1 more; sktests: test_lars_precompute and 2 more |  |
| max_iter | 500 | done | compare_params: `max_iter=5`; sktests: test_estimators |  |
| eps | 2.220446049250313e-16 | done | compare_params: `eps=1e-12` |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| positive | False | done | compare_params: `positive=True`; sktests: test_estimatorclasses_positive_constraint |  |
| noise_variance | None | done | compare_params: `noise_variance=0.5`; sktests: test_lassolarsic_noise_variance and 1 more |  |

### lars_path

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| Xy | None | partial | sktests: the path tests that pass `Xy` | a ready product of X and y is used by the `_gram` functions; the others compute it again. The result is the same |
| max_iter | 500 | done | test_looser: test_path_functions |  |
| alpha_min | 0 | done | sktests: test_lars_path_readonly_data and 17 more |  |
| method | lar | done | sktests: test_lars_path_gram_equivalent and 11 more | `lar` is wrong in scikit-learn after a coefficient changes its sign, and when two features arrive together |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| eps | 2.220446049250313e-16 | done | test_looser: test_path_functions |  |
| copy_Gram | True | excluded |  | nothing is ever changed in place, as with the value True |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| positive | False | done | sktests: test_lars_path_positive_constraint and 1 more |  |

### lars_path_gram

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| Xy |  | partial | sktests: the path tests that pass `Xy` | a ready product of X and y is used by the `_gram` functions; the others compute it again. The result is the same |
| max_iter | 500 | done | test_looser: test_path_functions |  |
| alpha_min | 0 | done | sktests: test_lars_path_gram_equivalent |  |
| method | lar | done | sktests: test_lars_path_gram_equivalent |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| eps | 2.220446049250313e-16 | done | test_looser: test_path_functions |  |
| copy_Gram | True | excluded |  | nothing is ever changed in place, as with the value True |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| positive | False | done | test_looser: test_positive_path_from_products | scikit-learn's last step can miss the optimum |

### OrthogonalMatchingPursuit

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| n_nonzero_coefs | None | done | compare_params: `n_nonzero_coefs=5`; sktests: test_estimator_n_nonzero_coefs and 3 more |  |
| tol | None | done | compare_params: `tol=30.0`; sktests: test_estimator_n_nonzero_coefs |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_omp_cv and 1 more |  |
| precompute | auto | done | compare_params: `precompute=True` and 1 more |  |

### OrthogonalMatchingPursuitCV

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| copy | True | excluded |  | nothing is ever changed in place, as with the value True |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_omp_cv |  |
| max_iter | None | done | compare_params: `max_iter=3`; sktests: test_omp_cv |  |
| cv | None | done | compare_params: `cv=3`; sktests: test_estimators |  |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |

### orthogonal_mp

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| n_nonzero_coefs | None | done | sktests: test_n_nonzero_coefs and 10 more |  |
| tol | None | done | sktests: test_tol and 2 more |  |
| precompute | False | done | sktests: test_tol and 5 more |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |

### orthogonal_mp_gram

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| Xy |  | partial | sktests: the path tests that pass `Xy` | a ready product of X and y is used by the `_gram` functions; the others compute it again. The result is the same |
| n_nonzero_coefs | None | done | sktests: test_orthogonal_mp_gram_readonly and 6 more |  |
| tol | None | done | test_looser: test_path_functions |  |
| norms_squared | None | done | test_looser: test_path_functions | scikit-learn writes into the caller's array |
| copy_Gram | True | excluded |  | nothing is ever changed in place, as with the value True |
| copy_Xy | True | excluded |  | nothing is ever changed in place, as with the value True |


## Logistic and generalized linear regression

### LogisticRegression

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alpha | 1.0 | done | compare_params: `alpha=0.01`; sktests: test_equivalence_of_default_C_and_alpha and 40 more |  |
| C | deprecated | excluded |  | deprecated in 1.10; Blood takes `alpha` = 1/C, the Python package converts |
| l1_ratio | 0.0 | done | compare_params: `l1_ratio=0.5 solver=saga`; sktests: test_LogisticRegression_elastic_net_objective and 14 more |  |
| dual | deprecated | excluded |  | deprecated in 1.10; it chooses a way to the same optimum |
| tol | 0.0001 | done | compare_params: `tol=1e-06`; sktests: test_LogisticRegressionCV_on_folds and 31 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_LogisticRegression_elastic_net_objective and 19 more |  |
| intercept_scaling | deprecated | excluded |  | deprecated in 1.10; liblinear alone needs it, since it penalizes the intercept. Ours does not |
| class_weight | None | done | compare_params: `class_weight=balanced`; sktests: test_binary_classifier_class_weight and 6 more |  |
| random_state | None | done | sktests: test_LogisticRegressionCV_on_folds and 42 more | own random stream (saga, sag); the optimum is the same |
| solver | auto | done | compare_params: `solver=lbfgs` and 4 more; sktests: test_check_solver_option and 50 more |  |
| max_iter | 100 | done | compare_params: `max_iter=3000`; sktests: test_max_iter and 29 more |  |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| warm_start | False | done | sktests: test_warm_start, test_warm_start_converge_LR; test_looser: test_warm_start_from_the_solution | `Data.init` in Blood |

### LogisticRegressionCV

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alphas | 10 | done | compare_params: `alphas=4` and 1 more; sktests: test_LogisticRegressionCV_no_refit and 16 more |  |
| Cs | deprecated | excluded |  | deprecated in 1.10; Blood takes `alphas`, the Python package converts |
| l1_ratios | (0.0,) | done | compare_params: `l1_ratios=(0.2, 0.8) solver=saga`; sktests: test_LogisticRegressionCV_no_refit and 6 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_logistic_cv and 3 more |  |
| cv | None | done | compare_params: `cv=3`; sktests: test_logistic_cv and 5 more |  |
| dual | deprecated | excluded |  | deprecated in 1.10; it chooses a way to the same optimum |
| scoring | warn | partial | compare_params: `scoring=accuracy` and 1 more; sktests: test_LogisticRegressionCV_no_refit and 21 more | no Python function as scorer: use a named scorer, or write a loop over `learn.folds` in Blood |
| solver | auto | done | compare_params: `solver=newton-cholesky`; sktests: test_check_solver_option and 19 more |  |
| tol | 0.0001 | done | compare_params: `tol=1e-07`; sktests: test_LogisticRegressionCV_no_refit and 14 more |  |
| max_iter | 100 | done | compare_params: `max_iter=3000`; sktests: test_estimators and 7 more |  |
| class_weight | None | done | compare_params: `class_weight=balanced`; sktests: test_logistic_regressioncv_class_weights and 1 more |  |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| refit | True | done | compare_params: `refit=False`; sktests: test_LogisticRegressionCV_no_refit and 1 more |  |
| intercept_scaling | deprecated | excluded |  | deprecated in 1.10; liblinear alone needs it, since it penalizes the intercept. Ours does not |
| random_state | None | done | sktests: test_LogisticRegressionCV_on_folds and 20 more | own random stream (saga, sag); the optimum is the same |
| use_legacy_attributes | deprecated | excluded |  | deprecated in 1.10; only the new form of the attributes |

### PoissonRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alpha | 1.0 | done | compare_params: `alpha=0.1`; sktests: test_estimators and 13 more |  |
| l1_ratio | 0.0 | done | compare_params: `l1_ratio=0.5 alpha=0.1 solver=newton-cd`; sktests: test_solver_auto and 1 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_warm_start and 8 more |  |
| solver | auto | done | compare_params: `solver=newton-cholesky`; sktests: test_linalg_warning_with_newton_solver and 12 more |  |
| max_iter | 100 | done | compare_params: `max_iter=5000`; sktests: test_estimators and 8 more |  |
| tol | 0.0001 | done | compare_params: `tol=1e-08`; sktests: test_warm_start and 10 more |  |
| warm_start | False | done | sktests: test_warm_start; test_looser: test_warm_start_from_the_solution | `Data.init` in Blood |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |

### GammaRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| alpha | 1.0 | done | compare_params: `alpha=0.1`; sktests: test_estimators and 9 more |  |
| l1_ratio | 0.0 | done | compare_params: `l1_ratio=0.5 alpha=0.1 solver=newton-cd` |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_glm_regression and 7 more |  |
| solver | auto | done | compare_params: `solver=newton-cholesky`; sktests: test_estimators and 8 more |  |
| max_iter | 100 | done | compare_params: `max_iter=5000`; sktests: test_estimators and 6 more |  |
| tol | 0.0001 | done | compare_params: `tol=1e-08`; sktests: test_glm_regression and 6 more |  |
| warm_start | False | done | test_looser: test_warm_start_from_the_solution | `Data.init` in Blood |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |

### TweedieRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| power | 0.0 | done | compare_params: `power=1.5` and 1 more; sktests: test_tweedie_score and 11 more |  |
| alpha | 1.0 | done | compare_params: `alpha=0.1`; sktests: test_estimators and 7 more |  |
| l1_ratio | 0.0 | done | compare_params: `l1_ratio=0.5 alpha=0.1 solver=newton-cd` |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_glm_regression and 6 more |  |
| link | auto | done | compare_params: `link=log`; sktests: test_tweedie_link_argument and 2 more |  |
| solver | auto | done | compare_params: `solver=newton-cholesky`; sktests: test_estimators and 7 more |  |
| max_iter | 100 | done | compare_params: `max_iter=5000`; sktests: test_estimators and 6 more |  |
| tol | 0.0001 | done | compare_params: `tol=1e-08`; sktests: test_glm_regression and 6 more |  |
| warm_start | False | done | test_looser: test_warm_start_from_the_solution | `Data.init` in Blood |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |


## Stochastic gradient descent

### SGDClassifier

Passive-aggressive models are `learning_rate=pa1` or `pa2`, as scikit-learn 1.10 itself advises. The stopping rule uses the norm of sparse data with the intercept; scikit-learn leaves a part out.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| loss | hinge | done | compare_params: `loss=log_loss` and 5 more; sktests: test_regression_losses and 9 more |  |
| penalty | l2 | done | compare_params: `penalty=l1` and 2 more; sktests: test_sgd_failing_penalty_validation and 7 more |  |
| alpha | 0.0001 | done | compare_params: `alpha=0.01`; sktests: test_clone and 30 more |  |
| l1_ratio | 0.15 | done | compare_params: `l1_ratio=0.7 penalty=elasticnet`; sktests: test_l1_ratio and 4 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_sgd_l1 and 3 more |  |
| max_iter | 1000 | done | compare_params: `max_iter=7`; sktests: test_clone and 43 more |  |
| tol | 0.001 | done | compare_params: `tol=0.1`; sktests: test_tol_parameter and 49 more |  |
| shuffle | True | done | compare_params: `shuffle=False`; sktests: test_sgd_l1 and 12 more |  |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| epsilon | 0.1 | done | compare_params: `epsilon=0.5 loss=huber` |  |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| random_state | None | done | sktests: test_sgd_random_state and 47 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| learning_rate | optimal | done | compare_params: `learning_rate=constant eta0=0.05` and 3 more; sktests: test_learning_rate_PA_raises and 9 more |  |
| eta0 | 0.01 | done | compare_params: `eta0=0.05`; sktests: test_regression_losses and 6 more |  |
| power_t | 0.5 | done | compare_params: `power_t=0.4 learning_rate=invscaling` |  |
| early_stopping | False | done | compare_params: `early_stopping=True`; sktests: test_early_stopping and 5 more | scikit-learn scores the held-out rows with weights that lack their scale factor, so it stops about 2 epochs early. Scores agree over 700 seeds |
| validation_fraction | 0.1 | done | compare_params: `validation_fraction=0.3 early_stopping=True`; sktests: test_sgd_error_on_zero_validation_weight and 1 more |  |
| n_iter_no_change | 5 | done | compare_params: `n_iter_no_change=2 early_stopping=True`; sktests: test_n_iter_no_change and 3 more |  |
| class_weight | None | done | compare_params: `class_weight=balanced`; sktests: test_class_weights and 5 more |  |
| warm_start | False | done | sktests: test_warm_start, test_warm_start_multiclass; test_looser: test_warm_start_goes_on | `Data.init` in Blood |
| average | False | done | compare_params: `average=True`; sktests: test_sgd_multiclass_average and 5 more | with an L1 penalty, and with `early_stopping`, scikit-learn's averages are wrong; ours are the mean of the coefficients |

### SGDRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| loss | squared_error | done | compare_params: `loss=huber` and 2 more; sktests: test_sgd_huber_fit and 3 more |  |
| penalty | l2 | done | compare_params: `penalty=l1` and 2 more; sktests: test_sgd_failing_penalty_validation and 4 more |  |
| alpha | 0.0001 | done | compare_params: `alpha=0.01`; sktests: test_clone and 14 more |  |
| l1_ratio | 0.15 | done | compare_params: `l1_ratio=0.7 penalty=elasticnet`; sktests: test_sgd_l1_ratio_not_used and 2 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_sgd_reg and 5 more |  |
| max_iter | 1000 | done | compare_params: `max_iter=7`; sktests: test_clone and 28 more |  |
| tol | 0.001 | done | compare_params: `tol=0.1`; sktests: test_clone and 27 more |  |
| shuffle | True | done | compare_params: `shuffle=False`; sktests: test_warm_start and 8 more |  |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| epsilon | 0.1 | done | compare_params: `epsilon=0.5 loss=huber`; sktests: test_sgd_epsilon_insensitive and 1 more |  |
| random_state | None | done | sktests: test_sgd_random_state and 27 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| learning_rate | invscaling | done | compare_params: `learning_rate=constant eta0=0.05` and 3 more; sktests: test_learning_rate_PA_raises and 8 more |  |
| eta0 | 0.01 | done | compare_params: `eta0=0.05`; sktests: test_average_sparse and 4 more |  |
| power_t | 0.25 | done | compare_params: `power_t=0.4 learning_rate=invscaling` |  |
| early_stopping | False | done | compare_params: `early_stopping=True`; sktests: test_early_stopping and 2 more | scikit-learn scores the held-out rows with weights that lack their scale factor, so it stops about 2 epochs early. Scores agree over 700 seeds |
| validation_fraction | 0.1 | done | compare_params: `validation_fraction=0.3 early_stopping=True`; sktests: test_not_enough_sample_for_early_stopping |  |
| n_iter_no_change | 5 | done | compare_params: `n_iter_no_change=2 early_stopping=True`; sktests: test_n_iter_no_change |  |
| warm_start | False | done | sktests: test_warm_start; test_looser: test_warm_start_goes_on | `Data.init` in Blood |
| average | False | done | compare_params: `average=True`; sktests: test_average_sparse and 5 more | with an L1 penalty, and with `early_stopping`, scikit-learn's averages are wrong; ours are the mean of the coefficients |

### Perceptron

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| penalty | None | done | compare_params: `penalty=l2` and 2 more; sktests: test_perceptron_l1_ratio |  |
| alpha | 0.0001 | done | compare_params: `alpha=0.01` |  |
| l1_ratio | 0.15 | done | compare_params: `l1_ratio=0.7 penalty=elasticnet`; sktests: test_perceptron_l1_ratio |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False` |  |
| max_iter | 1000 | done | compare_params: `max_iter=7`; sktests: test_perceptron_accuracy and 2 more |  |
| tol | 0.001 | done | compare_params: `tol=0.1`; sktests: test_perceptron_accuracy and 2 more |  |
| shuffle | True | done | compare_params: `shuffle=False`; sktests: test_perceptron_accuracy and 1 more |  |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| eta0 | 1.0 | done | compare_params: `eta0=0.05` |  |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| random_state | 0 | done | sktests: test_estimators | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| early_stopping | False | done | compare_params: `early_stopping=True` | scikit-learn scores the held-out rows with weights that lack their scale factor, so it stops about 2 epochs early. Scores agree over 700 seeds |
| validation_fraction | 0.1 | done | compare_params: `validation_fraction=0.3 early_stopping=True` |  |
| n_iter_no_change | 5 | done | compare_params: `n_iter_no_change=2 early_stopping=True`; sktests: test_estimators |  |
| class_weight | None | done | compare_params: `class_weight=balanced`; sktests: test_estimators |  |
| warm_start | False | done | test_looser: test_warm_start_goes_on | `Data.init` in Blood |


## Robust regression

### HuberRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| epsilon | 1.35 | done | compare_params: `epsilon=2.0`; sktests: test_huber_equals_lr_for_high_epsilon and 1 more |  |
| max_iter | 100 | done | compare_params: `max_iter=5000`; sktests: test_huber_max_iter and 3 more |  |
| alpha | 0.0001 | done | compare_params: `alpha=1.0`; sktests: test_estimators and 6 more |  |
| warm_start | False | done | sktests: test_huber_warm_start; test_looser: test_warm_start_from_the_solution | `Data.init` in Blood |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_huber_scaling_invariant and 2 more |  |
| tol | 1e-05 | done | compare_params: `tol=1e-08`; sktests: test_huber_warm_start |  |

### QuantileRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| quantile | 0.5 | done | compare_params: `quantile=0.8`; sktests: test_quantile_toy_example and 5 more |  |
| alpha | 1.0 | done | compare_params: `alpha=0.1`; sktests: test_estimators and 7 more |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_sparse_input and 1 more |  |
| solver | highs | done | compare_params: `solver=highs-ds` and 1 more; sktests: test_incompatible_solver_for_sparse_input and 2 more | every name runs our one simplex method; the optimum is the same |
| solver_options | None | missing |  | ignored: options of scipy's solvers have no meaning here. Lost: nothing but tuning |

### RANSACRegressor

Judged by quality over seeds.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| estimator | None | partial | sktests: test_estimators and 14 more | only estimators of this library |
| min_samples | None | done | compare_params: `min_samples=20`; sktests: test_ransac_score and 10 more | 0.0 is an error; scikit-learn ends with an UnboundLocalError |
| residual_threshold | None | done | compare_params: `residual_threshold=2.0`; sktests: test_estimators and 10 more |  |
| is_data_valid | None | missing |  | a Python function. Lost: rules of the user for samples and models; `max_skips` counts samples that cannot be fitted |
| is_model_valid | None | missing |  | a Python function. Lost: rules of the user for samples and models; `max_skips` counts samples that cannot be fitted |
| max_trials | 100 | done | compare_params: `max_trials=20`; sktests: test_ransac_max_trials and 1 more |  |
| max_skips | inf | done | compare_params: `max_skips=5`; tests/robust_tests: RANSAC counts its skips and stops at max_skips | endless with `max_trials` also infinite, as in scikit-learn |
| stop_n_inliers | inf | done | compare_params: `stop_n_inliers=120`; sktests: test_ransac_stop_n_inliers |  |
| stop_score | inf | done | compare_params: `stop_score=0.9`; sktests: test_ransac_stop_score |  |
| stop_probability | 0.99 | done | compare_params: `stop_probability=0.5` |  |
| loss | absolute_error | partial | compare_params: `loss=squared_error` | the two named losses; no Python function |
| random_state | None | done | sktests: test_estimators and 1 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |

### TheilSenRegressor

At a point that equals the median, scikit-learn's step returns ones; ours stays at the median.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_theil_sen_1d_no_intercept and 1 more |  |
| max_subpopulation | 10000.0 | done | compare_params: `max_subpopulation=500`; sktests: test_verbosity and 4 more |  |
| n_subsamples | None | done | compare_params: `n_subsamples=20`; sktests: test_checksubparams_n_subsamples_if_less_samples_than_features and 2 more |  |
| max_iter | 300 | done | compare_params: `max_iter=20`; sktests: test_estimators | 0 is an error; scikit-learn ends with an UnboundLocalError |
| tol | 0.001 | done | compare_params: `tol=0.01` |  |
| random_state | None | done | sktests: test_estimators | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |


## Bayesian regression

### BayesianRidge

BayesianRidge and ARDRegression refuse more than 40,000 columns: they need a square matrix of that size. They cannot be trained with `scale=1`.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| max_iter | 300 | done | compare_params: `max_iter=2`; sktests: test_estimators and 1 more |  |
| tol | 0.001 | done | compare_params: `tol=0.01` |  |
| alpha_1 | 1e-06 | done | compare_params: `alpha_1=2.0`; sktests: test_bayesian_ridge_score_values |  |
| alpha_2 | 1e-06 | done | compare_params: `alpha_2=5.0`; sktests: test_bayesian_ridge_score_values |  |
| lambda_1 | 1e-06 | done | compare_params: `lambda_1=2.0`; sktests: test_bayesian_ridge_score_values |  |
| lambda_2 | 1e-06 | done | compare_params: `lambda_2=5.0`; sktests: test_bayesian_ridge_score_values |  |
| alpha_init | None | done | compare_params: `alpha_init=3.0`; sktests: test_bayesian_initial_params |  |
| lambda_init | None | done | compare_params: `lambda_init=0.01`; sktests: test_bayesian_initial_params |  |
| compute_score | False | done | compare_params: `compute_score=True`; sktests: test_bayesian_ridge_scores and 4 more | scikit-learn's last score mixes in older coefficients; ours is that of the returned model |
| fit_intercept | True | done | compare_params: `fit_intercept=False`; sktests: test_bayesian_covariance_matrix and 1 more |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |

### ARDRegression

scikit-learn drops a column of zeros if another one is far larger (a rounding effect of `pinvh`); ours keeps it at 0.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| max_iter | 300 | done | compare_params: `max_iter=3`; sktests: test_estimators |  |
| tol | 0.001 | done | compare_params: `tol=1e-07` |  |
| alpha_1 | 1e-06 | done | compare_params: `alpha_1=2.0` |  |
| alpha_2 | 1e-06 | done | compare_params: `alpha_2=5.0` |  |
| lambda_1 | 1e-06 | done | compare_params: `lambda_1=2.0` |  |
| lambda_2 | 1e-06 | done | compare_params: `lambda_2=0.1` |  |
| compute_score | False | done | compare_params: `compute_score=True`; sktests: test_toy_ard_object |  |
| threshold_lambda | 10000.0 | done | compare_params: `threshold_lambda=5.0` |  |
| fit_intercept | True | done | compare_params: `fit_intercept=False` |  |
| copy_X | True | excluded |  | nothing is ever changed in place, as with the value True |
| verbose | False | missing |  | prints nothing. Lost: progress of long runs |


## Trees

### DecisionTreeClassifier

Ties between equally good splits go to a feature drawn at random, as in scikit-learn, but from our stream. Graphviz text comes from scikit-learn's own function through the Python package; Blood itself writes text rules.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| criterion | gini | done | compare_params: `criterion=entropy`; sktests: test_criterion_entropy_same_as_log_loss and 11 more |  |
| splitter | best | done | compare_params: `splitter=random`; sktests: test_random_splitter_high_cardinality_categorical and 2 more |  |
| max_depth | None | done | compare_params: `max_depth=3`; sktests: test_max_leaf_nodes_max_depth and 28 more |  |
| min_samples_split | 2 | done | compare_params: `min_samples_split=20`; sktests: test_min_samples_split and 2 more |  |
| min_samples_leaf | 1 | done | compare_params: `min_samples_leaf=7`; sktests: test_min_samples_leaf and 3 more |  |
| min_weight_fraction_leaf | 0.0 | done | compare_params: `min_weight_fraction_leaf=0.05`; sktests: test_min_weight_fraction_leaf_on_dense_input and 5 more |  |
| max_features | None | done | compare_params: `max_features=3`; sktests: test_max_features and 9 more |  |
| random_state | None | done | sktests: test_estimators and 23 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| max_leaf_nodes | None | done | compare_params: `max_leaf_nodes=9`; sktests: test_max_leaf_nodes and 11 more |  |
| min_impurity_decrease | 0.0 | done | compare_params: `min_impurity_decrease=0.01`; sktests: test_min_impurity_decrease |  |
| class_weight | None | done | compare_params: `class_weight=balanced`; sktests: test_class_weights and 2 more |  |
| ccp_alpha | 0.0 | done | compare_params: `ccp_alpha=0.005`; sktests: test_prune_single_node_tree and 1 more |  |
| monotonic_cst | None | done | compare_params: `monotonic_cst=[1, 0, -1, 0, 0, 0, 0, 0, 0, 0]`; sktests: test_bad_monotonic_cst_raises and 4 more |  |
| categorical_features | None | done | sktests: test_categorical_features_mixed_containers and 15 more |  |

### DecisionTreeRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| criterion | squared_error | done | compare_params: `criterion=absolute_error`; sktests: test_criterion_in_gradient_boosting_graphviz and 20 more |  |
| splitter | best | done | compare_params: `splitter=random`; sktests: test_random_splitter_categorical_no_empty_child_underfitting and 1 more |  |
| max_depth | None | done | compare_params: `max_depth=3`; sktests: test_max_leaf_nodes_max_depth and 17 more |  |
| min_samples_split | 2 | done | compare_params: `min_samples_split=20`; sktests: test_min_samples_split and 3 more |  |
| min_samples_leaf | 1 | done | compare_params: `min_samples_leaf=7`; sktests: test_min_samples_leaf and 3 more |  |
| min_weight_fraction_leaf | 0.0 | done | compare_params: `min_weight_fraction_leaf=0.05`; sktests: test_min_weight_fraction_leaf_on_dense_input and 4 more |  |
| max_features | None | done | compare_params: `max_features=3`; sktests: test_max_features and 6 more |  |
| random_state | None | done | sktests: test_estimators and 20 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| max_leaf_nodes | None | done | compare_params: `max_leaf_nodes=9`; sktests: test_max_leaf_nodes and 14 more |  |
| min_impurity_decrease | 0.0 | done | compare_params: `min_impurity_decrease=0.01`; sktests: test_min_impurity_decrease |  |
| ccp_alpha | 0.0 | done | compare_params: `ccp_alpha=0.005`; sktests: test_prune_tree_regression_are_subtrees |  |
| monotonic_cst | None | done | compare_params: `monotonic_cst=[1, 0, -1, 0, 0, 0, 0, 0, 0, 0]`; sktests: test_1d_tree_nodes_values and 4 more |  |
| categorical_features | None | done | sktests: test_categorical_features_mixed_containers and 15 more |  |

### ExtraTreeClassifier

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| criterion | gini | done | compare_params: `criterion=entropy`; sktests: test_criterion_entropy_same_as_log_loss and 5 more |  |
| splitter | random | done | compare_params: `splitter=best`; sktests: test_apply_path_readonly_all_trees |  |
| max_depth | None | done | compare_params: `max_depth=3`; sktests: test_max_leaf_nodes_max_depth and 10 more |  |
| min_samples_split | 2 | done | compare_params: `min_samples_split=20`; sktests: test_min_samples_split and 2 more |  |
| min_samples_leaf | 1 | done | compare_params: `min_samples_leaf=7`; sktests: test_min_samples_leaf and 3 more |  |
| min_weight_fraction_leaf | 0.0 | done | compare_params: `min_weight_fraction_leaf=0.05`; sktests: test_min_weight_fraction_leaf_on_dense_input and 5 more |  |
| max_features | sqrt | done | compare_params: `max_features=3`; sktests: test_max_features and 7 more |  |
| random_state | None | done | sktests: test_estimators and 12 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| max_leaf_nodes | None | done | compare_params: `max_leaf_nodes=9`; sktests: test_max_leaf_nodes and 11 more |  |
| min_impurity_decrease | 0.0 | done | compare_params: `min_impurity_decrease=0.01`; sktests: test_min_impurity_decrease |  |
| class_weight | None | done | compare_params: `class_weight=balanced`; sktests: test_class_weights and 2 more |  |
| ccp_alpha | 0.0 | done | compare_params: `ccp_alpha=0.005`; sktests: test_prune_tree_classifier_are_subtrees |  |
| monotonic_cst | None | done | compare_params: `monotonic_cst=[1, 0, -1, 0, 0, 0, 0, 0, 0, 0]`; sktests: test_bad_monotonic_cst_raises and 3 more |  |
| categorical_features | None | done | sktests: test_split_impurity and 3 more |  |

### ExtraTreeRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| criterion | squared_error | done | compare_params: `criterion=absolute_error`; sktests: test_multioutput and 13 more |  |
| splitter | random | done | compare_params: `splitter=best`; sktests: test_apply_path_readonly_all_trees |  |
| max_depth | None | done | compare_params: `max_depth=3`; sktests: test_max_leaf_nodes_max_depth and 15 more |  |
| min_samples_split | 2 | done | compare_params: `min_samples_split=20`; sktests: test_min_samples_split and 2 more |  |
| min_samples_leaf | 1 | done | compare_params: `min_samples_leaf=7`; sktests: test_min_samples_leaf and 3 more |  |
| min_weight_fraction_leaf | 0.0 | done | compare_params: `min_weight_fraction_leaf=0.05`; sktests: test_min_weight_fraction_leaf_on_dense_input and 4 more |  |
| max_features | 1.0 | done | compare_params: `max_features=3`; sktests: test_max_features and 5 more |  |
| random_state | None | done | sktests: test_estimators and 14 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| min_impurity_decrease | 0.0 | done | compare_params: `min_impurity_decrease=0.01`; sktests: test_min_impurity_decrease |  |
| max_leaf_nodes | None | done | compare_params: `max_leaf_nodes=9`; sktests: test_max_leaf_nodes and 13 more |  |
| ccp_alpha | 0.0 | done | compare_params: `ccp_alpha=0.005`; sktests: test_prune_tree_regression_are_subtrees |  |
| monotonic_cst | None | done | compare_params: `monotonic_cst=[1, 0, -1, 0, 0, 0, 0, 0, 0, 0]`; sktests: test_1d_tree_nodes_values and 3 more |  |
| categorical_features | None | done | sktests: test_split_impurity and 3 more |  |


## Forests, bagging, AdaBoost

### RandomForestClassifier

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| n_estimators | 100 | done | compare_params: `n_estimators=7`; sktests: test_warm_start_equal_n_estimators and 30 more |  |
| criterion | gini | done | compare_params: `criterion=entropy`; sktests: test_iris_criterion and 3 more |  |
| max_depth | None | done | compare_params: `max_depth=3`; sktests: test_max_leaf_nodes_max_depth and 10 more |  |
| min_samples_split | 2 | done | compare_params: `min_samples_split=20`; sktests: test_min_samples_split |  |
| min_samples_leaf | 1 | done | compare_params: `min_samples_leaf=7`; sktests: test_min_samples_leaf and 1 more |  |
| min_weight_fraction_leaf | 0.0 | done | compare_params: `min_weight_fraction_leaf=0.05`; sktests: test_min_weight_fraction_leaf and 1 more |  |
| max_features | sqrt | done | compare_params: `max_features=0.5`; sktests: test_probability and 3 more |  |
| max_leaf_nodes | None | done | compare_params: `max_leaf_nodes=9`; sktests: test_max_leaf_nodes_max_depth and 1 more |  |
| min_impurity_decrease | 0.0 | done | compare_params: `min_impurity_decrease=0.01`; sktests: test_min_impurity_decrease |  |
| bootstrap | True | done | compare_params: `bootstrap=True` and 1 more; sktests: test_max_samples_bootstrap and 8 more |  |
| oob_score | False | done | compare_params: `oob_score=True`; sktests: test_forest_oob_score_requires_bootstrap and 3 more |  |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| random_state | None | done | sktests: test_estimators and 21 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| warm_start | False | done | sktests: test_warm_start, test_warm_start_clear | refused if the classes have changed; scikit-learn goes on with trees that do not fit |
| class_weight | None | done | compare_params: `class_weight=balanced` and 1 more; sktests: test_class_weights_forest and 3 more |  |
| ccp_alpha | 0.0 | done | compare_params: `ccp_alpha=0.005` |  |
| max_samples | None | done | compare_params: `max_samples=0.4`; sktests: test_max_samples_geq_one and 5 more |  |
| monotonic_cst | None | done | compare_params: `monotonic_cst=[1, 0, -1, 0, 0, 0, 0, 0, 0, 0]`; sktests: test_bad_monotonic_cst_raises and 3 more |  |
| categorical_features | None | done | sktests: test_warm_start_with_categorical_features_raises and 3 more |  |

### RandomForestRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| n_estimators | 100 | done | compare_params: `n_estimators=7`; sktests: test_warm_start_equal_n_estimators and 26 more |  |
| criterion | squared_error | done | compare_params: `criterion=absolute_error` and 1 more; sktests: test_regression_criterion and 7 more |  |
| max_depth | None | done | compare_params: `max_depth=3`; sktests: test_max_leaf_nodes_max_depth and 9 more |  |
| min_samples_split | 2 | done | compare_params: `min_samples_split=20`; sktests: test_min_samples_split |  |
| min_samples_leaf | 1 | done | compare_params: `min_samples_leaf=7`; sktests: test_min_samples_leaf and 1 more |  |
| min_weight_fraction_leaf | 0.0 | done | compare_params: `min_weight_fraction_leaf=0.05`; sktests: test_min_weight_fraction_leaf |  |
| max_features | 1.0 | done | compare_params: `max_features=0.5`; sktests: test_poisson_vs_mse and 2 more |  |
| max_leaf_nodes | None | done | compare_params: `max_leaf_nodes=9`; sktests: test_max_leaf_nodes_max_depth and 1 more |  |
| min_impurity_decrease | 0.0 | done | compare_params: `min_impurity_decrease=0.01`; sktests: test_min_impurity_decrease |  |
| bootstrap | True | done | compare_params: `bootstrap=True` and 1 more; sktests: test_max_samples_bootstrap and 6 more |  |
| oob_score | False | done | compare_params: `oob_score=True`; sktests: test_forest_oob_score_requires_bootstrap and 3 more |  |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| random_state | None | done | sktests: test_estimators and 19 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| warm_start | False | done | sktests: test_warm_start, test_warm_start_clear | refused if the classes have changed; scikit-learn goes on with trees that do not fit |
| ccp_alpha | 0.0 | done | compare_params: `ccp_alpha=0.005` |  |
| max_samples | None | done | compare_params: `max_samples=0.4`; sktests: test_max_samples_geq_one and 4 more |  |
| monotonic_cst | None | done | compare_params: `monotonic_cst=[1, 0, -1, 0, 0, 0, 0, 0, 0, 0]`; sktests: test_monotonic_constraints_regressions |  |
| categorical_features | None | done | sktests: test_warm_start_with_categorical_features_raises and 4 more |  |

### ExtraTreesClassifier

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| n_estimators | 100 | done | compare_params: `n_estimators=7`; sktests: test_warm_start_equal_n_estimators and 26 more |  |
| criterion | gini | done | compare_params: `criterion=entropy`; sktests: test_iris_criterion and 4 more |  |
| max_depth | None | done | compare_params: `max_depth=3`; sktests: test_max_leaf_nodes_max_depth and 9 more |  |
| min_samples_split | 2 | done | compare_params: `min_samples_split=20`; sktests: test_min_samples_split |  |
| min_samples_leaf | 1 | done | compare_params: `min_samples_leaf=7`; sktests: test_min_samples_leaf |  |
| min_weight_fraction_leaf | 0.0 | done | compare_params: `min_weight_fraction_leaf=0.05`; sktests: test_min_weight_fraction_leaf and 1 more |  |
| max_features | sqrt | done | compare_params: `max_features=0.5`; sktests: test_probability and 4 more |  |
| max_leaf_nodes | None | done | compare_params: `max_leaf_nodes=9`; sktests: test_max_leaf_nodes_max_depth and 1 more |  |
| min_impurity_decrease | 0.0 | done | compare_params: `min_impurity_decrease=0.01`; sktests: test_min_impurity_decrease |  |
| bootstrap | False | done | compare_params: `bootstrap=True` and 1 more; sktests: test_warm_start_oob and 6 more |  |
| oob_score | False | done | compare_params: `oob_score=True bootstrap=True`; sktests: test_forest_oob_score_requires_bootstrap and 3 more |  |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| random_state | None | done | sktests: test_estimators and 16 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| warm_start | False | done | sktests: test_warm_start, test_warm_start_clear | refused if the classes have changed; scikit-learn goes on with trees that do not fit |
| class_weight | None | done | compare_params: `class_weight=balanced`; sktests: test_class_weights_forest and 2 more |  |
| ccp_alpha | 0.0 | done | compare_params: `ccp_alpha=0.005` |  |
| max_samples | None | done | compare_params: `max_samples=0.4 bootstrap=True`; sktests: test_max_samples_geq_one and 3 more |  |
| monotonic_cst | None | done | compare_params: `monotonic_cst=[1, 0, -1, 0, 0, 0, 0, 0, 0, 0]`; sktests: test_bad_monotonic_cst_raises and 3 more |  |
| categorical_features | None | done | sktests: test_warm_start_with_categorical_features_raises and 3 more |  |

### ExtraTreesRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| n_estimators | 100 | done | compare_params: `n_estimators=7`; sktests: test_warm_start_equal_n_estimators and 22 more |  |
| criterion | squared_error | done | compare_params: `criterion=absolute_error`; sktests: test_regression_criterion and 4 more |  |
| max_depth | None | done | compare_params: `max_depth=3`; sktests: test_max_leaf_nodes_max_depth and 8 more |  |
| min_samples_split | 2 | done | compare_params: `min_samples_split=20`; sktests: test_min_samples_split |  |
| min_samples_leaf | 1 | done | compare_params: `min_samples_leaf=7`; sktests: test_min_samples_leaf |  |
| min_weight_fraction_leaf | 0.0 | done | compare_params: `min_weight_fraction_leaf=0.05`; sktests: test_min_weight_fraction_leaf |  |
| max_features | 1.0 | done | compare_params: `max_features=0.5`; sktests: test_estimators_samples and 1 more |  |
| max_leaf_nodes | None | done | compare_params: `max_leaf_nodes=9`; sktests: test_max_leaf_nodes_max_depth and 1 more |  |
| min_impurity_decrease | 0.0 | done | compare_params: `min_impurity_decrease=0.01`; sktests: test_min_impurity_decrease |  |
| bootstrap | False | done | compare_params: `bootstrap=True` and 1 more; sktests: test_warm_start_oob and 5 more |  |
| oob_score | False | done | compare_params: `oob_score=True bootstrap=True`; sktests: test_forest_oob_score_requires_bootstrap and 3 more |  |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| random_state | None | done | sktests: test_estimators and 13 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| warm_start | False | done | sktests: test_warm_start, test_warm_start_clear | refused if the classes have changed; scikit-learn goes on with trees that do not fit |
| ccp_alpha | 0.0 | done | compare_params: `ccp_alpha=0.005` |  |
| max_samples | None | done | compare_params: `max_samples=0.4 bootstrap=True`; sktests: test_max_samples_geq_one and 3 more |  |
| monotonic_cst | None | done | compare_params: `monotonic_cst=[1, 0, -1, 0, 0, 0, 0, 0, 0, 0]`; sktests: test_monotonic_constraints_regressions |  |
| categorical_features | None | done | sktests: test_warm_start_with_categorical_features_raises and 4 more |  |

### BaggingClassifier

A warning given before an error is lost. The error comes.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| estimator | None | partial | sktests: test_estimators and 8 more | only estimators of this library |
| n_estimators | 10 | done | compare_params: `n_estimators=4`; sktests: test_warm_start_equal_n_estimators and 5 more |  |
| max_samples | None | done | compare_params: `max_samples=0.3` |  |
| max_features | 1.0 | done | compare_params: `max_features=0.4` |  |
| bootstrap | True | done | compare_params: `bootstrap=False`; sktests: test_warning_bootstrap_sample_weight |  |
| bootstrap_features | False | done | compare_params: `bootstrap_features=True` |  |
| oob_score | False | done | compare_params: `oob_score=True`; sktests: test_set_oob_score_label_encoding and 1 more |  |
| warm_start | False | done | sktests: test_oob_score_removed_on_warm_start, test_warm_start; test_looser: test_warm_start_adds_trees | the old model is given to `learn.fit` |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| random_state | None | done | sktests: test_error and 8 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |

### BaggingRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| estimator | None | partial | sktests: test_estimators and 4 more | only estimators of this library |
| n_estimators | 10 | done | compare_params: `n_estimators=4`; sktests: test_estimators and 1 more |  |
| max_samples | None | done | compare_params: `max_samples=0.3` |  |
| max_features | 1.0 | done | compare_params: `max_features=0.4` |  |
| bootstrap | True | done | compare_params: `bootstrap=False`; sktests: test_warning_bootstrap_sample_weight |  |
| bootstrap_features | False | done | compare_params: `bootstrap_features=True`; sktests: test_bootstrap_features |  |
| oob_score | False | done | compare_params: `oob_score=True`; sktests: test_oob_score_regression |  |
| warm_start | False | done | test_looser: test_warm_start_adds_trees | the old model is given to `learn.fit` |
| n_jobs | None | done | tests/*: results do not depend on the number of threads | the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope |
| random_state | None | done | sktests: test_estimators and 3 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |

### AdaBoostClassifier

Takes missing values if its trees do; scikit-learn refuses them.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| estimator | None | partial | sktests: test_estimators and 11 more | only estimators of this library |
| n_estimators | 50 | done | compare_params: `n_estimators=10`; sktests: test_estimators and 5 more |  |
| learning_rate | 1.0 | done | compare_params: `learning_rate=0.3`; sktests: test_sample_weights_infinite |  |
| random_state | None | done | sktests: test_iris and 9 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |

### AdaBoostRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| estimator | None | partial | sktests: test_estimators and 5 more | only estimators of this library |
| n_estimators | 50 | done | compare_params: `n_estimators=10`; sktests: test_estimators and 2 more |  |
| learning_rate | 1.0 | done | compare_params: `learning_rate=0.3` |  |
| loss | linear | done | compare_params: `loss=square` and 1 more; sktests: test_diabetes |  |
| random_state | None | done | sktests: test_estimators | own random stream (MT19937): the same seed gives other draws than in scikit-learn |


## Gradient boosting

### GradientBoostingClassifier

The trees come from orge's histograms, with a bin for every distinct value, so every threshold is tried. Sparse data are filled in first, which needs the memory of dense data.

`monitor` (a Python function in `fit`) is missing. Lost: own stopping rules. Use `n_iter_no_change`, or staged predictions.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| loss | log_loss | done | compare_params: `loss=exponential`; sktests: test_classification_toy and 3 more |  |
| learning_rate | 0.1 | done | compare_params: `learning_rate=0.3`; sktests: test_gb_denominator_zero and 1 more |  |
| n_estimators | 100 | done | compare_params: `n_estimators=9`; sktests: test_warm_start_n_estimators and 20 more |  |
| subsample | 1.0 | done | compare_params: `subsample=0.6`; sktests: test_iris and 7 more |  |
| criterion | deprecated | excluded |  | deprecated in 1.10, without effect |
| min_samples_split | 2 | done | compare_params: `min_samples_split=20`; sktests: test_max_feature_regression |  |
| min_samples_leaf | 1 | done | compare_params: `min_samples_leaf=7`; sktests: test_gb_denominator_zero |  |
| min_weight_fraction_leaf | 0.0 | done | compare_params: `min_weight_fraction_leaf=0.05` |  |
| max_depth | 3 | done | compare_params: `max_depth=5`; sktests: test_warm_start_max_depth and 16 more |  |
| min_impurity_decrease | 0.0 | done | compare_params: `min_impurity_decrease=0.01`; sktests: test_min_impurity_decrease and 1 more |  |
| init | None | partial | compare_params: `init=zero`; sktests: test_zero_estimator_clf | `zero` or an estimator of this library; no foreign Python estimator, `DummyClassifier` or pipeline |
| random_state | None | done | sktests: test_shape_y and 35 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| max_features | None | partial | compare_params: `max_features=3`; sktests: test_max_feature_regression | drawn features that are constant in the node are not replaced by others; quality is within the seed spread |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| max_leaf_nodes | None | partial | compare_params: `max_leaf_nodes=9 max_depth=None`; sktests: test_max_leaf_nodes_max_depth and 3 more | orge has no stopping rules for nodes. Together with `min_samples_split` or `min_impurity_decrease`, nodes are cut afterwards, so a tree can have fewer leaves than allowed |
| warm_start | False | done | sktests: test_warm_start, test_warm_start_clear |  |
| validation_fraction | 0.1 | done | compare_params: `validation_fraction=0.4 n_iter_no_change=4`; sktests: test_gradient_boosting_validation_fraction and 1 more |  |
| n_iter_no_change | None | done | compare_params: `n_iter_no_change=3`; sktests: test_oob_scores and 5 more |  |
| tol | 0.0001 | done | compare_params: `tol=0.02 n_iter_no_change=2`; sktests: test_gradient_boosting_early_stopping |  |
| ccp_alpha | 0.0 | done | compare_params: `ccp_alpha=0.005` |  |

### GradientBoostingRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| loss | squared_error | done | compare_params: `loss=absolute_error` and 2 more; sktests: test_quantile_loss and 4 more |  |
| learning_rate | 0.1 | done | compare_params: `learning_rate=0.3`; sktests: test_regression_dataset and 2 more |  |
| n_estimators | 100 | done | compare_params: `n_estimators=9`; sktests: test_warm_start_n_estimators and 17 more |  |
| subsample | 1.0 | done | compare_params: `subsample=0.6`; sktests: test_oob_scores and 5 more |  |
| criterion | deprecated | excluded |  | deprecated in 1.10, without effect |
| min_samples_split | 2 | done | compare_params: `min_samples_split=20` |  |
| min_samples_leaf | 1 | done | compare_params: `min_samples_leaf=7` |  |
| min_weight_fraction_leaf | 0.0 | done | compare_params: `min_weight_fraction_leaf=0.05` |  |
| max_depth | 3 | done | compare_params: `max_depth=5`; sktests: test_warm_start_max_depth and 16 more |  |
| min_impurity_decrease | 0.0 | done | compare_params: `min_impurity_decrease=0.01`; sktests: test_min_impurity_decrease and 1 more |  |
| init | None | partial | compare_params: `init=zero`; sktests: test_zero_estimator_reg | `zero` or an estimator of this library; no foreign Python estimator, `DummyClassifier` or pipeline |
| random_state | None | done | sktests: test_estimators and 27 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| max_features | None | partial | compare_params: `max_features=3`; sktests: test_max_features | drawn features that are constant in the node are not replaced by others; quality is within the seed spread |
| alpha | 0.9 | done | compare_params: `loss=quantile alpha=0.6`; sktests: test_estimators and 2 more |  |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| max_leaf_nodes | None | partial | compare_params: `max_leaf_nodes=9 max_depth=None`; sktests: test_max_leaf_nodes_max_depth and 1 more | orge has no stopping rules for nodes. Together with `min_samples_split` or `min_impurity_decrease`, nodes are cut afterwards, so a tree can have fewer leaves than allowed |
| warm_start | False | done | sktests: test_warm_start, test_warm_start_clear |  |
| validation_fraction | 0.1 | done | compare_params: `validation_fraction=0.4 n_iter_no_change=4`; sktests: test_gradient_boosting_validation_fraction |  |
| n_iter_no_change | None | done | compare_params: `n_iter_no_change=3`; sktests: test_oob_scores and 2 more |  |
| tol | 0.0001 | done | compare_params: `tol=0.02 n_iter_no_change=2`; sktests: test_gradient_boosting_early_stopping |  |
| ccp_alpha | 0.0 | done | compare_params: `ccp_alpha=0.005` |  |

### HistGradientBoostingClassifier

Bins are found on 32-bit values, as orge stores them. Python's data frame types reach us only through the Python package; Blood takes the numbers of the categorical columns, from 0.

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| loss | log_loss | done | compare_boost | `log_loss` is the only value |
| learning_rate | 0.1 | done | compare_params: `learning_rate=0.3`; sktests: test_zero_division_hessians and 1 more |  |
| max_iter | 100 | done | compare_params: `max_iter=9`; sktests: test_max_iter_with_warm_start_validation and 15 more |  |
| max_leaf_nodes | 31 | done | compare_params: `max_leaf_nodes=5`; sktests: test_max_depth_max_leaf_nodes |  |
| max_depth | None | done | compare_params: `max_depth=3`; sktests: test_warm_start_max_depth and 7 more |  |
| min_samples_leaf | 20 | done | compare_params: `min_samples_leaf=40`; sktests: test_estimators and 7 more |  |
| l2_regularization | 0.0 | done | compare_params: `l2_regularization=9.0` |  |
| max_features | 1.0 | partial | compare_params: `max_features=0.4` | drawn features that are constant in the node are not replaced by others; quality is within the seed spread |
| max_bins | 255 | done | compare_params: `max_bins=12`; sktests: test_categorical_bad_encoding_errors |  |
| categorical_features | from_dtype | done | sktests: test_estimators and 33 more |  |
| monotonic_cst | None | partial | compare_params: `monotonic_cst=[1, 0, -1, 0, 0, 0, 0, 0, 0, 0]`; sktests: test_input_error and 1 more | with absolute error and quantile loss, leaf values are computed again without the bounds, as in scikit-learn |
| interaction_cst | None | done | compare_params: `interaction_cst=no_interactions`; sktests: test_init_parameters_validation | scikit-learn does not follow the columns that it moves when there are categorical features; ours does |
| warm_start | False | done | sktests: test_early_stopping_on_test_set_with_warm_start, test_max_iter_with_warm_start_validation |  |
| early_stopping | auto | done | compare_params: `early_stopping=True`; sktests: test_warm_start_early_stopping and 5 more |  |
| scoring | loss | partial | compare_params: `early_stopping=True scoring=loss`; sktests: test_warm_start_early_stopping and 2 more | no Python function as scorer: use a named scorer, or write a loop over `learn.folds` in Blood. A named scorer sees all training rows, not a sample of 10,000 |
| validation_fraction | 0.1 | done | compare_params: `validation_fraction=0.4 early_stopping=True n_iter_no_change=4`; sktests: test_early_stopping_classification and 1 more |  |
| n_iter_no_change | 10 | done | compare_params: `early_stopping=True n_iter_no_change=2`; sktests: test_estimators and 8 more |  |
| tol | 1e-07 | done | compare_params: `early_stopping=True tol=0.02 n_iter_no_change=2`; sktests: test_early_stopping_default and 2 more |  |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| random_state | None | done | sktests: test_estimators and 27 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |
| class_weight | None | done | compare_params: `class_weight=balanced`; sktests: test_class_weights and 1 more |  |

### HistGradientBoostingRegressor

| parameter | default | status | proven by | known difference |
|---|---|---|---|---|
| loss | squared_error | done | compare_params: `loss=absolute_error` and 2 more; sktests: test_gamma and 6 more |  |
| quantile | None | done | compare_params: `loss=quantile quantile=0.3`; sktests: test_quantile_asymmetric_error |  |
| learning_rate | 0.1 | done | compare_params: `learning_rate=0.3` |  |
| max_iter | 100 | done | compare_params: `max_iter=9`; sktests: test_max_iter_with_warm_start_validation and 12 more |  |
| max_leaf_nodes | 31 | done | compare_params: `max_leaf_nodes=5`; sktests: test_quantile_asymmetric_error and 1 more |  |
| max_depth | None | done | compare_params: `max_depth=3`; sktests: test_warm_start_max_depth and 1 more |  |
| min_samples_leaf | 20 | done | compare_params: `min_samples_leaf=40`; sktests: test_estimators and 6 more |  |
| l2_regularization | 0.0 | done | compare_params: `l2_regularization=9.0` |  |
| max_features | 1.0 | partial | compare_params: `max_features=0.4` | drawn features that are constant in the node are not replaced by others; quality is within the seed spread |
| max_bins | 255 | done | compare_params: `max_bins=12`; sktests: test_categorical_bad_encoding_errors |  |
| categorical_features | from_dtype | done | sktests: test_gamma and 33 more |  |
| monotonic_cst | None | partial | compare_params: `monotonic_cst=[1, 0, -1, 0, 0, 0, 0, 0, 0, 0]`; sktests: test_predictions and 1 more | with absolute error and quantile loss, leaf values are computed again without the bounds, as in scikit-learn |
| interaction_cst | None | done | compare_params: `interaction_cst=pairwise`; sktests: test_interaction_cst_numerically and 1 more | scikit-learn does not follow the columns that it moves when there are categorical features; ours does |
| warm_start | False | done | sktests: test_max_iter_with_warm_start_validation, test_warm_start_clear |  |
| early_stopping | auto | done | compare_params: `early_stopping=True`; sktests: test_early_stopping_regression and 5 more |  |
| scoring | loss | partial | compare_params: `early_stopping=True scoring=loss`; sktests: test_no_user_warning_with_scoring and 2 more | no Python function as scorer: use a named scorer, or write a loop over `learn.folds` in Blood. A named scorer sees all training rows, not a sample of 10,000 |
| validation_fraction | 0.1 | done | compare_params: `validation_fraction=0.4 early_stopping=True n_iter_no_change=4`; sktests: test_early_stopping_regression |  |
| n_iter_no_change | 10 | done | compare_params: `early_stopping=True n_iter_no_change=2`; sktests: test_warm_start_clear and 6 more |  |
| tol | 1e-07 | done | compare_params: `early_stopping=True tol=0.02 n_iter_no_change=2`; sktests: test_early_stopping_default and 2 more |  |
| verbose | 0 | missing |  | prints nothing. Lost: progress of long runs |
| random_state | None | done | sktests: test_gamma and 24 more | own random stream (MT19937): the same seed gives other draws than in scikit-learn |

