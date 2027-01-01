# Feature parity

References: XGBoost 3.5.0 (CPU, one machine) and CatBoost 1.2.10 (categorical features).

Status: **done** = a test exercises it; **partial** = works, with the stated difference; **not started**; **excluded** = outside the scope: one machine, no GPU.

Tests: `T` tests/compare/training.py, `E` explain.py, `R` running.py, `B` batches.py, `C` capi.py (all compare with XGBoost itself); `D` files.py (compares files from pyarrow, polars and DuckDB with the same values from `.npy` and CSV);
`F` fixtures_tests.blood, `P` property_tests.blood, `Z` fuzz_tests.blood, `U` other `*_tests.blood` (all run by `blood test`); `L` limit.py (compares with orge without the option).
Unless noted, trees and margins equal XGBoost's exactly or within 1e-5 on the tested data.

## Data

| Feature | Status | Test | Difference |
|---|---|---|---|
| dense input, missing values | done | T F P | |
| CSR input | done | C P | |
| weights, group weights | done | T F | |
| base margin | done | T B | |
| query groups by size | done | T F C | |
| query groups by `qid` | done | B P | |
| label bounds | done | T F | |
| feature names, types | done | T E C | |
| feature weights | done | T | |
| several label columns | done | T F | |
| CSV reader | done | B P Z D | a header line and quotation marks with `header=1`; XGBoost has neither |
| Parquet and Arrow files | done | D U Z | from the command line and Blood. XGBoost reads neither; its Python package takes Arrow data in memory. No lists, maps, Brotli, LZO or encryption |
| columns by name, in any order | done | D | orge only |
| LibSVM reader (weights, qid) | done | B P Z | |
| `.npy` reader | done | T Z | orge only |
| quantized matrix, built from batches | done | B P | |
| external memory (`ExtMemQuantileDMatrix`) | done | B | the bins are in one file that is mapped into memory |
| quantized matrix in a file, `ref=` for its cuts | done | Z B | `convert bins=1` and `like=`; XGBoost cannot save a `QuantileDMatrix`. From the command line and Blood, not from Python |
| external memory with `approx` (`SparsePageDMatrix`) | partial | | train with `hist`; other methods refuse such data |
| row selection (`slice`) | done | P R | |
| binary matrix file (`save_binary`) | done | Z R | orge's own format, and XGBoost's: files of 1.7 to 3.5 are read, and those written load in 3.1 and newer. From the command line and Blood, not from Python |

## Boosters and tree construction

| Feature | Status | Test | Difference |
|---|---|---|---|
| `gbtree` | done | T F | |
| `dart`: `sample_type`, `normalize_type`, `rate_drop`, `one_drop`, `skip_drop` | done | T F B | |
| `gblinear`: `coord_descent` with all selectors, `top_k`, `tolerance` | done | T F | |
| `gblinear`: `shotgun` | done | T | XGBoost's result depends on thread timing; orge gives its one-thread result with any number |
| `tree_method=hist`, `auto` | done | T F P | |
| `tree_method=approx` | done | T F | |
| `tree_method=exact` | done | T F | |
| `grow_policy` depthwise, lossguide | done | T F P | |
| `updater`: `prune`, `refresh`, growers | done | T | |
| `process_type=update`, `refresh_leaf` | done | T | |
| `num_parallel_tree` | done | T F | |
| `multi_strategy=multi_output_tree`, `multi_projection_ratio` | done | T F | |
| `eta`, `gamma`, `lambda`, `alpha`, `max_depth`, `max_leaves`, `min_child_weight`, `max_delta_step`, `max_bin` | done | T F | |
| `monotone_constraints` | done | T F | |
| `interaction_constraints` | done | T F | |
| `subsample`, `colsample_bytree`, `_bylevel`, `_bynode` | done | T F | |
| `sampling_method=gradient_based` | done | T | |
| `default_direction`, `opt_dense_col`, `sparse_threshold` | done | T | |
| `max_cached_hist_node` | partial | T | accepted; it does not limit memory. It never changes results |
| `base_score`, `boost_from_average` | done | T | without either value where XGBoost reports an error, orge starts at 0.5 |
| `seed`, `seed_per_iteration` | done | T | |
| `nthread` | done | R P | the model never depends on it |
| `verbosity`, `validate_parameters`, `debug_synchronize` | partial | | accepted without effect: orge always refuses unknown parameters and prints nothing by itself |
| native categorical splits: `max_cat_to_onehot`, `max_cat_threshold` | done | T F P | |
| category re-coding between datasets | done | T P | text for a feature that is numeric in the model, and numbers typed as such for a text feature, are errors |
| `max_categories` | done | L P F Z | orge's own option, off by default. XGBoost loads such models, but takes rare and unseen codes for ordinary categories outside every set, not for missing values. Not with quantized batches (`cache=`, `batch_mb=`), target statistics or `gblinear` |
| `gradient_steps` | done | P | orge's own option: gradients rounded to so many steps, like LightGBM's `use_quantized_grad`. **By default 127 with `tree_method=hist` and 100,000 rows or more, so those trees are not exactly XGBoost's; `gradient_steps=0` gives XGBoost's.** Always exact: `multi_output_tree`, `exact`, symmetric trees, `gblinear`, and `min_child_rows` with sparse data or `cache=` |
| `min_child_rows` | done | P | orge's own option, off by default: the fewest rows in a leaf, like LightGBM's `min_data_in_leaf`. Rows with weight 0 or left out by sampling do not count. Not with `exact`, `multi_output_tree`, symmetric trees, `gblinear` or `process_type=update` |
| `device` other than `cpu` | excluded | | |

## Objectives

All are done, compared in `T`, mostly also in `F`; gradients are checked against numeric derivatives in `P` where the loss is smooth.

`reg:squarederror` `reg:linear` `reg:squaredlogerror` `reg:squaredlog1perror` `reg:logistic` `reg:pseudohubererror` `reg:absoluteerror`
`reg:quantileerror` `reg:expectileerror` `reg:gamma` `reg:tweedie` `reg:normal` `binary:logistic` `binary:logitraw` `binary:hinge`
`count:poisson` `multi:softmax` `multi:softprob` `survival:cox` `survival:aft` (normal, logistic, extreme)
`rank:ndcg` `rank:pairwise` `rank:map`

| Feature | Status | Test | Difference |
|---|---|---|---|
| their parameters: `scale_pos_weight` `num_class` `huber_slope` `quantile_alpha` `expectile_alpha` `tweedie_variance_power` `aft_loss_distribution(_scale)` | done | T | `quantile_alpha=0.2,0.8` without brackets means two values; XGBoost 3.5.0 silently takes the first |
| ranking: `lambdarank_*`, `ndcg_exp_gain` | done | T | |
| soft labels in logistic loss | done | T F | |
| custom objective | done | C P | the caller's loop passes gradients (`Run.next_with`) |

## Metrics

All are done and compared in `T`:
`rmse` `rmsle` `mae` `mape` `mphe` `logloss` `error` `error@t` `merror` `mlogloss` `auc` `aucpr` `poisson-nloglik` `gamma-nloglik`
`gamma-deviance` `tweedie-nloglik@p` `normal-nloglik` `quantile` `expectile` `aft-nloglik` `interval-regression-accuracy` `cox-nloglik`
`ams@k` `pre@k` `map@k` `ndcg@k` and the `-` variants.

| Feature | Status | Test | Difference |
|---|---|---|---|
| `ams@k`, k > 0 | partial | T | when the cut falls inside a group of equal predictions, the values differ: XGBoost's order of ties is unspecified |
| `disable_default_eval_metric` | done | T | |
| custom metric | done | P | `Run.add_score` |

## Training runs

| Feature | Status | Test | Difference |
|---|---|---|---|
| evaluation sets | done | T R | |
| early stopping (all options) | done | R P | |
| learning-rate schedule | done | R | |
| callbacks | done | P R | the caller's own loop takes their place |
| checkpoints | done | R | |
| continued training | done | T C P | |
| cross-validation: folds, stratified, groups, own folds | done | R | same folds as XGBoost's Python package. Own folds: P |

## Prediction and inspection

| Feature | Status | Test | Difference |
|---|---|---|---|
| value, margin, leaf | done | E C | |
| contributions (SHAP), approximate contributions, interactions | done | E P F | orge also allows ranges that do not start at round 0; trees deeper than 2000 levels are refused |
| a model explained on one HTML page (`report`, `Booster.report`) | done | P C | orge only, in place of the `plot_*` functions. Averaged models keep their number of rounds and base margins in the attribute `orge_members`, so that the page can show how far they disagree |
| round ranges | done | E C P | |
| prediction without a prepared matrix (`inplace_predict`), one row at a time | done | C P | |
| feature importance: weight, gain, cover, total_gain, total_cover | done | E | |
| text, JSON and dot dumps, feature maps | done | E | same text |
| slicing | done | P | |
| the mean of several models as one (`model.average`, `train_folds` in Python) | done | P C | orge only. The result is an ordinary model, which XGBoost reads if it has no target statistics. Not with `max_categories` or `gblinear` |
| attributes | done | R | |
| JSON and UBJSON models, both directions | done | T F Z | |
| saving the parameter configuration (`save_config`) | done | Z R | as `key=value` lines, not XGBoost's JSON; only what was set by name |

## Interfaces

| Feature | Status | Test | Difference |
|---|---|---|---|
| command line: train, predict, dump, cv, importance | done | T E R B | `key=value` arguments; not the configuration keys of XGBoost's old CLI |
| C library | done | C | orge's own functions, not XGBoost's symbol names |
| DuckDB extension | in progress, see `integrations/` | | not part of XGBoost |
| ClickHouse functions | in progress, see `integrations/` | | not part of XGBoost |
| Python package | in progress, see `python/` | | |
| R, JVM bindings | excluded | | |
| GPU | excluded | | |
| several machines, federated and vertical training | excluded | | |

## CatBoost categorical features

Test letters: X = `tests/compare/catboost_exact.py` (orge and CatBoost 1.2.10 predict the same, to 2e-5, when rows keep their order and
nothing is sampled), K = `catboost_tests.blood` (fixtures and properties), Z as above. With random orders and sampling both use different random
numbers, so models differ; the benchmarks compare their quality.

| Feature or parameter | Status | Test | Difference |
|---|---|---|---|
| whole-number categories (codes) | done | X K | |
| text categories, kept in the model, matched at prediction | done | K | through `Dataset.set_strings`, `text_features=` for CSV files, `orge_data_set_strings` in C |
| categories that training did not see | done | X K | |
| missing categories | done | X K | a category of their own; CatBoost wants a text for them |
| `one_hot_max_size` | done | X K | at most 255 |
| ordered target statistics over random orders, `has_time` | done | X K | other random numbers |
| `permutation_count`, `fold_permutation_block`, groups shuffled whole | partial | | run with random orders only; no exact reference |
| CTR types `Borders`, `Buckets`, `BinarizedTargetMeanValue`, `Counter` | done | X K | the types of the GPU trainer are refused |
| priors, `CtrBorderCount`, `TargetBorderCount`, `TargetBorderType` | done | X K | |
| `simple_ctr`, `combinations_ctr`, `per_feature_ctr` | done | X K | |
| `ctr_target_border_count` | done | X | |
| `counter_calc_method` | done | X K | |
| combinations, `max_ctr_complexity` | done | X K | candidates with equal scores are tried in another order |
| `ctr_leaf_count_limit`, `store_all_simple_ctr` | done | X | |
| `model_size_reg` | done | X | |
| statistics for depth-wise, loss-guided and exact/approx growers (`cat_encoding=ctr`) | done | K | orge's own design, without an exact reference: combinations are made in advance, from categorical features only |
| tables inside the model, orge's own versioned file | done | K | not CatBoost's `.cbm` |
| refusing export to XGBoost's format | done | K | |
| symmetric trees (`grow_policy=symmetric`), `depth` | done | X K | |
| `boosting_type=Plain`, `Ordered`, `fold_len_multiplier` | done | X K | with softmax and several leaf iterations, rows outside the body get the plain leaf values |
| `approx_on_full_history` | not started | | |
| `score_function` Cosine, L2 | done | X K | |
| `score_function` NewtonCosine, NewtonL2 | excluded | | GPU only: CatBoost refuses them on the CPU, too |
| `leaf_estimation_method` Newton, Gradient; iterations; backtracking | partial | X K | `Exact` and `Armijo` are missing |
| `l2_leaf_reg`, `nan_mode`, `feature_weights` | done | X K | |
| `border_count` | partial | X K | at most 254; CatBoost allows 65535 |
| `feature_border_type` | done | X | MinEntropy and MaxLogSum may choose other borders of the same cost |
| `bootstrap_type` No, Bayesian, Bernoulli, MVS; `subsample`, `bagging_temperature`, `mvs_reg` | partial | K | only `No` has an exact reference; the others are compared by quality |
| `random_strength`, `rsm` | partial | K | the same |
| default learning rate | done | X | derived from rows and rounds as in CatBoost |
| default start value | done | X | Poisson and similar objectives start from an estimate; CatBoost starts at 0 |
| contributions (SHAP) | done | K | features behind a statistic share its part equally |
| `first_feature_use_penalties`, `per_object_feature_penalties` | not started | | |
| `langevin`, `diffusion_temperature`, `posterior_sampling`, model shrinking | not started | | |
| monotone constraints in symmetric trees | not started | | refused with an error; the other growers have them |
| text and embedding features | not started | | outside the brief |
