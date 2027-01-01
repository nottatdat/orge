# Tuning orge's trees

orge starts with XGBoost's defaults: learning rate 0.3, trees of depth 6. They work, but are rarely the best. The names below are those of `orge.train`; the scikit-learn classes accept them too.

## Small data: symmetric trees first

With up to some ten thousand rows, try this before anything else:

```python
params = {"objective": "binary:logistic", "grow_policy": "symmetric", "eta": 0.05}
model = orge.train(params, train, 2000, evals=[(valid, "valid")], early_stopping_rounds=50)
```

Symmetric trees, as in CatBoost, use one split for a whole level. They were better than the default trees on 38 of 41 data sets that we had set aside for this question, typically by 4 to 5 %;
[below](#what-symmetric-trees-and-folds-did) are the numbers. Know the price:

- Training took 4.6 times as long as with the default trees, about as long as CatBoost.
- **On large data they can lose clearly.** With 200,000 rows of `covertype` their loss was more than twice that of trees with many leaves. From about 50,000 rows on, compare both, and begin with the next section.
- On two small sets they were worse, once by far: compare them with the default trees on your data.
- `max_depth` (default 6) sets their size. `max_leaves`, `gamma`, `alpha`, `colsample_bytree`, `colsample_bynode` and monotone constraints do not work with them.
- Categories become target statistics, and the model can then only be saved as `.orge`.

**Folds** add a little. In Python, `orge.train_folds(params, train, 2000)` trains five models, each stopped early on another fifth of the rows, and returns their mean as one model. So no data has to be set aside.
For regression that was typically 0.6 % better than one model of all rows whose rounds came from the same folds; for two classes there was no typical gain. A prediction goes through the trees of all five.

**If training time does not matter, take ten folds** (`nfold=10`): every model then sees 90 % of the rows instead of 80 %. On 40 other small data sets the loss was typically another 0.2 % lower for regression
and 0.5 % for classes, for about twice the time.

**For a few hundred to a few thousand noisy rows, also try `max_depth=2`**, trees that combine at most two features. On most data sets they were clearly worse, but on two medical and customer sets they helped a little:
AUC 0.896 instead of 0.890 for heart disease (303 rows), and 0.852 instead of 0.848 for customers who leave (7,043 rows).

## Larger data: trees with many leaves

```python
params = {"objective": "binary:logistic", "eta": 0.1, "max_bin": 255,
          "grow_policy": "lossguide", "max_leaves": 32, "max_depth": 0}
model = orge.train(params, train, 2000, evals=[(valid, "valid")], early_stopping_rounds=50)
```

1. Keep `eta` at 0.1 and let early stopping find the number of rounds, on data that is not used for training.
2. Tune the size of the trees first: 16, 32, 64, 128 leaves, and more only with hundreds of thousands of rows. It matters most.
3. Then try `min_child_weight` (1, 10, 30, 100), `colsample_bytree` (0.5 to 1) and `subsample` (0.7 to 1).
4. At the end, halve `eta` and allow twice the rounds.

`lossguide` always splits the leaf that gains most, so `max_leaves` limits the size. With the default `depthwise`, use `max_depth` (4 to 10).

## Faster training

In the order to try them:

- **Rounded gradients** are on by default from 100,000 rows on (`gradient_steps=127`). Scores were as good as with exact gradients on all twelve data sets we tried. The more columns and leaves,
  the more time they save: 7 % at 100,000 rows, 14 to 18 % at a million, with 28 columns. Columns with few values, as in covertype, gain nothing. For smaller data they rarely help. `gradient_steps=0` gives XGBoost's trees.
- **`max_bin=255` if values are missing.** Missing values need a bin of their own. With the default of 256 that makes 257, too many for one byte per value. On 300,000 rows with 5 % missing, 255 took 24 to 27 % less time.
- **A higher `eta` with fewer rounds.** Twice the rate and half the rounds take half the time and cost little accuracy.
- **Smaller trees.** A quarter of the leaves took 45 to 63 % of the time, but large data lost clearly in accuracy.
- **`max_bin=63`** saved 8 to 24 %. Small data lost some accuracy, large data none.
- **`colsample_bytree=0.5`** saved about 10 %.
- **Early stopping**, so that no rounds are wasted.
- **`nthread`**: as many as there are physical cores. More rarely help, and small data hardly gains from more than a few.
- **`subsample` does not save time**, unlike in some other libraries. Use it for accuracy only.

## Better accuracy

- **Symmetric trees** for small data, and the mean of folds: see [above](#small-data-symmetric-trees-first).
- **More leaves**, if there is enough data: four times as many were the largest gain on two of three data sets. On `adult` they made it worse.
- **A lower `eta` with more rounds**: a small gain that can be relied on, for twice the time.
- **`colsample_bytree` below 1** helped both small data sets, and hurt the large one, which has only 28 features.
- **Categories**: tell orge which features have them, in place of numbering them. With many categories compare `cat_encoding="ctr"` and `grow_policy="symmetric"`, which use target statistics like CatBoost; `max_categories=255` puts rare ones together.

## Against overfitting

The score on the validation data gets worse while the one on the training data still improves:

- fewer leaves, or a smaller `max_depth`
- a larger `min_child_weight`, or `min_child_rows` to count rows
- `colsample_bytree` and `subsample` below 1
- larger `lambda` (1 to 30) or `gamma`
- early stopping

## What symmetric trees and folds did

42 data sets that no earlier experiment had used, with 437 to 8,000 rows for training, two splits each. `eta=0.05`, rounds from early stopping in five folds, everything else at its default. The change of the loss on test data (RMSE, or
log loss for two classes) against orge's default trees; less is better. The middle value of all sets, because a few sets with nearly no loss would rule the mean:

| | regression | two classes | better / worse by more than 0.5 % |
|---|---|---|---|
| symmetric trees | −5.4 % | −3.8 % | 38 / 2 of 41 |
| symmetric trees, mean of five folds | −5.5 % | −3.0 % | 38 / 2 of 41 |
| CatBoost 1.2.10 with its defaults, rounds from one split | −4.9 % | −1.6 % | 32 / 4 of 42 |
| default trees, `subsample=0.7`, `colsample_bynode=0.5` | −2.3 % | −0.7 % | 27 / 10 of 42 |

Worse were `auction`, by 154 %, and `phishing`, by 12 %; CatBoost lost on both, too. On one set, `wave`, symmetric trees did not finish within our limit of 300 seconds on one thread.

How it goes on with more rows: one run each, `eta=0.1`, at most 2000 rounds with early stopping on other rows, 8 threads. Loss on test data, and seconds of training. Best loss in **bold**:

| data, rows for training | default trees, depth 6 | `lossguide`, 128 leaves | symmetric |
|---|---|---|---|
| `california`, 14,000 | 0.460 · 0.3 s | 0.454 · 0.5 s | **0.442** · 1.7 s |
| `letters`, 13,000 | 0.144 · 5.6 s | 0.157 · 11.3 s | **0.120** · 13.1 s |
| `covertype`, 20,000 | 0.391 · 3.2 s | **0.351** · 2.4 s | 0.376 · 13.9 s |
| `covertype`, 200,000 | 0.154 · 39 s | **0.115** · 45 s | 0.259 · 80 s |
| `higgs`, 10,000 | 0.555 · 0.2 s | 0.559 · 0.3 s | **0.554** · 0.6 s |
| `higgs`, 100,000 | 0.525 · 1.1 s | 0.524 · 1.0 s | **0.522** · 6.1 s |
| `higgs`, 900,000 | 0.499 · 17 s | **0.498** · 16 s | 0.498 · 103 s |

Symmetric trees were still improving after 2000 rounds on `letters`, `covertype` and the largest `higgs`, and the default trees on the larger `covertype`; more rounds would lower those losses.

## What the changes did

One change at a time, with exact gradients. Time of training relative to the first row, 8 threads on a desktop processor, best of two runs; scores on test data, mean of two seeds. `higgs1m` has 1 million rows (100 rounds, 128 leaves), `california` 16,500 and `adult` 32,600 (200 rounds, 32 leaves). Differences of about 0.001 in AUC or 0.002 in RMSE are within the noise.

| change | higgs1m time | AUC | california time | RMSE (lower is better) | adult time | AUC |
|---|---|---|---|---|---|---|
| none: `eta=0.1` | 1.00 | 0.8246 | 1.00 | 0.4534 | 1.00 | 0.9276 |
| `max_bin=127` | 0.99 | 0.8252 | 0.87 | 0.4565 | 0.99 | 0.9279 |
| `max_bin=63` | 0.92 | 0.8247 | 0.76 | 0.4592 | 0.91 | 0.9236 |
| `eta=0.2`, half the rounds | 0.50 | 0.8236 | 0.50 | 0.4577 | 0.50 | 0.9273 |
| `eta=0.05`, twice the rounds | 2.00 | 0.8256 | 1.95 | 0.4510 | 1.98 | 0.9279 |
| a quarter of the leaves | 0.63 | 0.8118 | 0.45 | 0.4825 | 0.53 | 0.9270 |
| four times the leaves | 1.70 | 0.8317 | 2.58 | 0.4440 | 2.27 | 0.9225 |
| `colsample_bytree=0.5` | 0.90 | 0.8215 | 0.89 | 0.4515 | 0.91 | 0.9294 |
| `subsample=0.5` | 1.05 | 0.8245 | 1.23 | 0.4530 | 1.29 | 0.9244 |
| `subsample=0.8`, `colsample_bytree=0.5` | 0.93 | 0.8213 | 1.03 | 0.4493 | 1.05 | 0.9279 |
| `min_child_weight=30` | 1.01 | 0.8251 | 1.02 | 0.4494 | 1.27 | 0.9247 |
