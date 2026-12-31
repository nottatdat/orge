# Tuning orge's trees

orge starts with XGBoost's defaults: learning rate 0.3, trees of depth 6. They work, but are rarely the best. The names below are those of `orge.train`; the scikit-learn classes accept them too.

## A good start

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
