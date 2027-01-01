# Benchmark notes

How orge got its speed, what was tried and dropped, and details of the measurements. The results are in [BENCHMARKS.md](../BENCHMARKS.md).

## Method

- Matched settings fix the number of rounds in advance (`bench/settings.py`). XGBoost, LightGBM and orge without sampling give the same model
  for every seed, so their standard deviation is 0.
- Epsilon is LIBSVM's test file of 100,000 rows, split 80,000 to 20,000. The synthetic sets are scaled down to 2M x 100 and 50k x 5000.
- The categorical sets come from OpenML in its row order, not from the split files in CatBoost's repository, so scores cannot be compared with
  CatBoost's published ones.
- orge runs as a command and the others inside Python. Reading files is not timed, and memory is counted above the loaded data.
- **Corrected on 2026-12-29: memory.** The first timed runs took the peak from `getrusage`. On Linux that value passes from a process to the one it
  starts, so on small sets every library showed the peak of the benchmark script. XGBoost's difference was then exactly 0, which the
  report raised to 1 KB. Hence the old figures: a ratio of 1558.64 over 5 sets (worst: mq2008, 120270) at 16 threads. Now every
  library measures the same way: the peak is reset just before the dataset is built, and is read from `/proc/self/status`. The target is unchanged.
- **Corrected on 2026-12-29: prediction.** The first timed runs measured the first call in a process. For XGBoost through Python that includes about
  50 ms of one-time setup, more than the prediction itself on small sets, and gave orge an unfair ratio of 0.08 over 5 sets. Now each
  library predicts six times, and the median of the last five counts. The first call stays in the raw results as `predict`.
  orge's five calls reuse one packed `Predictor`, as a program that predicts often would; packing the trees is part of the first call only. The Python
  libraries keep their booster, and XGBoost's time includes building the `DMatrix` for the test rows.
- Latency of one row (`bench/latency.py`) goes through the C interfaces of orge, XGBoost and LightGBM with the same ctypes overhead. CatBoost's package has only
  the Python interface, so its times include that overhead and do not compare directly.

## Changes made for speed

Machine A has 16 equal cores; machine B has 6 fast, 8 medium and 2 slow ones and a power cap. Times of the two are never compared with each other.
"Runs" is the number of runs behind each figure (the median, or the range). Every kept change leaves the model byte-identical unless the last column says otherwise.

| Change | Kept | Case | Before | After | Threads | Runs, machine | Result |
|---|---|---|---:|---:|---|---|---|
| Symmetric trees: sampling, gathering and leaf values in parallel; combinations made and evaluated in one parallel stage; leaf values of all folds together | yes | adult | 13.47 s | 6.77 s | 16 | 3, A | last bits, see below |
| the same | yes | kick | 39.84 s | 18.22 s | 16 | 3, A | last bits |
| the same | yes | amazon | 13.07 s | 7.28 s | 16 | 3, A | last bits |
| Features with few bins share columns (exclusive bundling) and packed histograms | yes | covertype | 24.62 s | 15.39 s | 16 | 3, A | histograms equal up to rounding |
| Combinations numbered directly when the number of possible values is small | yes | kick | 103.0 Gcycles | 93.0 | 1 | 1, B | identical |
| the same | yes | adult | 29.5 Gcycles | 27.1 | 1 | 1, B | identical |
| Buffers for one class's gradients and for row values are reused | yes | covertype, 40 rounds | 2.49 s | 2.11 s | 6 equal | 2, B | identical; no difference on 16 mixed cores |
| Children are moved into the queue. They were copied by accident, with their rows and histograms, one split at a time | yes | higgs1m, 255 leaves, 40 rounds | 5.17 s | 3.23 s | 14 | 2, B | identical |
| the same | yes | the same | 12.43 s | 11.68 s | 1 | 2, B | identical |
| Loss-guided growth: tasks of 1024 rows or more, not 4096 | yes | the same | 3.13 s | 1.99 s | 14 | 3, B | last bits |
| the same | yes | the same | 1.90 s | 1.66 s | 6 equal | 3, B | last bits |
| the same | yes | the same | 11.36 s | 11.47 s | 1 | 3, B | 1 % slower |
| Tasks of 512 rows, or up to 48 or 96 per node | no | the same | 1.66 s | 1.68 to 1.78 s | 6 equal | 3, B | better only on the mixed cores, and up to 7 % slower with 1 thread |
| Tasks of 1024 rows for depth-wise growth, too | no | higgs1m, depth 8, 30 rounds | 1.18 s | 1.43 s | 6 equal | 2, B | slower: there are enough tasks anyway |
| Loss-guided growth: children of 32 waiting nodes made ahead, not 16 | no | higgs1m, 255 leaves | 1.90 s | 1.89 to 1.96 s | 6 equal | 3, B | no difference |
| Histograms only of the columns that the tree uses, and nodes made ahead also with `colsample_bytree` | yes | higgs1m, 255 leaves, half the columns, 30 rounds | 2.67 s | 0.93 s | 6 equal | 2, B | last bits |
| the same | yes | the same | 8.06 s | 6.13 s | 1 | 2, B | last bits |
| the same | yes | higgs1m, depth 8, a fifth of the columns | 5.57 s | 3.51 s | 1 | 2, B | last bits |
| Preparation: neighbouring features read together, small blocks of rows, columns filled 8 at a time | yes | 2M x 382 | 8.59 s | 6.80 s | 6 equal | 2, B | identical |
| Preparation: a grid of 512 cells instead of binary search | yes | 2M x 382 | 6.80 s | 6.19 s | 6 equal | 2, B | identical |
| the same two | yes | higgs1m | 3.54 s | 2.38 s | 1 | 1, B | identical |
| Reading `.npy` files of `f4` and `i2` | yes | 2M x 382, int16 | 3.04 s | 1.59 s | 1 | 1, B | identical; not part of any timing |
| One request at a time: rows and trees in blocks, likelier child next to its parent, missing values as infinities | yes | 1 row, 100 trees, 255 leaves | 14.3 us | 3.13 us | 1 | median, B | identical predictions |
| 16 rows at a time instead of 8 | no | several | | | 1 | B | no difference |

**Last bits.** Leaf values and histograms are sums of 64-bit numbers over blocks of rows. The size of the blocks decides the order of the additions, and with it
the last bits of the sums. The blocks depend on the rows and settings only, never on the number of threads: `tests/compare/threads.py` trains with
1, 2, 3, 7 and 16 threads in 17 cases and compares the files byte by byte.

| Dropped after the table above was written | Case | 64 columns | Other | Threads | Runs, machine |
|---|---|---:|---:|---|---|
| Blocks of 16, 32, 128 or 400 columns | 2M x 382, 30 rounds | 7.0 s | 12.8, 8.7, 8.6, 7.9 s | 6 equal | 2, B |
| Blocks of 16 or 32 columns | higgs1m, 255 leaves, 30 rounds | 1.18 s | 1.30, 1.18 s | 6 equal | 2, B |

**Is the work equal on covertype?** Nearly. Over 100 rounds with the matched settings, all trees of both libraries reach depth 6. XGBoost's have 37.1 leaves on average and LightGBM's 34.4. The
histograms read 1.70 and 1.63 times the training rows per tree, and partitioning 4.85 and 4.54 times. So LightGBM does 5 to 7 % less, which explains little of its lead. The different log loss comes
at least partly from another scale of the second derivative (LightGBM uses K/(K-1), XGBoost 2), which makes LightGBM's steps larger: with its learning rate scaled by 7/12, its log loss went from 0.395 to 0.449, against
XGBoost's 0.438. The matched settings stay as they are.

**Why orge lost to CatBoost on kick and adult but not on appetency and churn (before the changes).** Phase times showed two parts. Appetency and churn have hundreds of numeric columns, whose evaluation split into 550 tasks per call and
scaled well. Adult, kick and amazon spent most of their time on 5 to 13 large combinations per level, too few tasks for 16 threads, and on leaf values, gathering and sampling, which were serial (adult: half of the time at 16 threads).
Both parts were changed, and adult and kick went from 1.69 and 1.54 times CatBoost's time to 0.85 and 0.70. Training on synthetic data to confirm the explanation was not done.

**Prediction of large batches** (machine B, 1 thread, a single run, so only an indication; milliseconds):

| Model | Rows | orge | XGBoost | LightGBM |
|---|---:|---:|---:|---:|
| 100 trees, depth 6 | 4096 | 3.70 | 1.87 | 29.7 |
| the same | 100000 | 91.8 | 99.5 | 457 |
| 1000 trees, depth 6 | 4096 | 37.5 | 43.6 | 345 |
| the same | 100000 | 910 | 763 | 8085 |
| 100 trees, 1023 leaves | 100000 | 338 | 733 | 2095 |
| 100 trees, 4095 leaves | 100000 | 485 | 2010 | 3788 |
| 1000 trees with 100 levels and 2 steps on average | 100000 | 1207 | 640 | |

So XGBoost can be faster for shallow or very lopsided trees with large batches. 16 threads, more features and missing values were not measured at these sizes.

**The same with `tops.blood`**, which looks at the first six levels of a tree for 32 rows at once (2027-01-01; another machine, a Ryzen 9 5950X, 1 thread, medians in milliseconds; identical predictions):

| Model | Rows | orge before | orge now | XGBoost | LightGBM | CatBoost |
|---|---:|---:|---:|---:|---:|---:|
| 100 trees, depth 6 | 4096 | 2.22 | 0.64 | 2.88 | 20.0 | |
| the same | 100000 | 54.1 | 15.6 | 70.4 | 487 | |
| 1000 trees, depth 6 | 4096 | 22.9 | 4.40 | 30.4 | 283 | |
| the same, 8 threads | 100000 | 103 | 24.4 | 168 | | |
| 100 trees, depth 6, 380 features | 4096 | 2.51 | 1.92 | | | |
| 1000 trees, depth 6, 380 features | 4096 | 24.3 | 8.13 | | | |
| 100 trees, 255 leaves | 4096 | 5.95 | 4.80 | 16.0 | 41.7 | |
| 1000 trees, 255 leaves | 4096 | 48.9 | 40.5 | | | |
| 100 symmetric trees | 4096 | 2.22 | 0.27 | | | 1.17 |
| 1000 symmetric trees | 4096 | 23.7 | 1.88 | | | 3.40 |
| 100 trees with 100 levels and 2 steps on average | 4096 | 2.95 | 2.43 | | | |

LightGBM and CatBoost have trees of their own with the same settings, CatBoost through Python. One row takes as long as before, 8 rows 4.4 instead of 5.2 us (100 trees, depth 6). Packing takes about 4.5 us more for each tree, so a
prediction that packs the trees itself does it from 1500 rows per thread on.

**2M x 382, `int16`, soft labels, 255 leaves, half the columns, 100 rounds** (machine B, one run each; `bench/wide.py`):

| | 6 equal cores: prepare + train | 14 mixed cores | Peak memory | Log loss |
|---|---:|---:|---:|---:|
| orge | 6.2 + 31.1 s | 2.9 + 17.5 s | 4.8 GB | 0.57727 |
| orge before these changes | 8.2 + 43.7 s | 4.2 + 49.7 s | 4.8 GB | 0.57727 |
| XGBoost | 9.6 + 37.1 s | 7.9 + 45.4 s | 5.4 GB | 0.57727 |
| LightGBM | 3.6 + 37.3 s | 3.1 + 37.3 s | 6.0 GB | 0.57711 |

## Speed during the simplification

Machine B, new time divided by the reference's, fastest of 15 runs in turns (adult: 3).

**One grower that kept sums, bounds and best split of every node in lists** (now replaced, snapshot 07) was slower on small data: california with 6 threads 1.03. The number of
instructions was the same within 0.2 % and no single function stood out. Changes to details did not help:

| Attempt | Ratio |
|---|---|
| Nodes in the queue behind pointers | 1.021 |
| The same, and one vector less per split | 1.048 |
| Sums moved to the children instead of copied, search set up once per strip | 1.037, 1.022 |
| Best split collected in a local variable, against writes by several threads to one cache line | 1.028, 1.032 |
| **Plain values for one value per leaf, lists only for several: the trait `grow.NodeState`** | 1.001, 0.991 |

**Adult, symmetric trees, 1 thread: about 1.01 on machine B, 0.99 on machine A.** It came with the single logistic loop for rows with and without weights in `leaves`. A buffer of fixed size instead of one that fits the rows: 1.011.

**Two mistakes with plain categorical features** (300 rounds; amazon has up to 7000 categories in a feature). No checksum and no speed case showed them; the speed check now has amazon and appetency.

| Mistake | Case | Ratio |
|---|---|---|
| Categories were sorted for one-hot splits, too, which do not need it | amazon, 6 threads, B | 2.81 |
| The block of the first feature was looked up for every bin when the root's sums are added | amazon, 6 threads, A | 1.036 (21 runs) |
| Both corrected | the same | 0.976 |

**Sparse data: a bounds check per entry.** 200,000 rows with 25 of 500 features, depth 8. The reference looped over a slice of each row; the shared `add_sparse` read `entries.bin(e)` with an index into all entries.
That took 30 % more instructions in this function (1,758 M against 1,344 M, 1 thread, 20 rounds, machine B). `Reader.part` gives the loop the row's own list again: 1,352 M.
Cycles of `add_sparse` on the main thread, 6 threads, machine A, three recordings: reference 2,115 to 2,124 M, before 2,391 to 2,424 M, after 2,158 to 2,177 M.

| Case, machine A, 13 runs | Reference against itself | Before | After |
|---|---|---|---|
| 6 threads, 100 rounds | 0.999 | 1.024 | 0.995 |
| 1 thread, 20 rounds | 1.007 | 0.992 | 0.982 |
| 6 threads, from a cache (two series of 21 runs) | 0.997, 1.000 | 1.009, 1.011 | 1.014, 1.009 |

On machine B the version before was not slower (0.980 with 6 threads). The 1 % with a cache is left; its cause was not looked for. Peak memory without a cache: 50 -> 42 MB.

**Prediction, 4095 leaves, 4096 rows, 6 threads:** 1.079 once in the complete speed check, then 1.006 and 1.014 with 21 runs each. Single runs of this case differ by 15 %, also for the reference against itself.

## max_categories

Machine A, 6 threads on processors 0-5, eta 0.1, max_bin 255, depth 6, 300 rounds, fastest of 5 runs in turns. Memory is the peak above the loaded data.

| Data | Preparation, without -> 255 | Training | Memory | Prediction in batches |
|---|---|---|---|---|
| appetency | 0.032 -> 0.086 s | 2.08 -> 0.80 s | 84 -> 61 MB | 18.0 -> 25.6 ms |
| churn | 0.032 -> 0.087 s | 2.30 -> 0.86 s | 99 -> 61 MB | 19.5 -> 27.6 ms |
| upselling | 0.033 -> 0.088 s | 2.29 -> 0.85 s | 99 -> 61 MB | 19.1 -> 26.9 ms |
| amazon | 0.001 -> 0.010 s | 0.33 -> 0.12 s | 9 -> 4 MB | 11.8 -> 14.0 ms |

In that build one thread copied the matrix and looked up every code before the trees were walked. Since item 06 every thread does it for its own blocks, with a bit set
instead of a binary search. Machine A, 6 threads, fastest of 40 calls, twice:

| Data | without | 255, before | 255, now | 255 through a predictor, 10000 rows (amazon 6553), before -> now |
|---|---|---|---|---|
| appetency | 18.1 ms | 24.7 ms | 19.4 ms | 21.8 -> 19.5 ms |
| churn | 19.8 ms | 26.5 ms | 21.1 ms | 23.5 -> 21.1 ms |
| upselling | 19.1 ms | 25.8 ms | 20.5 ms | 22.7 -> 20.4 ms |
| amazon | 12.0 ms | 13.7 ms | 13.2 ms | 13.5 -> 13.1 ms |

What is left is the walk itself: copying and cleaning the rows take 1.2 % of the cycles (perf, appetency, 1 thread), but rows with missing categories take other paths, with
15 % more mispredicted branches per call.

Mean test AUC of six splits (the usual one and five random ones), same settings:

| Data | none | 128 | 254 | 255 | 255 minus 254 (its standard deviation over the splits) |
|---|---|---|---|---|---|
| amazon | .81942 | .82451 | .82733 | .82797 | +.0006 (.0021) |
| kick | .78010 | .77887 | .77896 | .77919 | +.0002 (.0012) |
| adult | .92892 | .92892 | .92892 | .92892 | 0 |
| appetency | .81546 | .81164 | .81807 | .82166 | +.0036 (.0032) |
| churn | .72708 | .72916 | .72940 | .73048 | +.0011 (.0016) |
| upselling | .86329 | .86253 | .86337 | .86443 | +.0011 (.0017) |

So 255 is the recommended value. Amazon with 255, model without labels, loaded in XGBoost 3.5.0: 92 to 93 % of the test rows have a rare or unseen code in some column, and these
get other predictions (mean difference .016 to .022, largest .73); all other rows get the same. AUC .815 to .839 in orge, .799 to .818 in XGBoost.

## packages-1 against limit-1

Complete speed check with `--options`, machine A, 6 threads on processors 0-5, 2026-12-30. Other programs ran at times. Three cases with one thread were marked (higgs1m with 255 leaves
1.045, higgs1m depth 8 1.043, sparse 1.041); repeated with 12 turns they are 1.003, 1.003 and .995. Slower in both runs: `booster=dart` 1.026 and 1.019, within the usual spread; cause not
looked for. Predictor without the option, 230 features (9 for amazon), 6 threads: 64 rows .97, 4096 to 10000 rows 1.007 to 1.012; with one thread equal.
