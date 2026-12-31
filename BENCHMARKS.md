# orge benchmarks

orge, XGBoost 3.5.0, LightGBM 4.7.0 and CatBoost 1.2.10 on 15 public datasets, with matched settings: the same number of trees, learning rate and tree size.
Each cell has the training time in seconds and the score on the test set. The fastest time and the best score of a row are **bold**.
orge was measured with exact gradients (`gradient_steps=0`), before a faster loop for them was added.

| Dataset | orge | orge, `max_categories=255` | orge, symmetric trees | XGBoost | LightGBM | CatBoost |
|---|---:|---:|---:|---:|---:|---:|
| *ROC AUC, higher is better* | | | | | | |
| adult | **0.20** s · **0.9285** | **0.20** s · **0.9285** | 6.38 s · 0.9282 | 0.22 s · **0.9285** | 0.28 s · 0.9269 | 8.14 s · **0.9285** |
| amazon | 0.37 s · 0.8126 | **0.16** s · 0.8178 | 7.47 s · 0.8772 | 0.72 s · 0.8126 | 0.22 s · 0.8303 | 13.2 s · **0.8860** |
| kick | 0.41 s · 0.7789 | **0.39** s · 0.7790 | 16.7 s · 0.7825 | 0.53 s · 0.7789 | 0.63 s · 0.7511 | 25.6 s · **0.7834** |
| appetency | 2.38 s · 0.8310 | **0.93** s · 0.8419 | 23.1 s · **0.8587** | 4.91 s · 0.8310 | 1.18 s · 0.7759 | 40.1 s · 0.8570 |
| churn | 2.49 s · 0.7352 | **0.95** s · 0.7389 | 23.5 s · 0.7442 | 5.10 s · 0.7352 | 1.33 s · 0.6767 | 41.4 s · **0.7455** |
| upselling | 2.56 s · 0.8631 | **0.97** s · 0.8638 | 23.5 s · 0.8710 | 5.10 s · 0.8631 | 1.29 s · 0.8460 | 42.9 s · **0.8727** |
| higgs1m | 16.1 s · 0.8370 | – | – | 18.2 s · 0.8370 | **13.9** s · **0.8372** | 20.1 s · 0.8221 |
| higgs | **124** s · **0.8456** | – | – | 175 s · **0.8456** | 146 s · **0.8456** | 274 s · 0.8225 |
| epsilon | 69.5 s · 0.9439 | – | – | 296 s · 0.9439 | 150 s · 0.9445 | **60.2** s · **0.9460** |
| letters | 4.01 s · **0.9996** | – | – | 3.09 s · **0.9996** | 3.12 s · **0.9996** | **2.38** s · 0.9993 |
| covertype | 12.5 s · 0.9879 | – | – | 18.0 s · 0.9879 | **8.13** s · **0.9912** | 19.4 s · 0.9757 |
| *NDCG@10, higher is better* | | | | | | |
| mslr | 16.0 s · **0.4886** | – | – | 13.8 s · 0.4876 | **9.64** s · 0.4867 | 83.2 s · 0.4809 |
| mq2008 | 0.40 s · 0.7104 | – | – | 0.44 s · 0.7104 | **0.36** s · 0.7040 | 1.02 s · **0.7142** |
| *RMSE, lower is better* | | | | | | |
| abalone | **0.10** s · 2.3523 | – | 0.23 s · 2.2627 | 0.13 s · 2.3523 | 0.16 s · 2.3545 | 0.28 s · **2.2596** |
| california | **0.18** s · 0.4538 | – | – | 0.20 s · 0.4538 | 0.26 s · **0.4510** | 0.32 s · 0.4574 |

Runs per time: 11: abalone, california; 9: adult, mq2008; 7: amazon; 5: kick, letters; 3: appetency, churn, upselling, higgs1m, covertype, mslr; 1: higgs, epsilon.

- **orge** is the counterpart of XGBoost: with the same parameters it reached the same scores on 13 sets. On letters and mslr they differ slightly; we have not traced the cause.
- **`max_categories=255`** keeps the 255 most frequent categories of every feature and takes the others for missing. It only matters for categorical data.
- **Symmetric trees** with target statistics are the counterpart of CatBoost. On the six categorical sets, both train 1000 trees, and the others 300.

## How it was measured

- One machine with an AMD Ryzen 9 5950X, 16 threads. All libraries took turns, on an otherwise idle machine; the time is the median.
- **orge, XGBoost and LightGBM:** preparation from arrays in memory plus training, without Python. orge runs as a program, the other two through their C interfaces.
- **CatBoost:** its command line program with its own clock, which leaves out the preparation. On higgs1m, higgs, epsilon and mslr through Python, where the preparation counts.
- Reading files and saving models is outside all times.
- Times are for building the model only. Settings: `bench/settings.py` (`matched`). Script: `bench/table.py`.

**What to keep in mind.** The scores come from one split and one seed, so small differences mean little. Default settings of the libraries differ from these, and tuning would change the
order of some rows. epsilon and higgs were timed once.

## Accuracy over five seeds

Symmetric trees and CatBoost draw random numbers. Mean ROC AUC over five seeds on the categorical sets:

| Dataset | orge, symmetric trees | CatBoost |
|---|---:|---:|
| amazon | 0.8828 | 0.8825 |
| adult | 0.9282 | 0.9283 |
| kick | 0.7822 | 0.7825 |
| appetency | 0.8579 | 0.8583 |
| churn | 0.7451 | 0.7455 |
| upselling | 0.8729 | 0.8728 |

## The limit on categories

Mean ROC AUC over six splits into training and test data, plain orge:

| Dataset | No limit | `max_categories=255` |
|---|---:|---:|
| amazon | 0.8194 | 0.8280 |
| kick | 0.7801 | 0.7792 |
| adult | 0.9289 | 0.9289 |
| appetency | 0.8155 | 0.8217 |
| churn | 0.7271 | 0.7305 |
| upselling | 0.8633 | 0.8644 |

## Rounded gradients and the faster loop

Seconds of training parts of higgs1m and covertype on another machine, an AMD Ryzen 5 5600G with 6 threads; best of three or four runs. "Before" is orge as in the tables above. The faster loop gives
the same models. Rounded gradients are the default from 100,000 rows on.

| Rows, columns | Rounds and trees | Before | Exact, faster loop | Rounded gradients |
|---|---|---:|---:|---:|
| 30,000 x 28 | 100, depth 6 | 0.164 | 0.139 | **0.136** |
| 100,000 x 28 | 30, depth 6 | 0.092 | 0.076 | **0.071** |
| 1,000,000 x 28 | 8, depth 6 | 0.207 | 0.178 | **0.152** |
| 1,000,000 x 28 | 8, 255 leaves | 0.419 | 0.375 | **0.309** |
| 400,000 x 54 (covertype) | 8, 7 trees of depth 6 each | 0.384 | **0.353** | 0.359 |

Scores with rounded and with exact gradients, 150 rounds of depth 7 on 90 % of the rows each, mean and standard deviation of three seeds. The small sets were rounded on request:

| Dataset | Exact | Rounded |
|---|---:|---:|
| higgs1m, ROC AUC | 0.8219 ± 0.0001 | 0.8220 ± 0.0001 |
| adult, ROC AUC | 0.9279 ± 0.0002 | 0.9280 ± 0.0001 |
| kick, ROC AUC | 0.7785 ± 0.0020 | 0.7783 ± 0.0004 |
| amazon, ROC AUC | 0.8107 ± 0.0012 | 0.8116 ± 0.0031 |
| mq2008, NDCG@10 | 0.7130 ± 0.0039 | 0.7195 ± 0.0034 |
| california, RMSE (lower is better) | 0.4526 ± 0.0011 | 0.4537 ± 0.0013 |

## Where orge is slower

- **letters** (26 classes): 1.3 times the time of XGBoost and LightGBM, 1.7 times that of CatBoost.
- **mslr** (ranking): 1.16 times the time of XGBoost, 1.7 times that of LightGBM.
- **LightGBM** is also faster on covertype (1.5 times), higgs1m (1.16) and mq2008 (1.1), and it scores better on covertype.
- **The categorical sets without a limit:** LightGBM is faster than plain orge on amazon, appetency, churn and upselling, because it limits the categories by itself. With `max_categories=255` orge is faster on all six sets.
- **epsilon** (2000 dense features): CatBoost is 1.15 times faster and scores better.
- **Accuracy on amazon:** LightGBM (0.8303) scores better than orge without target statistics (0.8126, or 0.8178 with the limit).

[bench/notes.md](bench/notes.md) tells what made orge fast, what was tried and dropped, and gives details of the measurements.
