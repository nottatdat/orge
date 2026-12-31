"""Where histogram boosting of classes loses its time. Rough numbers; run it on a free machine.

Two modes of our own code on the same data: with `min_samples_leaf=20` orge's vector grower counts rows, with 1 its scalar grower does not.
Adding rows to histograms costs the same for any number of bins, searching them costs time per bin. So the time per tree against the number of bins
is a line: its slope is the search, its height at 0 bins everything else.

usage: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python why_slow.py"""
import time

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier as Theirs

import adapter

adapter.load()
Ours = adapter.CLASSES["HistGradientBoostingClassifier"]
BINS, TREES = [63, 127, 191, 255], 50
X, y = make_classification(20000, 50, n_informative=15, flip_y=0.05, random_state=0)
print(f"ms per tree, {len(X)} rows, {X.shape[1]} features\n{'':34}" + "".join(f"{b:>8}" for b in BINS) + "   bins |  per bin (us)  rest (ms)")
for name, cls, least in [("ours, counting rows (default)", Ours, 20), ("ours, not counting", Ours, 1), ("scikit-learn (default)", Theirs, 20), ("scikit-learn, least 1", Theirs, 1)]:
    ms, sizes = [], []
    for b in BINS:
        best = float("inf")
        for _ in range(3):
            t = time.perf_counter()
            m = cls(max_iter=TREES, max_bins=b, min_samples_leaf=least, early_stopping=False, random_state=0).fit(X, y)
            best = min(best, time.perf_counter() - t)
        ms.append(1000 * best / TREES)
    slope, rest = np.polyfit(BINS, ms, 1)
    print(f"{name:34}" + "".join(f"{x:8.2f}" for x in ms) + f"        | {1000 * slope:10.1f} {rest:10.2f}", flush=True)
