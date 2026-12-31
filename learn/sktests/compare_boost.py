"""Boosting against scikit-learn. One tree from the same gradients must fit the training data equally well: orge and scikit-learn may choose another one of
several equally good splits, but nothing worse. Many trees are compared by their score on held-out data over many data sets.

usage: compare_boost.py [data sets per setting]"""
import sys
import warnings

import numpy as np
import sklearn.ensemble as E
from sklearn.datasets import make_classification, make_friedman1
from sklearn.model_selection import train_test_split

import adapter

warnings.filterwarnings("ignore")
adapter.load()
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 6


def data(kind, seed, n=500):
    r = np.random.RandomState(seed)
    if kind == "number":
        X, y = make_friedman1(n, noise=0.5, random_state=seed)
    elif kind == "positive":
        X, y = make_friedman1(n, noise=0.5, random_state=seed)
        y = np.abs(y) + 0.1
    else:
        X, y = make_classification(n, n_classes=kind, n_informative=5, flip_y=0.1, random_state=seed)
    # Few different values, so that both sides have the same bins. Quantiles that fall exactly between two rows depend on rounding in NumPy.
    return X.round(2 if n < 5000 else 5).astype(np.float32) if isinstance(kind, str) else (X * 20).round().astype(np.float32) / 20, y, r


G, H = "GradientBoosting", "HistGradientBoosting"
small = {"min_samples_leaf": 5}
SETTINGS = [
    (G, "number", {}), (G, "number", {"loss": "absolute_error"}), (G, "number", {"loss": "huber"}), (G, "number", {"loss": "quantile"}), (G, "number", {"min_samples_leaf": 9, "min_samples_split": 30}),
    (G, "number", {"max_depth": 5, "min_impurity_decrease": 0.05}), (G, "number", {"max_leaf_nodes": 7, "max_depth": None}), (G, "number", {"ccp_alpha": 0.02, "max_depth": 5}),
    (G, "number", {"min_weight_fraction_leaf": 0.05}), (G, 2, {}), (G, 2, {"loss": "exponential"}), (G, 3, {}), (G, 2, {"init": "zero"}),
    (H, "number", {}), (H, "number", {"max_leaf_nodes": 8, "l2_regularization": 5.0}), (H, "number", {"loss": "absolute_error"}), (H, "number", {"loss": "quantile", "quantile": 0.7}),
    (H, "positive", {"loss": "poisson"}), (H, "positive", {"loss": "gamma"}), (H, "number", {"max_bins": 16, "max_depth": 4, "max_leaf_nodes": None}), (H, 2, {}), (H, 3, {}),
    (H, "number", {"monotonic_cst": [1, 1, 0, 1, 1, 0, 0, 0, 0, 0]}), (H, "number", {"interaction_cst": [(0, 1), (2, 3)]}), (H, "number", {"missing": True}), (H, 2, {"weights": True, **small}),
    (G, 2, {"weights": True}), (G, "number", {"weights": True, **small}), (G, "number", {"weights": True, "min_weight_fraction_leaf": 0.05, **small}), (G, "number", {"subsample": 0.5, "random": True}), (G, "number", {"max_features": 4, "random": True}),
    (H, "number", {"max_features": 0.4, "random": True}), (H, 2, {"early_stopping": True, "random": True}), (G, 3, {"n_iter_no_change": 5, "random": True}),
]
bad = 0
print(f"{'estimator, data and parameters':100} {'one tree: least mean most':>24} {'score':>8} {'ours':>8} {'difference':>18}")
for name, kind, given in SETTINGS:
    full = name + ("Classifier" if isinstance(kind, int) else "Regressor")
    params = {k: v for k, v in given.items() if k not in ("missing", "weights", "random")}
    rounds = "max_iter" if name == H else "n_estimators"
    worst, scores = [], []
    for seed in range(SEEDS):
        X, y, r = data(kind, seed, 1000)
        if "missing" in given:
            X[r.rand(*X.shape) < 0.1] = np.nan
        Xa, Xb, ya, yb = train_test_split(X, y, random_state=seed)
        w = r.randint(0, 4, len(ya)).astype(float) if "weights" in given else None
        both = [getattr(E, full), adapter.CLASSES[full]]
        if "random" not in given:
            f = [c(random_state=seed, learning_rate=1.0, **{rounds: 1}, **params).fit(Xa, ya, w) for c in both]
            # How much of the gradients the leaves explain, which is what the choice of splits aims at.
            own = np.ones(len(ya)) if w is None else w
            q = {"absolute_error": 0.5, "quantile": given.get("quantile", 0.9)}.get(given.get("loss"))
            target = np.eye(kind)[ya][:, 0 if kind > 2 else 1:] if isinstance(kind, int) else (ya if q is None else (ya >= np.quantile(ya, q)) * 1.0)[:, None]
            leaves = []
            for m in f:
                raw = m.decision_function(Xa) if isinstance(kind, int) else m.predict(Xa)
                raw = raw.reshape(len(raw), -1)
                groups = [(c, raw[:, c] == v) for c in range(raw.shape[1]) for v in np.unique(raw[:, c])]
                leaves.append(sum((own[at] @ target[at, c]) ** 2 / max(own[at].sum(), 1e-9) for c, at in groups))
            worst.append((leaves[1] - leaves[0]) / abs(leaves[0]))
        f = [c(random_state=seed, **params).fit(Xa, ya, w) for c in both]
        scores.append([m.score(Xb, yb) for m in f])
    s = np.array(scores)
    d = s[:, 1] - s[:, 0]
    error = d.std(ddof=1) / np.sqrt(SEEDS)
    text = " ".join(f"{k}={v}" for k, v in given.items())
    t = np.array(worst or [0.0])
    # Differences of single trees must be ties: as often for the better as for the worse.
    low = t.mean() < -1e-9 - 3 * t.std() / np.sqrt(len(t))
    flag = " <--" if low or d.mean() < -3 * error - 1e-3 else ""
    bad += bool(flag)
    print(f"{full + ' ' + str(kind) + ' ' + text:100.100} {'-' if 'random' in given else f'{t.min():+.0e} {t.mean():+.0e} {t.max():+.0e}':>24} {s[:, 0].mean():8.4f} {s[:, 1].mean():8.4f} {d.mean():+9.4f} ± {error:.4f}{flag}")
sys.exit(1 if bad else 0)
