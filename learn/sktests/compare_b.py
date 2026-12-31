"""Compares our SGD, robust and Bayesian models with scikit-learn's own: compare_b.py [part ...]. Objectives are computed here with numpy for both sides.

Run it after a build. A line with BAD is a difference beyond the limit it names."""
import sys
import warnings

import numpy as np
import sklearn.linear_model as L
from scipy import optimize, sparse
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model._huber import _huber_loss_and_gradient

NAMES = "SGDClassifier SGDRegressor Perceptron HuberRegressor QuantileRegressor RANSACRegressor TheilSenRegressor BayesianRidge ARDRegression LinearRegression".split()
theirs = {n: getattr(L, n) for n in NAMES}
import adapter  # noqa: E402

adapter.load()
ours = {n: adapter.CLASSES[n] for n in NAMES}
warnings.simplefilter("ignore")


def line(name, a, b, bad, note=""):
    print(f"{'BAD' if bad else 'ok ':3} {name:58} theirs {a:.12g} ours {b:.12g} {note}")


def relative(name, a, b, limit=1e-6):
    """Ours may be lower."""
    d = (b - a) / max(abs(a), 1e-300)
    line(name, a, b, not d <= limit, f"relative {d:.1e}")


def data(n, p, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = X @ rng.normal(size=p) * (rng.random() + 1) + rng.standard_t(2, n) + 1.5
    return X, y


def huber():
    for (n, p) in ((200, 5), (60, 20), (30, 50)):
        X, y = data(n, p, n)
        w = np.random.default_rng(1).integers(0, 4, n).astype(float)
        for eps in (1.05, 1.35, 3.0):
            for alpha in (1e-4, 1.0):
                f = []
                for side in (theirs, ours):
                    m = side["HuberRegressor"](epsilon=eps, alpha=alpha, max_iter=20000, tol=1e-9).fit(X, y, w)
                    f.append(_huber_loss_and_gradient(np.r_[m.coef_, m.intercept_, m.scale_], X, y, eps, alpha, w)[0])
                relative(f"huber {n}x{p} epsilon={eps} alpha={alpha}", *f)
    # More columns than rows: the scale falls to its bound, and what is left is 2 epsilon |r|_1 + alpha |b|^2, whose dual has bounds only.
    for seed in range(4):
        X, y = data(20, 30, seed)
        y[::7] += 30
        eps, alpha = 1.35, 0.5
        m = ours["HuberRegressor"](epsilon=eps, alpha=alpha, max_iter=5000, tol=1e-9, fit_intercept=False).fit(X, y)
        K = X @ X.T / (4 * alpha)
        d = optimize.minimize(lambda u: (u @ K @ u - u @ y, 2 * K @ u - y), np.zeros(20), jac=True, method="L-BFGS-B", bounds=[(-2 * eps, 2 * eps)] * 20, options=dict(maxiter=50000, ftol=1e-16, gtol=1e-12))
        value = 2 * eps * abs(y - X @ m.coef_).sum() + alpha * m.coef_ @ m.coef_
        relative(f"huber 20x30 against the dual bound, scale={m.scale_:.1e}, warnings={m.n_iter_ >= 5000}", -d.fun, value)


def quantile():
    for (n, p) in ((40, 3), (300, 10), (30, 60)):
        for seed in range(2):
            X, y = data(n, p, seed)
            if seed:
                X, y = np.round(X), np.round(y)
            w = np.random.default_rng(1).integers(0, 4, n).astype(float)
            for q in (0.1, 0.5, 0.83):
                for alpha in (0.0, 0.01, 0.2):
                    for sp in (False, True):
                        Z = sparse.csc_array(X) if sp else X
                        f = []
                        for side in (theirs, ours):
                            m = side["QuantileRegressor"](quantile=q, alpha=alpha).fit(Z, y, w)
                            r = y - X @ m.coef_ - m.intercept_
                            f.append((w * np.maximum(q * r, (q - 1) * r)).sum() / w.sum() + alpha * abs(m.coef_).sum())
                        if f[0] < 1e-9:
                            line(f"quantile {n}x{p} q={q} alpha={alpha} (exact fit)", *f, f[1] > 1e-9)
                        else:
                            relative(f"quantile {n}x{p} seed={seed} q={q} alpha={alpha} sparse={sp}", *f, 1e-9)


def bayes():
    for name in ("BayesianRidge", "ARDRegression"):
        for (n, p) in ((100, 8), (20, 30), (12, 12)):
            X, y = data(n, p, n)
            for w in (None, "w"):
                if w and name == "ARDRegression":
                    continue
                more = {} if w is None else {"sample_weight": np.random.default_rng(1).integers(1, 4, n).astype(float)}
                a, b = (s[name](compute_score=True, max_iter=30, tol=1e-12).fit(X, y, **more) for s in (theirs, ours))
                T = X[:5] + 0.5
                for what in ("coef_", "intercept_", "alpha_", "lambda_", "sigma_", "std", "scores_"):
                    u, v = ((m.predict(T, return_std=True)[1] if what == "std" else np.asarray(getattr(m, what))) for m in (a, b))
                    if what == "scores_" and name == "BayesianRidge":
                        u, v = u[:-1], v[:-1]
                    d = np.inf if u.shape != v.shape else abs(u - v).max() / abs(u).max()
                    print(f"{'ok ' if d < 1e-6 else 'BAD'} {name} {n}x{p} weights={w} {what}: largest relative difference {d:.1e}")


def sgd():
    seeds = range(10)
    for name, options in [("SGDClassifier", dict(loss=l, penalty=p)) for l in ("hinge", "log_loss", "modified_huber", "squared_hinge", "perceptron") for p in ("l2", "l1", "elasticnet")] + [
        ("SGDClassifier", dict(loss="log_loss", average=True)), ("SGDClassifier", dict(early_stopping=True)), ("SGDClassifier", dict(learning_rate="adaptive", eta0=0.1)),
        ("SGDClassifier", dict(learning_rate="pa1", penalty=None, eta0=0.1)), ("Perceptron", {}),
    ] + [("SGDRegressor", dict(loss=l)) for l in ("squared_error", "huber", "epsilon_insensitive", "squared_epsilon_insensitive")] + [
        ("SGDRegressor", dict(average=True)), ("SGDRegressor", dict(penalty="l1", alpha=0.01)), ("SGDRegressor", dict(early_stopping=True)), ("SGDRegressor", dict(learning_rate="pa2", loss="epsilon_insensitive", penalty=None, eta0=0.01)),
    ]:
        if name == "SGDRegressor":
            X, y = make_regression(1500, 20, n_informative=10, noise=20.0, random_state=0)
            y = y / y.std()
        else:
            X, y = make_classification(1500, 20, n_informative=8, n_classes=3, random_state=0)
        s = [np.array([side[name](random_state=k, **options).fit(X[:1000], y[:1000]).score(X[1000:], y[1000:]) for k in seeds]) for side in (theirs, ours)]
        spread = np.sqrt((s[0].var(ddof=1) + s[1].var(ddof=1)) / len(seeds))
        gap = s[1].mean() - s[0].mean()
        line(f"{name} {options}", s[0].mean(), s[1].mean(), gap < -max(3 * spread, 1e-3), f"spread of a seed {s[0].std(ddof=1):.1e} {s[1].std(ddof=1):.1e}, gap {gap / max(spread, 1e-300):.1f} standard errors")


def sgd_exact():
    """Without shuffling nothing is random, so the coefficients have to be the same.

    The data are small and `alpha` is 1 for the rate `optimal`: larger steps make the run chaotic, and then scikit-learn differs as much from itself after a change
    of X in the last digit. With an L1 penalty scikit-learn's average is not the mean of its coefficients, so there ours is compared with that mean."""
    X, y = make_classification(300, 8, n_informative=6, n_redundant=0, n_classes=3, random_state=0)
    X[abs(X) < 0.3] = 0
    X = X / 5
    r = X @ np.arange(8) / 10 + np.random.default_rng(0).normal(size=300)
    w = np.random.default_rng(1).integers(0, 4, 300).astype(float)
    count = 0
    for name in ("SGDClassifier", "SGDRegressor"):
        kinds = ["squared_error", "huber", "epsilon_insensitive", "squared_epsilon_insensitive"] + ["hinge", "log_loss", "modified_huber", "squared_hinge", "perceptron"] * (name == "SGDClassifier")
        for loss in kinds:
            rates = ["constant", "optimal", "invscaling", "adaptive"] + ["pa1", "pa2"] * (loss == ("hinge" if name == "SGDClassifier" else "epsilon_insensitive"))
            for rate in rates:
                for penalty in (None, "l2", "l1", "elasticnet"):
                    for average in (False, 50):
                        for sp in (False, True):
                            Z = sparse.csr_array(X) if sp else X
                            o = dict(loss=loss, learning_rate=rate, penalty=penalty, average=average, shuffle=False, max_iter=7, tol=None, eta0=0.01, alpha=1.0 if rate == "optimal" else 0.01)
                            if average and penalty in ("l1", "elasticnet"):
                                continue
                            a, b = (s[name](**o).fit(Z, y if name == "SGDClassifier" else r, sample_weight=w) for s in (theirs, ours))
                            u, v = (np.r_[m.coef_.ravel(), np.ravel(m.intercept_)] for m in (a, b))
                            d = abs(u - v).max() / max(1e-300, abs(u).max())
                            count += 1
                            if not d < 1e-9:
                                print(f"BAD {name} sparse={sp} {o}: largest relative difference {d:.1e}")
    print(count, "combinations")
    f = lambda m: np.r_[m.coef_.ravel(), np.ravel(m.intercept_)]
    for penalty in ("l1", "elasticnet"):
        o = dict(penalty=penalty, learning_rate="constant", eta0=0.01, alpha=0.01, shuffle=False, max_iter=1, tol=None)
        gaps = []
        for side in (theirs, ours):
            mean = np.mean([f(side["SGDRegressor"](**o).fit(X[:k], r[:k])) for k in range(1, 121)], axis=0)
            gaps.append(abs(f(side["SGDRegressor"](average=True, **o).fit(X[:120], r[:120])) - mean).max())
        line(f"average with {penalty}: distance from the mean", *gaps, gaps[1] > 1e-12)


def sgd_seeds():
    """More seeds for the settings with the largest gaps in `sgd`."""
    X, y = make_classification(1500, 20, n_informative=8, n_classes=3, random_state=0)
    for o in (dict(loss="hinge"), dict(loss="log_loss"), dict(loss="squared_hinge"), dict(loss="squared_hinge", penalty="elasticnet"), dict(early_stopping=True), dict(learning_rate="pa1", penalty=None, eta0=0.1)):
        count = 600 if "early_stopping" in o else 150
        s = [np.array([side["SGDClassifier"](random_state=k, **o).fit(X[:1000], y[:1000]).score(X[1000:], y[1000:]) for k in range(count)]) for side in (theirs, ours)]
        se = np.sqrt((s[0].var(ddof=1) + s[1].var(ddof=1)) / count)
        gap = s[1].mean() - s[0].mean()
        line(f"{count} seeds {o}", s[0].mean(), s[1].mean(), gap < -3 * se, f"gap {gap / se:.1f} standard errors")


def sampling():
    """RANSAC and Theil-Sen draw random subsets: errors of the coefficients over several data sets."""
    for name, options in (("RANSACRegressor", {}), ("TheilSenRegressor", dict(max_subpopulation=500))):
        errors = [[], []]
        for seed in range(10):
            rng = np.random.default_rng(seed)
            X, w = rng.normal(size=(80, 3)), rng.normal(size=3) * 5
            y = X @ w + 0.1 * rng.normal(size=80)
            y[:12] += 40
            for side, out in zip((theirs, ours), errors):
                inner = {"estimator": side["LinearRegression"]()} if name == "RANSACRegressor" else {}
                m = side[name](random_state=seed, **options, **inner).fit(X, y)
                out.append(np.linalg.norm(getattr(m, "estimator_", m).coef_ - w))
        a, b = np.array(errors)
        se = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 10)
        line(name + " error of the coefficients", a.mean(), b.mean(), b.mean() - a.mean() > 3 * se, f"standard error {se:.1e}")
    # Every subset in use: no randomness.
    X, y = data(25, 2, 0)
    a, b = (s["TheilSenRegressor"](tol=1e-10, max_iter=10000).fit(X, y) for s in (theirs, ours))
    d = abs(np.r_[a.coef_, a.intercept_] - np.r_[b.coef_, b.intercept_]).max()
    line("TheilSen, all subsets: largest difference", 0, d, d > 1e-6)


for part in sys.argv[1:] or ("huber", "quantile", "bayes", "sgd", "sgd_exact", "sgd_seeds", "sampling"):
    globals()[part]()
