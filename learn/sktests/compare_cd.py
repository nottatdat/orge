"""Compares our coordinate descent, least angle and matching pursuit models with scikit-learn's on random data: sktests/compare_cd.py
Prints the largest relative excess of our objective over theirs, and the largest difference of paths."""
import sys
import warnings

import numpy as np
import scipy.sparse as sp
import sklearn.linear_model as L

import adapter

OURS = {c.ORIGINAL.__name__: c for c in (adapter.load(), adapter.CLASSES)[1].values()}
FUNCTIONS = {f.__name__: g for f, g in adapter.FUNCTIONS.items()}
warnings.simplefilter("ignore")
LIMIT = 1e-6
worst = {}


def note(name, value):
    worst[name] = max(worst.get(name, -np.inf), float(value))


def objective(m, X, y, w, alpha, ratio, together):
    X = X.toarray() if sp.issparse(X) else X
    w = np.ones(len(X)) if w is None else w
    Y, C = y.reshape(len(y), -1), np.atleast_2d(m.coef_)
    r = Y - X @ C.T - m.intercept_
    size = np.sqrt((C**2).sum(0)).sum() if together else np.abs(C).sum()
    return (w @ r**2).sum() / (2 * w.sum()) + alpha * ratio * size + alpha * (1 - ratio) / 2 * (C**2).sum()


def data(rng, n, p, targets=1, density=1.0):
    X = rng.standard_normal((n, p)) * rng.uniform(0.3, 3, p) + rng.normal(0, 2, p) * (density == 1)
    if density < 1:
        X = sp.csr_array(X * (rng.random((n, p)) < density))
    C = rng.normal(0, 2, (p, targets)) * (rng.random((p, 1)) < 0.4)
    y = X @ C + rng.standard_normal((n, targets)) + 3
    return X, y[:, 0] if targets == 1 else y


def descent(rng):
    for n, p in ((60, 8), (30, 50), (200, 20)):
        for density in (1.0, 0.2):
            for weighted in (False, True):
                w = rng.uniform(0, 3, n) if weighted else None
                X, y = data(rng, n, p, 1, density)
                for name, ratio in (("Lasso", 1.0), ("ElasticNet", 0.5), ("ElasticNet", 0.05)):
                    for positive in (False, True):
                        for alpha in (0.01, 0.3):
                            how = dict(alpha=alpha, positive=positive, tol=1e-12, max_iter=200000, **({} if name == "Lasso" else {"l1_ratio": ratio}))
                            a, b = OURS[name](**how).fit(X, y, w), getattr(L, name)(**how).fit(X, y, w)
                            fa, fb = (objective(m, X, y, w, alpha, ratio, False) for m in (a, b))
                            note(name + " objective", (fa - fb) / fb)
                            note(name + " dual_gap_", abs(a.dual_gap_) / fb)
        X, y = data(rng, n, p, 3)
        for alpha in (0.01, 0.5):
            how = dict(alpha=alpha, l1_ratio=0.7, tol=1e-12, max_iter=200000)
            a, b = OURS["MultiTaskElasticNet"](**how).fit(X, y), L.MultiTaskElasticNet(**how).fit(X, y)
            fa, fb = (objective(m, X, y, None, alpha, 0.7, True) for m in (a, b))
            note("MultiTaskElasticNet objective", (fa - fb) / fb)
        how = dict(tol=1e-10, max_iter=200000, cv=4)
        for name, extra, targets in (("LassoCV", {}, 1), ("ElasticNetCV", {"l1_ratio": [0.3, 0.9]}, 1), ("MultiTaskLassoCV", {}, 3), ("MultiTaskElasticNetCV", {"l1_ratio": [0.3, 0.9]}, 3)):
            X, y = data(rng, n, p, targets)
            a, b = OURS[name](**how, **extra).fit(X, y), getattr(L, name)(**how, **extra).fit(X, y)
            note(name + " mse_path_", np.max(np.abs(a.mse_path_ / b.mse_path_ - 1)))
            note(name + " alpha_", abs(a.alpha_ / b.alpha_ - 1))
            note(name + " coef_", np.max(np.abs(a.coef_ - b.coef_)))


def excess(X, y, alphas, coefs):
    """By definition all features in use have the same absolute correlation, and no other has more. How far a least angle path is from that, per corner."""
    return (np.abs(X.T @ (y[:, None] - X @ coefs)) / len(X) - alphas).max(0) / alphas[0]


def path_at(alphas, coefs, at):
    return np.array([np.interp(at, alphas[::-1], c[::-1]) for c in coefs])


def angles(rng):
    for n, p in ((60, 8), (30, 50), (200, 20)):
        X, y = data(rng, n, p)
        for precompute in (True, False):
            for name in ("Lars", "LassoLars", "LassoLarsIC", "LarsCV", "LassoLarsCV", "OrthogonalMatchingPursuit", "OrthogonalMatchingPursuitCV"):
                if name == "LassoLarsIC" and p > n:
                    continue
                how = {} if name == "OrthogonalMatchingPursuitCV" else {"precompute": precompute}
                if name == "LassoLars":
                    how["alpha"] = 0.02
                if name == "OrthogonalMatchingPursuit":
                    how["n_nonzero_coefs"] = min(p, 8)
                a, b = OURS[name](**how).fit(X, y), getattr(L, name)(**how).fit(X, y)
                if name in ("Lars", "LarsCV") and p > n:
                    continue  # scikit-learn's path is wrong here, see below
                note(f"{name} coef_ {n}x{p}", np.max(np.abs(a.coef_ - b.coef_)))
                for fact in ("mse_path_", "criterion_"):
                    if hasattr(b, fact) and getattr(a, fact).shape == getattr(b, fact).shape:
                        note(f"{name} {fact} {n}x{p}", np.max(np.abs(getattr(a, fact) / getattr(b, fact) - 1)))
        for method in ("lar", "lasso"):
            (aa, _, ac), (ba, _, bc) = FUNCTIONS["lars_path"](X, y, method=method), L.lars_path(X, y, method=method)
            last = len(ba) - 1
            if method == "lar":
                note(f"lars_path lar by definition {n}x{p}", excess(X, y, aa, ac).max())
                # scikit-learn's path is wrong after a coefficient has changed its sign: only the part before is compared.
                wrong = np.flatnonzero(excess(X, y, ba, bc) > LIMIT)
                if len(wrong):
                    last = wrong[0] - 1
                    print(f"their lars_path lar {n}x{p}: not equiangular from corner {wrong[0]} of {len(ba) - 1}")
            at = np.linspace(max(aa[-1], ba[last], aa[0] * 1e-3), aa[0], 50)
            note(f"lars_path {method} {n}x{p}", np.max(np.abs(path_at(aa, ac, at) - path_at(ba, bc, at))))
        if n > p:
            continue
        a, b = FUNCTIONS["orthogonal_mp"](X, y, n_nonzero_coefs=10), L.orthogonal_mp(X, y, n_nonzero_coefs=10)
        note("orthogonal_mp", np.max(np.abs(a - b)))


rng = np.random.default_rng(1)
descent(rng)
angles(rng)
for k, v in worst.items():
    print(f"{'ok ' if v <= LIMIT else 'BAD'} {k:62} {v:.2e}")
sys.exit(any(v > LIMIT for v in worst.values()))
