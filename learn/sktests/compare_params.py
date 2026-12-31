"""Every parameter of every estimator with another value than its default, against scikit-learn. Results go to log/params.json, which tools/parity.py reads.

Estimators with one right answer must give the same predictions (relative to the spread of the targets). The others are compared by their scores on held-out data over many
data sets and seeds: the mean difference must be below 4 standard errors or 0.002, with a second run on more data where it is not.

usage: compare_params.py [start of an estimator's name]"""
import json
import pathlib
import sys
import warnings

import numpy as np
import sklearn.ensemble as E
import sklearn.linear_model as L
import sklearn.tree as T
from sklearn.datasets import make_classification, make_friedman1, make_regression
from sklearn.model_selection import KFold

import adapter
import blood

warnings.filterwarnings("ignore")
originals = {n: getattr(m, n) for m in (E, L, T) for n in m.__all__}
adapter.load()
OURS = adapter.CLASSES
LOG = pathlib.Path(__file__).parent / "log" / "params.json"


def friedman(seed, n=300):
    return make_friedman1(n, noise=0.5, random_state=seed)


def linear(seed, n=120):
    X, y = make_regression(n, 12, n_informative=6, noise=5.0, random_state=seed)
    return X, y / 10 + 3


def low(seed, n=200):
    X, y = linear(seed, n)
    return X[:, :3], y


def outliers(seed, n=200):
    X, y = make_regression(n, 4, noise=2.0, random_state=seed)
    r = np.random.RandomState(seed)
    at = r.rand(n) < 0.2
    y[at] += 300 * r.rand(at.sum())
    return X, y / 10


def positive(seed, n=200):
    X, y = linear(seed, n)
    return X, np.exp((y - y.mean()) / y.std() / 2) + 0.1


def many(seed):
    X, y = linear(seed)
    return X, np.column_stack([y, X[:, 0] - X[:, 3] + 1])


def classes(k, sep=1.0):
    return lambda seed, n=300: make_classification(n, 10, n_informative=5, n_classes=k, class_sep=sep, flip_y=0.05, random_state=seed)


tight = {"tol": 1e-10, "max_iter": 100000}
penal = {"alpha": 0.1, **tight}
sgd = {"penalty": "l1 elasticnet None", "alpha": 0.01, "l1_ratio": 0.7, "fit_intercept": False, "max_iter": 7, "tol": 0.1, "shuffle": False, "epsilon": 0.5, "learning_rate": "constant adaptive pa1 pa2", "eta0": 0.05,
       "power_t": 0.4, "early_stopping": True, "validation_fraction": 0.3, "n_iter_no_change": 2, "average": True}
grown = {"max_depth": 3, "min_samples_split": 20, "min_samples_leaf": 7, "min_weight_fraction_leaf": 0.05, "max_leaf_nodes": 9, "min_impurity_decrease": 0.01, "ccp_alpha": 0.005}
signs = [1, 0, -1, 0, 0, 0, 0, 0, 0, 0]
wood = {**grown, "n_estimators": 7, "bootstrap": None, "max_features": 0.5, "max_samples": 0.4, "monotonic_cst": [signs]}
# estimator: (data, base parameters, values to try, whether the answer is unique). A text holds several values; a list holds values of other types.
CASES = {
    "LinearRegression": (linear, {}, {"fit_intercept": False, "positive": True, "tol": 1e-3}, True),
    "Ridge": (linear, {"tol": 1e-11, "max_iter": 100000}, {"alpha": 7.0, "fit_intercept": False, "max_iter": 3000, "tol": 1e-9, "solver": "svd cholesky lsqr sparse_cg sag saga", "positive": True}, True),
    "RidgeCV": (linear, {}, {"alphas": [[0.5, 3.0]], "fit_intercept": False, "scoring": "neg_mean_absolute_error", "cv": 3, "gcv_mode": "svd eigen", "store_cv_results": True, "alpha_per_target": True}, True),
    "RidgeClassifier": (classes(3), {"tol": 1e-11, "max_iter": 100000}, {"alpha": 50.0, "fit_intercept": False, "max_iter": 3000, "tol": 1e-9, "class_weight": "balanced", "solver": "svd cholesky", "positive": True}, True),
    "RidgeClassifierCV": (classes(3), {}, {"alphas": [[5.0, 300.0]], "fit_intercept": False, "scoring": "accuracy", "cv": 3, "class_weight": "balanced", "store_cv_results": True}, True),
    "Lasso": (linear, penal, {"alpha": 0.7, "fit_intercept": False, "precompute": True, "positive": True, "selection": "random", "max_iter": 50000, "tol": 1e-8}, True),
    "LassoCV": (linear, tight, {"eps": 0.05, "alphas": 9, "fit_intercept": False, "precompute": [True, False], "positive": True, "selection": "random", "cv": 3, "max_iter": 50000, "tol": 1e-8}, True),
    "ElasticNet": (linear, penal, {"alpha": 0.7, "l1_ratio": 0.9, "fit_intercept": False, "precompute": True, "positive": True, "selection": "random", "max_iter": 50000, "tol": 1e-8}, True),
    "ElasticNetCV": (linear, tight, {"l1_ratio": 0.9, "eps": 0.05, "alphas": 9, "fit_intercept": False, "precompute": [True, False], "positive": True, "selection": "random", "cv": 3, "max_iter": 50000, "tol": 1e-8}, True),
    "MultiTaskLasso": (many, penal, {"alpha": 0.7, "fit_intercept": False, "selection": "random", "max_iter": 50000, "tol": 1e-8}, True),
    "MultiTaskLassoCV": (many, tight, {"eps": 0.05, "alphas": 9, "fit_intercept": False, "selection": "random", "cv": 3, "max_iter": 50000, "tol": 1e-8}, True),
    "MultiTaskElasticNet": (many, penal, {"alpha": 0.7, "l1_ratio": 0.9, "fit_intercept": False, "selection": "random", "max_iter": 50000, "tol": 1e-8}, True),
    "MultiTaskElasticNetCV": (many, tight, {"l1_ratio": 0.9, "eps": 0.05, "alphas": 9, "fit_intercept": False, "selection": "random", "cv": 3, "max_iter": 50000, "tol": 1e-8}, True),
    "LogisticRegression": (classes(3), {"tol": 1e-8, "max_iter": 5000}, {"alpha": 0.01, "fit_intercept": False, "class_weight": "balanced", "solver": "lbfgs newton-cg newton-cholesky sag saga", "tol": 1e-6, "max_iter": 3000, "l1_ratio": None}, True),
    "LogisticRegressionCV": (classes(2), {"tol": 1e-8, "max_iter": 5000, "scoring": "neg_log_loss"}, {"alphas": [4, [0.01, 1.0]], "l1_ratios": None, "fit_intercept": False, "cv": 3, "scoring": "accuracy roc_auc", "solver": "newton-cholesky", "tol": 1e-7, "max_iter": 3000, "class_weight": "balanced", "refit": False}, True),
    "PoissonRegressor": (positive, {"tol": 1e-9, "max_iter": 10000}, {"alpha": 0.1, "l1_ratio": None, "fit_intercept": False, "solver": "newton-cholesky", "max_iter": 5000, "tol": 1e-8}, True),
    "GammaRegressor": (positive, {"tol": 1e-9, "max_iter": 10000}, {"alpha": 0.1, "l1_ratio": None, "fit_intercept": False, "solver": "newton-cholesky", "max_iter": 5000, "tol": 1e-8}, True),
    "TweedieRegressor": (positive, {"tol": 1e-9, "max_iter": 10000}, {"power": [1.5, 3.0], "alpha": 0.1, "l1_ratio": None, "fit_intercept": False, "link": "log", "solver": "newton-cholesky", "max_iter": 5000, "tol": 1e-8}, True),
    "HuberRegressor": (outliers, {"tol": 1e-9, "max_iter": 10000}, {"epsilon": 2.0, "alpha": 1.0, "fit_intercept": False, "max_iter": 5000, "tol": 1e-8}, True),
    "QuantileRegressor": (linear, {"alpha": 0.01}, {"quantile": 0.8, "alpha": 0.1, "fit_intercept": False, "solver": "highs-ds highs-ipm"}, True),
    "RANSACRegressor": (outliers, {}, {"min_samples": 20, "residual_threshold": 2.0, "max_trials": 20, "max_skips": 5, "stop_n_inliers": 120, "stop_score": 0.9, "stop_probability": 0.5, "loss": "squared_error"}, False),
    "TheilSenRegressor": (low, {}, {"fit_intercept": False, "max_subpopulation": 500, "n_subsamples": 20, "max_iter": 20, "tol": 1e-2}, False),
    "BayesianRidge": (linear, {"tol": 1e-10, "max_iter": 3000}, {"max_iter": 2, "tol": 1e-2, "alpha_1": 2.0, "alpha_2": 5.0, "lambda_1": 2.0, "lambda_2": 5.0, "alpha_init": 3.0, "lambda_init": 1e-2, "compute_score": True, "fit_intercept": False}, True),
    "ARDRegression": (linear, {}, {"max_iter": 3, "tol": 1e-7, "alpha_1": 2.0, "alpha_2": 5.0, "lambda_1": 2.0, "lambda_2": 0.1, "compute_score": True, "threshold_lambda": 5.0, "fit_intercept": False}, True),
    "Lars": (linear, {}, {"fit_intercept": False, "precompute": [True, False], "n_nonzero_coefs": 4, "eps": 1e-12, "fit_path": False}, True),
    "LassoLars": (linear, {"alpha": 0.1}, {"alpha": 0.5, "fit_intercept": False, "precompute": [True, False], "max_iter": 5, "eps": 1e-12, "fit_path": False, "positive": True}, True),
    "LarsCV": (linear, {}, {"fit_intercept": False, "max_iter": 5, "precompute": [True, False], "cv": 3, "max_n_alphas": 20, "eps": 1e-12}, True),
    "LassoLarsCV": (linear, {}, {"fit_intercept": False, "max_iter": 5, "precompute": [True, False], "cv": 3, "max_n_alphas": 20, "eps": 1e-12, "positive": True}, True),
    "LassoLarsIC": (linear, {}, {"criterion": "bic", "fit_intercept": False, "precompute": [True, False], "max_iter": 5, "eps": 1e-12, "positive": True, "noise_variance": 0.5}, True),
    "OrthogonalMatchingPursuit": (linear, {}, {"n_nonzero_coefs": 5, "tol": 30.0, "fit_intercept": False, "precompute": [True, False]}, True),
    "OrthogonalMatchingPursuitCV": (linear, {}, {"fit_intercept": False, "max_iter": 3, "cv": 3}, True),
    "SGDClassifier": (classes(2), {}, {"loss": "log_loss modified_huber squared_hinge perceptron squared_error huber", **sgd, "class_weight": "balanced"}, False),
    "SGDRegressor": (linear, {}, {"loss": "huber epsilon_insensitive squared_epsilon_insensitive", **sgd}, False),
    "Perceptron": (classes(2), {}, {k: v for k, v in sgd.items() if k not in ("epsilon", "learning_rate", "power_t", "average")} | {"penalty": "l2 l1 elasticnet", "class_weight": "balanced"}, False),
    "DecisionTreeClassifier": (classes(2), {}, {"monotonic_cst": [signs], "criterion": "entropy", "splitter": "random", **grown, "max_features": 3, "class_weight": "balanced"}, False),
    "DecisionTreeRegressor": (friedman, {}, {"criterion": "absolute_error", "splitter": "random", **grown, "max_features": 3, "monotonic_cst": [signs]}, False),
    "ExtraTreeClassifier": (classes(2), {}, {"monotonic_cst": [signs], "criterion": "entropy", "splitter": "best", **grown, "max_features": 3, "class_weight": "balanced"}, False),
    "ExtraTreeRegressor": (friedman, {}, {"criterion": "absolute_error", "splitter": "best", **grown, "max_features": 3, "monotonic_cst": [signs]}, False),
    "RandomForestClassifier": (classes(2), {"n_estimators": 15}, {"criterion": "entropy", **wood, "oob_score": True, "class_weight": "balanced balanced_subsample"}, False),
    "RandomForestRegressor": (friedman, {"n_estimators": 15}, {"criterion": "absolute_error friedman_mse", **wood, "oob_score": True}, False),
    "ExtraTreesClassifier": (classes(2), {"n_estimators": 15}, {"criterion": "entropy", **wood, "oob_score": None, "class_weight": "balanced"}, False),
    "ExtraTreesRegressor": (friedman, {"n_estimators": 15}, {"criterion": "absolute_error", **wood, "oob_score": None}, False),
    "BaggingClassifier": (classes(3), {}, {"n_estimators": 4, "max_samples": 0.3, "max_features": 0.4, "bootstrap": False, "bootstrap_features": True, "oob_score": True}, False),
    "BaggingRegressor": (friedman, {}, {"n_estimators": 4, "max_samples": 0.3, "max_features": 0.4, "bootstrap": False, "bootstrap_features": True, "oob_score": True}, False),
    "AdaBoostClassifier": (classes(3), {}, {"n_estimators": 10, "learning_rate": 0.3}, False),
    "AdaBoostRegressor": (friedman, {}, {"n_estimators": 10, "learning_rate": 0.3, "loss": "square exponential"}, False),
    "GradientBoostingClassifier": (classes(2), {"n_estimators": 30}, {"loss": "exponential", "learning_rate": 0.3, "n_estimators": 9, "subsample": 0.6, **grown, "max_depth": 5, "init": "zero", "max_features": 3, "validation_fraction": None, "n_iter_no_change": 3, "tol": None}, False),
    "GradientBoostingRegressor": (friedman, {"n_estimators": 30}, {"loss": "absolute_error huber quantile", "learning_rate": 0.3, "n_estimators": 9, "subsample": 0.6, **grown, "max_depth": 5, "init": "zero", "max_features": 3, "alpha": None, "validation_fraction": None, "n_iter_no_change": 3, "tol": None}, False),
    "HistGradientBoostingClassifier": (classes(2), {"max_iter": 30}, {"learning_rate": 0.3, "max_iter": 9, "max_leaf_nodes": 5, "max_depth": 3, "min_samples_leaf": 40, "l2_regularization": 9.0, "max_features": 0.4, "max_bins": 12, "monotonic_cst": [signs],
                                       "interaction_cst": "no_interactions", "early_stopping": True, "scoring": None, "validation_fraction": None, "n_iter_no_change": None, "tol": None, "class_weight": "balanced"}, False),
    "HistGradientBoostingRegressor": (lambda s: (lambda d: (d[0], np.abs(d[1]) + 0.1))(friedman(s)), {"max_iter": 30}, {"loss": "absolute_error gamma poisson", "quantile": None, "learning_rate": 0.3, "max_iter": 9, "max_leaf_nodes": 5, "max_depth": 3, "min_samples_leaf": 40,
                                      "l2_regularization": 9.0, "max_features": 0.4, "max_bins": 12, "monotonic_cst": [signs], "interaction_cst": "pairwise", "early_stopping": True, "scoring": None, "validation_fraction": None, "n_iter_no_change": None, "tol": None}, False),
}
# Parameters that need another one with them.
WITH = {
    "l1_ratio": [{"l1_ratio": 0.5, "solver": "saga"}], "l1_ratios": [{"l1_ratios": (0.2, 0.8), "solver": "saga"}], "bootstrap": [{"bootstrap": True}, {"bootstrap": False}], "alpha": [{"loss": "quantile", "alpha": 0.6}],
    "validation_fraction": [{"validation_fraction": 0.4, "early_stopping": True, "n_iter_no_change": 4}], "scoring": [{"early_stopping": True, "scoring": "loss"}], "n_iter_no_change": [{"early_stopping": True, "n_iter_no_change": 2}],
    "tol": [{"early_stopping": True, "tol": 0.02, "n_iter_no_change": 2}], "quantile": [{"loss": "quantile", "quantile": 0.3}], "oob_score": [{"oob_score": True, "bootstrap": True}],
}
GRADIENT = {"validation_fraction": [{"validation_fraction": 0.4, "n_iter_no_change": 4}], "tol": [{"tol": 0.02, "n_iter_no_change": 2}]}
GLM = {"l1_ratio": [{"l1_ratio": 0.5, "alpha": 0.1, "solver": "newton-cd"}]}
# With max_samples, forests need a bootstrap.
FOREST = {"max_samples": [{"max_samples": 0.4, "bootstrap": True}]}


def settings(name, key, v):
    if v is None:
        own = GRADIENT if name.startswith("Gradient") else GLM if name in ("PoissonRegressor", "GammaRegressor", "TweedieRegressor") else {}
        return own.get(key) or WITH[key]
    if key == "max_samples" and name.startswith("ExtraTrees"):
        return FOREST[key]
    if key in ("max_leaf_nodes",) and name.startswith("Gradient"):
        return [{key: v, "max_depth": None}]
    values = [None if w == "None" else w for w in v.split(" ")] if isinstance(v, str) else v if isinstance(v, list) else [v]
    more = {"l1_ratio": {"penalty": "elasticnet"}, "epsilon": {"loss": "huber"}, "power_t": {"learning_rate": "invscaling"}, "validation_fraction": {"early_stopping": True}, "n_iter_no_change": {"early_stopping": True}}.get(key, {}) \
        if name in ("SGDClassifier", "SGDRegressor", "Perceptron") else {}
    if key == "learning_rate" and name.startswith("SGD"):
        more = {"eta0": 0.05}
        if name == "SGDRegressor":
            return [{key: w, "eta0": 0.05, **({"loss": "epsilon_insensitive"} if w.startswith("pa") else {})} for w in values]
    return [{key: w, **{k: x for k, x in more.items() if k in OURS[name]._parameter_constraints}} for w in values]


def against_descent(seeds):
    """The errors along the path of LassoLarsCV against scikit-learn's own coordinate descent. Its positive LARS path misses the optimum by up to 1%, ours does not."""
    worst = 0.0
    for seed in seeds:
        X, y = linear(seed)
        m = OURS["LassoLarsCV"](positive=True).fit(X, y)
        for f, (a, b) in enumerate(KFold(5).split(X)):
            for i in range(1, len(m.cv_alphas_), 8):
                best = originals["Lasso"](alpha=m.cv_alphas_[i], positive=True, tol=1e-13, max_iter=10**6).fit(X[a], y[a])
                worst = max(worst, abs(m.mse_path_[i, f] - np.mean((y[b] - best.predict(X[b])) ** 2)))
    return worst


def numbers(m, X):
    for kind in ("predict_proba", "decision_function", "predict"):
        if hasattr(m, kind):
            # With fit_path=False, LassoLars of scikit-learn gives one row of coefficients too many dimensions.
            return np.squeeze(np.asarray(getattr(m, kind)(X), dtype=float))


def same(name, data, params, seeds):
    worst = 0.0
    for seed in seeds:
        X, y = data(seed)
        a, b = (numbers(c[name](**params).fit(X, y), X) for c in (originals, OURS))
        worst = max(worst, float(np.max(abs(a - b)) / max(np.std(a), 1e-12)))
    return worst


def scores(name, data, params, seeds):
    d = []
    for seed in seeds:
        X, y = data(seed)
        half = len(X) * 2 // 3
        p = {**params, **({"random_state": seed} if "random_state" in OURS[name]._parameter_constraints else {})}
        fitted = [c[name](**p).fit(X[:half], y[:half]) for c in (originals, OURS)]
        # A line through a few outliers has an R2 of minus thousands, which hides everything else. So RANSAC is judged by the share of good predictions.
        d.append([np.mean(abs(m.predict(X[half:]) - y[half:]) < 1) if name == "RANSACRegressor" else m.score(X[half:], y[half:]) for m in fitted])
    d = np.array(d)
    d = d[:, 1] - d[:, 0]
    error = d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(error), bool(abs(d.mean()) <= max(4 * error, 0.002))


if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else ""
    log = json.loads(LOG.read_text()) if LOG.exists() else {}
    bad = 0
    for name, (data, base, tries, unique) in CASES.items():
        if not name.startswith(want):
            continue
        for key, v in tries.items():
            for given in settings(name, key, v):
                params = {**base, **given}
                text = " ".join(f"{k}={w}" for k, w in given.items())
                try:
                    if name == "LassoLarsCV" and key == "positive":
                        got = against_descent(range(3))
                        ok, words = got < 1e-9, f"{got:.1e} from the optimum by coordinate descent; scikit-learn's LARS misses it"
                    elif unique:
                        got = same(name, data, params, range(4))
                        ok, words = got < 1e-4, f"{got:.1e}"
                    else:
                        mean, error, ok = scores(name, data, params, range(20))
                        if not ok:
                            mean, error, ok = scores(name, data, params, range(1000, 1100))
                        words = f"{mean:+.4f} ± {error:.4f}"
                except Exception as e:
                    ok, words = False, f"{type(e).__name__}: {e}"[:150]
                bad += not ok
                log.setdefault(name, {}).setdefault(key, {})[text] = [bool(ok), words]
                if not ok or want:
                    print(f"{name:32} {text:60} {words}{'' if ok else '  <--'}", flush=True)
    LOG.write_text(json.dumps(log, indent=0))
    left = {n: [k for k in d if k not in log.get(n, {}) and k not in ("random_state", "classes", "t", "estimator", "categorical_features", "solver_options", "jitter")] for n, d in blood.DEFAULTS.items() if n in CASES}
    print(f"{bad} differ; without a comparison: { {n: k for n, k in left.items() if k and n.startswith(want)} }")
    sys.exit(1 if bad else 0)
