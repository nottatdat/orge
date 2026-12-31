"""Writes PARITY.md: one row per estimator and parameter, with its status, a test that proves it and the known difference.

Run after sktests/all.sh and sktests/compare_params.py, with the Python that has scikit-learn 1.10.0: names and defaults come from scikit-learn itself, proofs from the logs of these runs.
Fails if a parameter has neither a test nor a line in NOTES."""
import collections
import inspect
import json
import pathlib
import re
import sys

import sklearn.ensemble as E
import sklearn.linear_model as L
import sklearn.tree as T

ROOT = pathlib.Path(__file__).parent.parent
GROUPS = {
    "Least squares, ridge": "LinearRegression Ridge RidgeCV RidgeClassifier RidgeClassifierCV",
    "Lasso and elastic net": "Lasso LassoCV ElasticNet ElasticNetCV MultiTaskLasso MultiTaskLassoCV MultiTaskElasticNet MultiTaskElasticNetCV lasso_path enet_path",
    "LARS and matching pursuit": "Lars LarsCV LassoLars LassoLarsCV LassoLarsIC lars_path lars_path_gram OrthogonalMatchingPursuit OrthogonalMatchingPursuitCV orthogonal_mp orthogonal_mp_gram",
    "Logistic and generalized linear regression": "LogisticRegression LogisticRegressionCV PoissonRegressor GammaRegressor TweedieRegressor",
    "Stochastic gradient descent": "SGDClassifier SGDRegressor Perceptron",
    "Robust regression": "HuberRegressor QuantileRegressor RANSACRegressor TheilSenRegressor",
    "Bayesian regression": "BayesianRidge ARDRegression",
    "Trees": "DecisionTreeClassifier DecisionTreeRegressor ExtraTreeClassifier ExtraTreeRegressor",
    "Forests, bagging, AdaBoost": "RandomForestClassifier RandomForestRegressor ExtraTreesClassifier ExtraTreesRegressor BaggingClassifier BaggingRegressor AdaBoostClassifier AdaBoostRegressor",
    "Gradient boosting": "GradientBoostingClassifier GradientBoostingRegressor HistGradientBoostingClassifier HistGradientBoostingRegressor",
}
FORESTS = "RandomForestClassifier RandomForestRegressor ExtraTreesClassifier ExtraTreesRegressor"
CD = "Lasso LassoCV ElasticNet ElasticNetCV MultiTaskLasso MultiTaskLassoCV MultiTaskElasticNet MultiTaskElasticNetCV"
PATHS = "lasso_path enet_path lars_path lars_path_gram orthogonal_mp orthogonal_mp_gram"
SCORER = "no Python function as scorer: use a named scorer, or write a loop over `learn.folds` in Blood"

# "estimators, or * . parameter": status, known difference, and a proof if the logs cannot show one. The first line that fits counts.
NOTES = [
    ("LogisticRegression.C", "excluded", "deprecated in 1.10; Blood takes `alpha` = 1/C, the Python package converts"),
    ("LogisticRegressionCV.Cs", "excluded", "deprecated in 1.10; Blood takes `alphas`, the Python package converts"),
    ("LogisticRegression LogisticRegressionCV.dual", "excluded", "deprecated in 1.10; it chooses a way to the same optimum"),
    ("LogisticRegression LogisticRegressionCV.intercept_scaling", "excluded", "deprecated in 1.10; liblinear alone needs it, since it penalizes the intercept. Ours does not"),
    ("LogisticRegressionCV.use_legacy_attributes", "excluded", "deprecated in 1.10; only the new form of the attributes"),
    ("GradientBoostingClassifier GradientBoostingRegressor.criterion", "excluded", "deprecated in 1.10, without effect"),
    ("*.X *.y *.Gram *.n_samples *.return_path *.return_n_iter", None, None),
    (f"{PATHS}.Xy", "partial", "a ready product of X and y is used by the `_gram` functions; the others compute it again. The result is the same", "sktests: the path tests that pass `Xy`"),
    ("lasso_path enet_path.coef_init", "done", "`Data.init` in Blood", "tests/cd_tests: screening and warm starts do not change the solution"),
    ("lasso_path enet_path.params", "done", "`max_iter`, `tol`, `selection`, `random_state`: as for ElasticNet", "sktests: test_enet_path_check_input_false and others"),
    ("lasso_path enet_path.n_alphas", "excluded", "deprecated in 1.10; `alphas` takes a number"),
    ("*.n_jobs", "done", "the caller sets the threads: `orge.Threads(n)`, or `threads=n` on the command line. joblib's backends are out of scope", "tests/*: results do not depend on the number of threads"),
    ("*.verbose", "missing", "prints nothing. Lost: progress of long runs"),
    ("*.copy_X *.copy *.copy_Gram *.copy_Xy", "excluded", "nothing is ever changed in place, as with the value True"),
    ("*.check_input", "excluded", "input is always checked"),
    ("*.sparse_output", "excluded", "a Python type"),
    ("*.metric_params", "excluded", ""),
    (f"{CD} lasso_path enet_path.selection", "done", "`random` draws its own stream; the optimum is the same"),
    ("QuantileRegressor.solver", "done", "every name runs our one simplex method; the optimum is the same"),
    ("QuantileRegressor.solver_options", "missing", "ignored: options of scipy's solvers have no meaning here. Lost: nothing but tuning"),
    ("RANSACRegressor.is_data_valid RANSACRegressor.is_model_valid", "missing", "a Python function. Lost: rules of the user for samples and models; `max_skips` counts samples that cannot be fitted"),
    ("RANSACRegressor.loss", "partial", "the two named losses; no Python function"),
    ("RANSACRegressor.estimator", "partial", "only estimators of this library"),
    ("BaggingClassifier BaggingRegressor AdaBoostClassifier AdaBoostRegressor.estimator", "partial", "only estimators of this library"),
    ("RidgeCV.scoring", "partial", SCORER),
    ("RidgeClassifierCV.scoring", "partial", SCORER + ". With two classes, scikit-learn scores the argmax of one column, so all rows get class 0; ours scores the predictions"),
    ("LogisticRegressionCV.scoring", "partial", SCORER),
    ("HistGradientBoostingClassifier HistGradientBoostingRegressor.scoring", "partial", SCORER + ". A named scorer sees all training rows, not a sample of 10,000"),
    ("GradientBoostingClassifier GradientBoostingRegressor.init", "partial", "`zero` or an estimator of this library; no foreign Python estimator, `DummyClassifier` or pipeline"),
    ("GradientBoostingClassifier GradientBoostingRegressor.max_leaf_nodes", "partial", "orge has no stopping rules for nodes. Together with `min_samples_split` or `min_impurity_decrease`, nodes are cut afterwards, so a tree can have fewer leaves than allowed"),
    ("GradientBoostingClassifier GradientBoostingRegressor HistGradientBoostingClassifier HistGradientBoostingRegressor.max_features", "partial", "drawn features that are constant in the node are not replaced by others; quality is within the seed spread"),
    ("HistGradientBoostingClassifier HistGradientBoostingRegressor.monotonic_cst", "partial", "with absolute error and quantile loss, leaf values are computed again without the bounds, as in scikit-learn"),
    ("HistGradientBoostingClassifier HistGradientBoostingRegressor.interaction_cst", "done", "scikit-learn does not follow the columns that it moves when there are categorical features; ours does"),
    ("HistGradientBoostingClassifier.loss", "done", "`log_loss` is the only value", "compare_boost"),
    ("SGDClassifier SGDRegressor Perceptron.early_stopping", "done", "scikit-learn scores the held-out rows with weights that lack their scale factor, so it stops about 2 epochs early. Scores agree over 700 seeds"),
    ("SGDClassifier SGDRegressor.average", "done", "with an L1 penalty, and with `early_stopping`, scikit-learn's averages are wrong; ours are the mean of the coefficients"),
    ("LassoLarsCV.positive", "done", "scikit-learn's path misses the optimum by up to 1%; ours equals coordinate descent"),
    ("LassoLars.fit_path", "done", "scikit-learn's `coef_` has the shape (1, p) with False; ours has (p,)"),
    ("Lars.precompute", "done", "a Gram matrix of data that are not centred, with an intercept, gives wrong results in scikit-learn without a word"),
    ("Lars LassoLars.jitter", "done", "own random stream", "test_looser: test_jitter_changes_little"),
    ("lars_path lars_path_gram.eps", "done", "", "test_looser: test_path_functions"),
    ("lars_path lars_path_gram.max_iter", "done", "", "test_looser: test_path_functions"),
    ("lars_path_gram.positive", "done", "scikit-learn's last step can miss the optimum", "test_looser: test_positive_path_from_products"),
    ("lasso_path enet_path.eps", "done", "", "test_looser: test_path_functions"),
    ("lasso_path.precompute", "done", "", "test_looser: test_path_functions"),
    ("enet_path.l1_ratio", "done", "", "test_looser: test_path_functions"),
    ("orthogonal_mp_gram.tol", "done", "", "test_looser: test_path_functions"),
    ("orthogonal_mp_gram.norms_squared", "done", "scikit-learn writes into the caller's array", "test_looser: test_path_functions"),
    ("lars_path.method", "done", "`lar` is wrong in scikit-learn after a coefficient changes its sign, and when two features arrive together"),
    ("TheilSenRegressor.max_iter", "done", "0 is an error; scikit-learn ends with an UnboundLocalError"),
    ("RANSACRegressor.min_samples", "done", "0.0 is an error; scikit-learn ends with an UnboundLocalError"),
    ("RANSACRegressor.max_skips", "done", "endless with `max_trials` also infinite, as in scikit-learn", "tests/robust_tests: RANSAC counts its skips and stops at max_skips"),
    ("BayesianRidge.compute_score", "done", "scikit-learn's last score mixes in older coefficients; ours is that of the returned model"),
    ("Lasso ElasticNet MultiTaskLasso MultiTaskElasticNet LogisticRegression PoissonRegressor GammaRegressor TweedieRegressor HuberRegressor.warm_start", "done", "`Data.init` in Blood", "test_looser: test_warm_start_from_the_solution"),
    ("SGDClassifier SGDRegressor Perceptron.warm_start", "done", "`Data.init` in Blood", "test_looser: test_warm_start_goes_on"),
    ("BaggingClassifier BaggingRegressor.warm_start", "done", "the old model is given to `learn.fit`", "test_looser: test_warm_start_adds_trees"),
    (f"{FORESTS}.warm_start", "done", "refused if the classes have changed; scikit-learn goes on with trees that do not fit"),
    ("LogisticRegressionCV.random_state LogisticRegression.random_state", "done", "own random stream (saga, sag); the optimum is the same"),
    ("*.random_state", "done", "own random stream (MT19937): the same seed gives other draws than in scikit-learn"),
]
GENERAL = {
    "LinearRegression": ["`positive=True`: an exact active set method where scikit-learn uses scipy's `nnls`."],
    "Ridge": ["`solver=svd` takes the Cholesky factor if the condition is surely below 1e6, and the SVD otherwise. `solver=lbfgs` (with `positive`) is an exact active set method."],
    "Lasso": ["Sparse data converge along a slightly other way than dense data; both meet the duality gap. Lasso path attributes of several targets are stored as `name.0`, `name.1`, ... in Blood."],
    "ElasticNet": ["`alpha=0` with `positive=True` never converges in scikit-learn if a coefficient ends at 0; ours stops."],
    "SGDClassifier": ["Passive-aggressive models are `learning_rate=pa1` or `pa2`, as scikit-learn 1.10 itself advises. The stopping rule uses the norm of sparse data with the intercept; scikit-learn leaves a part out."],
    "RANSACRegressor": ["Judged by quality over seeds."],
    "TheilSenRegressor": ["At a point that equals the median, scikit-learn's step returns ones; ours stays at the median."],
    "BayesianRidge": ["BayesianRidge and ARDRegression refuse more than 40,000 columns: they need a square matrix of that size. They cannot be trained with `scale=1`."],
    "ARDRegression": ["scikit-learn drops a column of zeros if another one is far larger (a rounding effect of `pinvh`); ours keeps it at 0."],
    "DecisionTreeClassifier": ["Ties between equally good splits go to a feature drawn at random, as in scikit-learn, but from our stream. Graphviz text comes from scikit-learn's own function through the Python package; Blood itself writes text rules."],
    "BaggingClassifier": ["A warning given before an error is lost. The error comes."],
    "AdaBoostClassifier": ["Takes missing values if its trees do; scikit-learn refuses them."],
    "GradientBoostingClassifier": [
        "The trees come from orge's histograms, with a bin for every distinct value, so every threshold is tried. Sparse data are filled in first, which needs the memory of dense data.",
        "`monitor` (a Python function in `fit`) is missing. Lost: own stopping rules. Use `n_iter_no_change`, or staged predictions.",
    ],
    "HistGradientBoostingClassifier": ["Bins are found on 32-bit values, as orge stores them. Python's data frame types reach us only through the Python package; Blood takes the numbers of the categorical columns, from 0."],
}
EVERYWHERE = """- Random methods have their own random stream. The same seed gives other draws than in scikit-learn; quality is compared over seeds.
- Of several convergence warnings of one fit, only the first is kept.
- Python's metadata routing, callbacks, `set_output`, joblib backends and the array API do not exist in Blood; `../python/README.md` says what the package adds.
- LibSVM files are read with single precision (orge's reader)."""
EXCLUDED = """Kernel SVM, LinearSVC, nearest neighbours, naive Bayes, LDA and QDA, neural networks, Gaussian processes, isolation forest, `SGDOneClassSVM`, `RandomTreesEmbedding`, stacking and voting,
GPU and several machines."""


def note(name, param):
    for keys, status, words, *proof in NOTES:
        # "A B.p" is for p of A and B; several such groups may follow each other.
        names = []
        for word in keys.split():
            n, _, p = word.partition(".")
            names.append(n)
            if p:
                if p == param and ("*" in names or name in names):
                    return status, words, proof[0] if proof else ""
                names = []
    return "done", "", ""


tests = collections.defaultdict(list)
# `warm_start` never reaches a call: the package hands over the old model instead. The names of the tests tell.
warm = collections.defaultdict(set)
for log in sorted((ROOT / "sktests/log/ours-builtin").glob("*.jsonl")):
    for line in open(log):
        r = json.loads(line)
        if r["outcome"] == "passed" and r["fits"]:
            for p in r["params"]:
                tests[p].append(r["id"])
            if "warm_start" in r["id"]:
                for n in r["names"]:
                    warm[n].add(r["id"].split("::")[1].split("[")[0])
compared = json.loads((ROOT / "sktests/log/params.json").read_text())


def proof(name, param):
    out = []
    good = [k for k, v in compared.get(name, {}).get(param, {}).items() if v[0]]
    if good:
        out.append(f"compare_params: `{good[0]}`" + (f" and {len(good) - 1} more" if len(good) > 1 else ""))
    if param == "warm_start" and warm[name]:
        out.append("sktests: " + ", ".join(sorted(warm[name])[:2]))
    ids = tests.get(f"{name}.{param}", [])
    if ids:
        functions = sorted({i.split("::")[1].split("[")[0] for i in ids}, key=lambda f: (param not in f, name.lower() not in f.lower(), len(f), f))
        out.append(f"sktests: {functions[0]}" + (f" and {len(functions) - 1} more" if len(functions) > 1 else ""))
    return "; ".join(out)


def cell(v):
    return "" if v is inspect.Parameter.empty else str(v).replace("|", "\\|").replace("\n", " ")


count, unproven, body = collections.Counter(), [], []
for title, names in GROUPS.items():
    body.append(f"\n## {title}\n")
    for name in names.split():
        theirs = next(getattr(m, name) for m in (L, T, E) if hasattr(m, name))
        body.append(f"### {name}\n")
        body += [f"{line}\n" for line in GENERAL.get(name, [])]
        body += ["| parameter | default | status | proven by | known difference |", "|---|---|---|---|---|"]
        for param, v in inspect.signature(theirs).parameters.items():
            status, words, own = note(name, param)
            if status is None:
                continue
            shown = "; ".join(s for s in (proof(name, param), own) if s) if status in ("done", "partial") else ""
            if status in ("done", "partial") and not shown:
                unproven.append(f"{name}.{param}")
            count[status] += 1
            body.append(f"| {param} | {cell(v.default)} | {status} | {shown} | {words} |")
        body.append("")

partial = [line for line in body if re.match(r"\| \w+ \| .* \| (partial|missing) \|", line)]
head = f"""# Parity with scikit-learn 1.10.0

Made by `tools/parity.py`; do not edit by hand. {sum(count.values())} parameters of {sum(len(n.split()) for n in GROUPS.values())} estimators and functions:
{count['done']} done, {count['partial']} partial, {count['missing']} missing, {count['excluded']} excluded.

- **done**: works, and a test or comparison proves it. **partial**: works except for what the last column says. **missing**: has no effect or gives an error.
  **excluded**: deprecated in scikit-learn or a matter of Python.
- `compare_params` is `sktests/compare_params.py`: the parameter with another value than its default, against scikit-learn. `sktests` are scikit-learn's own tests that train with this
  parameter in Blood and pass; those that fail are in `sktests/expected.txt`, each with its reason. `tests/` are our own.

## Everywhere
{EVERYWHERE}

## Excluded
{EXCLUDED}
"""
(ROOT / "PARITY.md").write_text(head + "\n".join(body) + "\n")
print(dict(count))
print("without proof:", unproven)
sys.exit(1 if unproven else 0)
