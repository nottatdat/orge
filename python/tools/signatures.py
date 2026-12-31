"""Writes the text of a class for the parameters that an installed scikit-learn gives it: docstring, constraints and `__init__`.

usage: signatures.py NAME...      prints them, to compare with our classes when a new scikit-learn is out
       signatures.py --fill FILE  replaces every line `    # SIGNATURE: words for the docstring` below a `class NAME` in FILE

The descriptions of the parameters are our own. `tests/test_signatures.py` compares our classes with scikit-learn's.
"""
import inspect
import numbers
import re
import sys

import numpy as np
import sklearn.ensemble
import sklearn.linear_model
import sklearn.tree
from sklearn.utils import _param_validation as V

# Parameters that scikit-learn dropped before 1.10 and we still take: default, constraints, hint and words. They come after the others.
GONE = '"deprecated"'
HIDE = 'Hidden(StrOptions({"deprecated"}))'
OLD = {
    "algorithm": (GONE, f'StrOptions({{"SAMME", "SAMME.R"}}), {HIDE}', 'Literal["SAMME", "SAMME.R", "deprecated"]', "Old parameter without effect. \"SAMME.R\" is an error."),
    "copy_X": (GONE, f'"boolean", {HIDE}', 'bool | Literal["deprecated"]', "Old parameter without effect."),
    "multi_class": (GONE, f'StrOptions({{"auto", "multinomial", "ovr"}}), {HIDE}', 'Literal["auto", "multinomial", "ovr", "deprecated"]',
                    "Old parameter: an error where it would ask for another model than the usual one."),
    "n_alphas": (GONE, f'Interval(Integral, 1, None, closed="left"), {HIDE}', 'int | Literal["deprecated"]', "Old name for a number in `alphas`."),
    "n_jobs": ("None", "None, Integral", "int | None", "Old parameter: number of threads. It never changes a result."),
    "penalty": (GONE, f'StrOptions({{"elasticnet", "l1", "l2"}}), None, {HIDE}', 'Literal["elasticnet", "l1", "l2", "deprecated"] | None', "Old name for the choice that SHARE makes."),
    "store_cv_values": (GONE, f'"boolean", {HIDE}', 'bool | Literal["deprecated"]', "Old name for `store_cv_results`, with `cv_values_` for `cv_results_`."),
}
OLD_OF = {
    "AdaBoostClassifier": ["algorithm"],
    "LogisticRegression": ["penalty", "multi_class", "n_jobs"],
    "LogisticRegressionCV": ["penalty", "multi_class"],
    "RidgeCV": ["store_cv_values"],
    "RidgeClassifierCV": ["store_cv_values"],
    "TheilSenRegressor": ["copy_X"],
    **dict.fromkeys(["ElasticNetCV", "LassoCV", "MultiTaskElasticNetCV", "MultiTaskLassoCV"], ["n_alphas"]),
}
# Values that 1.10 refuses and older versions took.
WIDER = {
    ("LogisticRegression", "l1_ratio"): (", None", " | None"),
    ("LogisticRegressionCV", "l1_ratios"): (", None", " | None"),
    **{(k, "alphas"): (", None", " | None") for k, v in OLD_OF.items() if v == ["n_alphas"]},
    **{(k, p): (f", Options(Real, {{0}})", "") for k in ("SGDClassifier", "SGDRegressor") for p in ("average", "eta0")},
    **{(k, "power_t"): (', Interval(Real, None, 0, closed="neither")', "") for k in ("SGDClassifier", "SGDRegressor")},
}

WORDS = {
    "C": "Old name for the inverse of `alpha`.",
    "Cs": "Old name for the inverses of `alphas`.",
    "alpha": "Strength of the penalty; 0 means none.",
    "alpha_1": "Shape of the gamma prior over the precision of the noise.",
    "alpha_2": "Rate of the gamma prior over the precision of the noise.",
    "alpha_init": "First value for the precision of the noise; None takes it from the variance of y.",
    "alpha_per_target": "Choose a penalty for every target instead of one for all.",
    "alphas": "Penalties to try: a list, or how many to place along the path where a number is allowed.",
    "average": "Average the coefficients of all steps, or of those after this many rows.",
    "bootstrap": "Draw the rows of every tree with replacement; otherwise see `max_samples`.",
    "bootstrap_features": "Draw the features with replacement.",
    "categorical_features": "Features that hold categories: a mask, positions or column names; \"from_dtype\" takes the categorical columns of a table.",
    "ccp_alpha": "Prune subtrees that gain less than this for every leaf.",
    "class_weight": "Weight of every class: a dict, None for equal ones, or \"balanced\" for weights against their frequency.",
    "compute_score": "Keep the log marginal likelihood of every iteration in `scores_`.",
    "copy": "Accepted for compatibility; X is never changed.",
    "copy_X": "Accepted for compatibility; X is never changed.",
    "criterion": "What a split or a model is judged by.",
    "cv": "Folds: a number, a splitter, or an iterable of (train, test) indices.",
    "dual": "Old parameter of the liblinear solver; the optimum is the same.",
    "early_stopping": "Stop when the score on rows held out no longer improves.",
    "eps": "Length of the path as smallest / largest penalty; for least angle regression, the least pivot of the Cholesky factor.",
    "epsilon": "Size of an error from which on the loss is linear or counts at all.",
    "estimator": "The model to fit repeatedly. Only estimators of this package; None takes the usual one.",
    "eta0": "First learning rate.",
    "fit_intercept": "Fit a constant term.",
    "fit_path": "Keep the whole path in `coef_path_`.",
    "gcv_mode": "How to compute the errors with one row left out.",
    "init": "The model to start from: None, \"zero\" or an estimator of this package.",
    "interaction_cst": "Groups of features that may appear together on a path of a tree.",
    "intercept_scaling": "Old parameter of the liblinear solver.",
    "is_data_valid": "Not supported: Python functions cannot run inside the fit.",
    "is_model_valid": "Not supported: Python functions cannot run inside the fit.",
    "jitter": "Largest random amount to add to y, against ties.",
    "l1_ratio": "Share of the L1 penalty: 0 is ridge, 1 is lasso.",
    "l1_ratios": "Shares of the L1 penalty to try.",
    "l2_regularization": "L2 penalty on the values of the leaves.",
    "lambda_1": "Shape of the gamma prior over the precision of the coefficients.",
    "lambda_2": "Rate of the gamma prior over the precision of the coefficients.",
    "lambda_init": "First value for the precision of the coefficients.",
    "learning_rate": "Factor on the step of every round or row, or the name of its schedule.",
    "link": "Link between the linear part and the mean; \"auto\" follows from `power`.",
    "loss": "The loss to minimize.",
    "max_bins": "Most bins for the values of a feature, without the one for missing values.",
    "max_depth": "Most levels of a tree; None has no limit.",
    "max_features": "Features to look at for a split, or to give to a model: a number, a share, \"sqrt\", \"log2\" or all.",
    "max_iter": "Most iterations, passes over the data or rounds.",
    "max_leaf_nodes": "Most leaves of a tree, best splits first; None has no limit.",
    "max_n_alphas": "Most points of the path at which to compare the folds.",
    "max_samples": "Rows to draw for every tree: a number or a share; None for as many as there are.",
    "max_skips": "Most samples that may be skipped because no model fits them.",
    "max_subpopulation": "Most subsets of rows to look at.",
    "max_trials": "Most samples to draw.",
    "min_impurity_decrease": "Split only if the weighted impurity falls by at least this.",
    "min_samples": "Rows of a sample: a number or a share.",
    "min_samples_leaf": "Fewest rows of a leaf: a number or a share.",
    "min_samples_split": "Fewest rows of a node that may be split: a number or a share.",
    "min_weight_fraction_leaf": "Smallest share of the total weight in a leaf.",
    "monotonic_cst": "For every feature 1 (predictions may only rise with it), -1 (only fall) or 0.",
    "n_estimators": "Number of trees or rounds.",
    "n_iter_no_change": "Rounds without improvement before stopping.",
    "n_jobs": "Number of threads: None for the usual number of the process, -1 for all processors. It never changes a result.",
    "n_nonzero_coefs": "Most coefficients that may differ from zero.",
    "n_subsamples": "Rows of every subset; None for the number of coefficients.",
    "noise_variance": "Variance of the noise; None estimates it by least squares.",
    "oob_score": "Score the model on the rows that a tree did not draw.",
    "penalty": "Kind of the penalty.",
    "positive": "Allow no negative coefficients.",
    "power": "Power of the mean in the variance: 0 normal, 1 Poisson, 2 gamma, 3 inverse Gaussian.",
    "power_t": "Exponent of the \"invscaling\" learning rate.",
    "precompute": "Work on the Gram matrix; it may be given.",
    "quantile": "The quantile to predict.",
    "random_state": "Seed. The random numbers are not those of scikit-learn.",
    "refit": "Fit all rows with the best penalty; otherwise average the coefficients of the folds.",
    "residual_threshold": "Largest error of an inlier; None for the median absolute deviation of y.",
    "scoring": "Name of the score to choose by. Python functions are not supported.",
    "selection": "Order of the coefficients in a pass: \"cyclic\" or \"random\".",
    "shuffle": "Mix the rows before every pass.",
    "solver": "The method. All reach the same optimum within `tol`.",
    "solver_options": "Has no effect: there is no scipy solver to configure.",
    "splitter": "Best split of every feature, or the best of random ones.",
    "stop_n_inliers": "Stop as soon as a sample has this many inliers.",
    "stop_probability": "Stop when a sample without outliers has been drawn with this probability.",
    "stop_score": "Stop as soon as the score on the inliers reaches this.",
    "store_cv_results": "Keep the errors or predictions of every row and penalty in `cv_results_`.",
    "subsample": "Share of the rows to draw for every round.",
    "threshold_lambda": "Drop coefficients whose precision is above this.",
    "tol": "When to stop: the change or error that is small enough.",
    "use_legacy_attributes": "Old layout of the fitted attributes: one entry per class.",
    "validation_fraction": "Share of the rows to hold out for early stopping.",
    "verbose": "Has no effect: nothing is printed.",
    "warm_start": "Continue from the last fit.",
}


def number(v):
    if v is None:
        return "None"
    if isinstance(v, (float, np.floating)) and v == np.finfo(float).eps:
        return "np.finfo(float).eps"
    if isinstance(v, float) and v == np.inf:
        return "np.inf"
    return repr(v)


def quoted(s):
    return f'"{s}"'


def names(options):
    return "{" + ", ".join(quoted(o) for o in sorted(options)) + "}"


def constraint(c):
    """The source text of one constraint."""
    kinds = {numbers.Real: "Real", numbers.Integral: "Integral"}
    if isinstance(c, V.Interval):
        return f'Interval({kinds.get(c.type, "RealNotInt")}, {number(c.left)}, {number(c.right)}, closed="{c.closed}")'
    if isinstance(c, V.StrOptions):
        old = f", deprecated={names(c.deprecated)}" if c.deprecated else ""
        return f"StrOptions({names(c.options)}{old})"
    if isinstance(c, V.Options):
        return f"Options({kinds.get(c.type, 'Real')}, {{{', '.join(number(o) for o in c.options)}}})"
    if isinstance(c, V.Hidden):
        return f"Hidden({constraint(c.constraint)})"
    if isinstance(c, V.HasMethods):
        return f"HasMethods([{', '.join(quoted(m) for m in c.methods)}])"
    if isinstance(c, str):
        return quoted(c)
    if c is None or c is callable:
        return "None" if c is None else "callable"
    return kinds.get(c) or ("np.ndarray" if c is np.ndarray else c.__name__)


def hint(constraints, default):
    out = []
    for c in constraints:
        if isinstance(c, V.StrOptions):
            out.append(f"Literal[{', '.join(quoted(o) for o in sorted(c.options))}]")
        elif isinstance(c, (V.Hidden, V.Options)):
            continue
        elif isinstance(c, V.Interval):
            out.append("int" if c.type is numbers.Integral else "float")
        elif isinstance(c, V.HasMethods) or isinstance(c, str) and c == "cv_object":
            out.append("Any")
        elif isinstance(c, str):
            out += {"boolean": ["bool"], "array-like": ["ArrayLike"], "verbose": ["int", "bool"], "random_state": ["int", "np.random.RandomState", "None"]}[c]
        elif c is callable:
            out.append("Callable")
        else:
            out.append("None" if c is None else "int" if c is numbers.Integral else "np.ndarray" if c is np.ndarray else c.__name__)
    if isinstance(default, str) and default in ("deprecated", "warn"):
        out.append(f'Literal["{default}"]')
    if "Any" in out:
        return "Any"
    out = list(dict.fromkeys(out))
    return " | ".join([o for o in out if o != "None"] + [o for o in out if o == "None"])


def find(name):
    return next(getattr(m, name) for m in (sklearn.linear_model, sklearn.tree, sklearn.ensemble) if name in m.__all__)


def private(c):
    c = c.constraint if isinstance(c, V.Hidden) else c
    return isinstance(c, type) and (c is type or c.__module__.startswith("sklearn."))


def signature(name, words, indent="    "):
    cls = find(name)
    params = [p for p in inspect.signature(cls.__init__).parameters.values() if p.name != "self"]
    # Objects of scikit-learn's private classes cannot be used here.
    rules = {k: [c for c in v if not private(c)] for k, v in cls._parameter_constraints.items()}
    old, share = [(p, *OLD[p]) for p in OLD_OF.get(name, [])], "`l1_ratios` makes" if name.endswith("CV") else "`l1_ratio` and `alpha` make"
    out = [f'"""{words}', "", "Parameters", "----------"]
    for p in params:
        out += [f"{p.name} : default={number(p.default)}", f"    {WORDS[p.name]}"]
    for p, default, _, _, about in old:
        out += [f"{p} : default={default.replace(chr(34), chr(39))}", f"    {about.replace('SHARE makes', share)}"]
    out += ['"""', "", "_parameter_constraints: dict = {"]
    out += [f'    "{p.name}": [{", ".join(constraint(c) for c in rules[p.name])}{WIDER.get((name, p.name), ("", ""))[0]}],' for p in params]
    out += [f'    "{p}": [{rule}],' for p, _, rule, _, _ in old]
    out += ["}", "", "def __init__(", "    self,"]
    starred = False
    for p in params:
        if p.kind is p.KEYWORD_ONLY and not starred:
            out.append("    *,")
            starred = True
        default = quoted(p.default) if isinstance(p.default, str) else number(p.default)
        out.append(f"    {p.name}: {hint(rules[p.name], p.default)}{WIDER.get((name, p.name), ("", ""))[1]} = {default},")
    out += [f"    {p}: {kind} = {default}," for p, default, _, kind, _ in old]
    out += [") -> None:"] + [f"    self.{p.name} = {p.name}" for p in params] + [f"    self.{p} = {p}" for p, *_ in old]
    return "\n".join(indent + line if line else "" for line in out)


def fill(path):
    name, mark, out = None, None, []
    for line in open(path):
        found = re.match(r"class (\w+)", line)
        name = found.group(1) if found else name
        after, mark = mark, re.match(r"    # SIGNATURE: (.*)", line)
        if mark:
            out.append(signature(name, mark.group(1)) + "\n")
        elif not (after and line == "    pass\n"):
            out.append(line)
    open(path, "w").write("".join(out))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fill"]:
        fill(sys.argv[2])
    else:
        for name in sys.argv[1:]:
            print(f"class {name}:\n{signature(name, name)}\n")
