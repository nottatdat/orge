"""The estimators of both libraries, and data for them."""

import inspect
import os

import numpy as np
import sklearn
import sklearn.ensemble
import sklearn.linear_model
import sklearn.tree

from orge import ensemble, linear_model, tree
from orge._compat import VERSION

os.environ.setdefault("OMP_NUM_THREADS", "3")
MODULES = {"linear_model": linear_model, "tree": tree, "ensemble": ensemble}
OURS = {name: getattr(m, name) for m in MODULES.values() for name in m.__all__ if hasattr(getattr(m, name), "_parameter_constraints")}
# The classes of the installed scikit-learn, kept before a test can patch it.
THEIRS = {name: getattr(getattr(sklearn, k), name) for k, m in MODULES.items() for name in m.__all__ if name in OURS}
FUNCTIONS = {name: (getattr(m, name), getattr(getattr(sklearn, k), name)) for k, m in MODULES.items() for name in m.__all__ if inspect.isfunction(getattr(m, name))}
CLASSIFIERS = [n for n in OURS if "Classifier" in n or n in ("LogisticRegression", "LogisticRegressionCV", "Perceptron")]
RANDOM = ("Forest", "ExtraTree", "Bagging", "AdaBoost", "SGD", "Perceptron", "RANSAC", "TheilSen")


def data(name, rows=80, seed=0):
    """Features and a target that suits the estimator."""
    r = np.random.RandomState(seed)
    X = r.rand(rows, 4)
    y = 1 + X @ [20.0, 40.0, 0.0, 20.0] + r.rand(rows)
    if name in CLASSIFIERS:
        y = (y > np.median(y)).astype(int)
    return X, np.column_stack([y, 2 * y - X[:, 2]]) if name.startswith("MultiTask") else y


def make(cls, **params):
    """An estimator with few rounds and a fixed seed."""
    names = inspect.signature(cls.__init__).parameters
    usual = {"n_estimators": 5, "random_state": 0}
    if "Hist" in cls.__name__:
        usual["max_iter"] = 5
    if cls.__name__ == "QuantileRegressor":
        usual["alpha"] = 0.01
    return cls(**{k: v for k, v in usual.items() if k in names}, **params)
