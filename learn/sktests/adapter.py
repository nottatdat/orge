"""The package's classes under the names that the scripts of this folder use, with what only scikit-learn's own tests look at: a few private attributes."""
import inspect

import numpy as np
import sklearn.ensemble
import sklearn.linear_model
import sklearn.tree
from sklearn.base import ClassifierMixin, MetaEstimatorMixin, RegressorMixin, is_classifier  # noqa: F401

import blood  # noqa: F401  finds the package
import orge.ensemble
import orge.linear_model
import orge.tree
from orge.ensemble._forest import Forest
from orge.ensemble._parts import Draws
from orge.tree._tree import BaseDecisionTree, Tree

MIXINS = (MetaEstimatorMixin, RegressorMixin, ClassifierMixin)
CLASSES, FUNCTIONS = {}, {}
for m in ("linear_model", "tree", "ensemble"):
    ours, theirs = getattr(orge, m), getattr(sklearn, m)
    for name in ours.__all__:
        a, b = getattr(ours, name), getattr(theirs, name, None)
        if inspect.isclass(a) and hasattr(a, "_parameter_constraints") and b is not None:
            a.ORIGINAL = b
            CLASSES[name] = a
        elif inspect.isfunction(a) and b is not None and a is not b:
            FUNCTIONS[b] = a

NODE = np.dtype([("value", float), ("count", np.uint32), ("feature_idx", np.intp), ("num_threshold", float), ("missing_go_to_left", np.uint8), ("left", np.uint32), ("right", np.uint32),
                 ("depth", np.uint32), ("is_leaf", np.uint8), ("is_categorical", np.uint8), ("bitset_idx", np.uint32)])


def bitsets(tree):
    """The sets of categories as scikit-learn packs them: eight words of 32 bits per node."""
    sets, extra = tree._model.fact("tree_.sets"), tree._model.fact("tree_.split_extra").astype(np.int64)
    out = np.zeros((tree.node_count, 8), dtype=np.uint32)
    for i, kind in enumerate(tree.split_kind):
        if kind == 1:
            out[i] = np.packbits(sets[extra[i]].astype(np.uint8), bitorder="little").view(np.uint32)
        elif kind == 2:
            out[i, 0] = extra[i]
    return out


class Predictor:
    """The arrays of a tree in Blood under the names that the histogram version has for them."""

    def __init__(self, model, features):
        t = Tree(model, features, None, 1)
        self.nodes = n = np.zeros(t.node_count, dtype=NODE)
        n["value"], n["count"], n["is_leaf"] = t.value[:, 0, 0], t.n_node_samples, t.children_left == -1
        inner = n["is_leaf"] == 0
        for name, v in (("feature_idx", t.feature), ("num_threshold", t.threshold), ("missing_go_to_left", t.missing_go_to_left), ("left", t.children_left), ("right", t.children_right),
                        ("is_categorical", t.split_kind == 1), ("bitset_idx", model.fact("tree_.split_extra"))):
            n[name][inner] = v[inner]
        for i in np.flatnonzero(inner):
            n["depth"][[n["left"][i], n["right"][i]]] = n["depth"][i] + 1
        self.raw_left_cat_bitsets = bitsets(t)[n["is_categorical"] == 1]

    def get_n_leaf_nodes(self):
        return int(self.nodes["is_leaf"].sum())

    def get_max_depth(self):
        return int(self.nodes["depth"].max())


def predictors(self):
    if "_model" not in self.__dict__:
        raise AttributeError("_predictors")
    k = self.n_trees_per_iteration_
    return [[Predictor(self._model.part(i + c), self.n_features_in_) for c in range(k)] for i in range(0, int(self._model.fact("trees")), k)]


def boosting_loss(self):
    """For tests that measure a loss themselves, with the width of the Huber loss from Blood."""
    if "_model" not in self.__dict__:
        raise AttributeError("_loss")
    loss = self.ORIGINAL._get_loss(self, sample_weight=None)
    if self.loss == "huber":
        loss.closs.delta = float(self._model.fact("huber_delta"))
    return loss


def regression_loss(self, xp=None, device=None):
    return self.ORIGINAL(**self.get_params())._get_loss()


def raw(self, X, reset):
    return self._input(X)


def encoder(self):
    return self._codes.columns.named_transformers_["codes"]


def load():
    """Adds the private attributes; no class of ours uses them."""
    Tree._left_cat_bitset = property(bitsets)
    for name, cls in CLASSES.items():
        if name.startswith("HistGradient"):
            cls._predictors = property(predictors)
            cls._raw_predict = lambda self, X: self._ask(X, "raw")
        elif name.startswith("GradientBoosting"):
            cls._loss = property(boosting_loss)
        elif name in ("PoissonRegressor", "GammaRegressor", "TweedieRegressor"):
            cls._get_loss, cls._base_loss = regression_loss, property(regression_loss)
        elif name.startswith("SGD"):
            cls.loss_functions = cls.ORIGINAL.loss_functions
    for cls in (BaseDecisionTree, Forest):
        cls._preprocess_X, cls._categorical_encoder = raw, property(encoder)
    Draws._sample_weight = property(lambda self: self._question("weights")[0])
    Draws._n_samples_bootstrap = property(lambda self: len(self.estimators_samples_[0]) if self.bootstrap else None)
    Draws._max_samples = property(lambda self: len(self.estimators_samples_[0]))
    return {**{c.ORIGINAL: c for c in CLASSES.values()}, **FUNCTIONS}
