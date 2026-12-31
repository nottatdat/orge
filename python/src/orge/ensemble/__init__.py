"""Forests and boosting with the names, parameters and attributes of `sklearn.ensemble`."""

from .. import _extra  # noqa: F401  first, for its error
from .._elsewhere import elsewhere
from ._boosting import GradientBoostingClassifier, GradientBoostingRegressor
from ._forest import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from ._hist_boosting import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from ._over_trees import AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor

__all__ = [
    "AdaBoostClassifier", "AdaBoostRegressor", "BaggingClassifier", "BaggingRegressor", "ExtraTreesClassifier", "ExtraTreesRegressor", "GradientBoostingClassifier",
    "GradientBoostingRegressor", "HistGradientBoostingClassifier", "HistGradientBoostingRegressor", "RandomForestClassifier", "RandomForestRegressor",
]

__getattr__ = elsewhere(
    "ensemble", {"BaseEnsemble", "IsolationForest", "RandomTreesEmbedding", "StackingClassifier", "StackingRegressor", "VotingClassifier", "VotingRegressor"}
)
