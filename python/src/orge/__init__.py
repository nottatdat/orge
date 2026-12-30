"""orge: gradient-boosted decision trees with XGBoost's training and CatBoost's categorical features.

    import orge
    model = orge.train({"objective": "binary:logistic"}, orge.Dataset(X, y), 100)
    model.predict(X_new)

`orge.OrgeClassifier`, `OrgeRegressor` and `OrgeRanker` are the same for scikit-learn, which they need.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import callback
from ._booster import Booster
from ._data import Dataset
from ._lib import OrgeError
from ._training import cv, train

if TYPE_CHECKING:
    from .sklearn import OrgeClassifier, OrgeRanker, OrgeRegressor

__version__ = "0.1.0"
__all__ = ["Booster", "Dataset", "OrgeClassifier", "OrgeError", "OrgeRanker", "OrgeRegressor", "callback", "cv", "train"]


def __getattr__(name: str) -> Any:
    # scikit-learn takes a second to import, so it waits until it is needed.
    if name in ("OrgeClassifier", "OrgeRegressor", "OrgeRanker"):
        from . import sklearn

        return getattr(sklearn, name)
    raise AttributeError(f"module 'orge' has no attribute {name!r}")
