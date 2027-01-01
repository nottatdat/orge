"""orge: gradient-boosted decision trees with XGBoost's training and CatBoost's categorical features.

    import orge
    model = orge.train({"objective": "binary:logistic"}, orge.Dataset(X, y), 100)
    model.predict(X_new)

`orge.OrgeClassifier`, `OrgeRegressor` and `OrgeRanker` are the same in the manner of scikit-learn.

`orge.linear_model`, `orge.tree` and `orge.ensemble` have scikit-learn's linear models, trees, forests and boosting under scikit-learn's names, computed in Blood:

    from sklearn.linear_model import Ridge   ->   from orge.linear_model import Ridge

Nothing here needs another package. Where numpy, SciPy and scikit-learn are installed they are used: results are numpy's arrays, and the estimators work in scikit-learn's
pipelines and searches. Without numpy, results are arrays of our own, with the same basic operations. Nothing is replaced in scikit-learn unless you call `patch_sklearn()` or run `python -m orge script.py`.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from . import callback
from ._booster import Booster
from ._data import Dataset
from ._lib import OrgeError
from ._training import cv, train, train_folds

if TYPE_CHECKING:
    from . import ensemble, linear_model, tree
    from ._backend import backend_info, config_context, get_config, set_config, show_backend
    from ._patch import patch_sklearn, patched, unpatch_sklearn
    from .sklearn import OrgeClassifier, OrgeRanker, OrgeRegressor

__version__ = "0.2.1"
__all__ = [
    "Booster", "Dataset", "OrgeClassifier", "OrgeError", "OrgeRanker", "OrgeRegressor", "backend_info", "callback", "config_context", "cv", "ensemble", "get_config", "linear_model",
    "patch_sklearn", "patched", "set_config", "show_backend", "train", "train_folds", "tree", "unpatch_sklearn",
]

# These import scikit-learn if it is there, which takes a second, so they wait until they are asked for.
_MODULES = ("ensemble", "linear_model", "tree")
_LATER = {
    **dict.fromkeys(("OrgeClassifier", "OrgeRanker", "OrgeRegressor"), "sklearn"),
    **dict.fromkeys(("backend_info", "config_context", "get_config", "set_config", "show_backend"), "_backend"),
    **dict.fromkeys(("patch_sklearn", "patched", "unpatch_sklearn"), "_patch"),
}


def __getattr__(name: str) -> Any:
    if name in _MODULES:
        return importlib.import_module(f"orge.{name}")
    if name in _LATER:
        return getattr(importlib.import_module(f"orge.{_LATER[name]}"), name)
    raise AttributeError(f"module 'orge' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_MODULES, *_LATER})
