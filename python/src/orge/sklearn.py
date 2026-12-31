"""Estimators for scikit-learn."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from . import _extra  # noqa: F401  first, for its error
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import _check_sample_weight, check_array, check_is_fitted, column_or_1d, validate_data

from ._booster import Booster, ModelFile
from ._data import Dataset, group_sizes
from ._table import Table
from ._training import train
from .callback import TrainingCallback

if TYPE_CHECKING:
    from typing import Self

# Arguments of the constructor that are not parameters of the booster.
_OWN = ("n_estimators", "missing", "cat_features", "feature_types", "enable_categorical", "unseen_categories", "early_stopping_rounds",
        "callbacks", "importance_type")


class OrgeModel(BaseEstimator):
    """What the estimators share.

    None stands for orge's default. Any other parameter of `orge.train` can be given by name as well, such as `max_ctr_complexity`.

    objective: a name, or a function of the true and the predicted values (margins) that returns gradients and hessians.
    eval_metric: a name, a function of the true and the predicted values that returns a number, or a list of names.
    early_stopping_rounds: stop when the last metric on the last `eval_set` has not improved for so many rounds; predictions then use
        the rounds up to the best one.
    cat_features: names or positions of categorical features. Text columns of tables are categorical by themselves.
    enable_categorical: False refuses categorical columns that `cat_features` does not name.
    max_categories: keep only so many of the most frequent categories of each feature (255 is a good value); all others, also those that
        training did not see, are missing values. Not for target statistics.
    unseen_categories: "error", or "missing" to treat categories that training did not see as missing values. The default is "missing" with
        `max_categories` and otherwise "error". Models with target statistics (`cat_encoding="ctr"` or `grow_policy="symmetric"`)
        accept them anyway.
    importance_type: what `feature_importances_` shows: gain (the default), weight, cover, total_gain or total_cover.
    """

    _objective = "reg:squarederror"
    _more: dict[str, Any] = {}  # Parameters given by name that the constructor does not list.

    def __init__(self, *, n_estimators: int = 100, learning_rate: float | None = None, max_depth: int | None = None,
                 max_leaves: int | None = None, max_bin: int | None = None, grow_policy: str | None = None,
                 objective: str | Callable | None = None, eval_metric: str | Callable | list[str] | None = None, booster: str | None = None,
                 tree_method: str | None = None, min_child_weight: float | None = None, gamma: float | None = None,
                 reg_alpha: float | None = None, reg_lambda: float | None = None, max_delta_step: float | None = None,
                 subsample: float | None = None, colsample_bytree: float | None = None, colsample_bylevel: float | None = None,
                 colsample_bynode: float | None = None, num_parallel_tree: int | None = None, scale_pos_weight: float | None = None,
                 base_score: Any = None, monotone_constraints: Any = None, interaction_constraints: Any = None,
                 cat_features: Iterable[int | str] | None = None, cat_encoding: str | None = None, max_categories: int | None = None,
                 feature_types: Sequence[str] | None = None, enable_categorical: bool = True, unseen_categories: str | None = None,
                 missing: float = math.nan, early_stopping_rounds: int | None = None, callbacks: Sequence[TrainingCallback] | None = None,
                 importance_type: str | None = None, random_state: int | np.random.RandomState | None = None, n_jobs: int | None = None,
                 **kwargs: Any) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.max_leaves = max_leaves
        self.max_bin = max_bin
        self.grow_policy = grow_policy
        self.objective = objective
        self.eval_metric = eval_metric
        self.booster = booster
        self.tree_method = tree_method
        self.min_child_weight = min_child_weight
        self.gamma = gamma
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.max_delta_step = max_delta_step
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.colsample_bylevel = colsample_bylevel
        self.colsample_bynode = colsample_bynode
        self.num_parallel_tree = num_parallel_tree
        self.scale_pos_weight = scale_pos_weight
        self.base_score = base_score
        self.monotone_constraints = monotone_constraints
        self.interaction_constraints = interaction_constraints
        self.cat_features = cat_features
        self.cat_encoding = cat_encoding
        self.max_categories = max_categories
        self.feature_types = feature_types
        self.enable_categorical = enable_categorical
        self.unseen_categories = unseen_categories
        self.missing = missing
        self.early_stopping_rounds = early_stopping_rounds
        self.callbacks = callbacks
        self.importance_type = importance_type
        self.random_state = random_state
        self.n_jobs = n_jobs
        if kwargs:
            self._more = kwargs

    def get_params(self, deep=True):
        return {**super().get_params(deep), **self._more}

    def set_params(self, **params):
        named = self._get_param_names()
        more = {k: v for k, v in params.items() if k not in named}
        if more:
            self._more = {**self._more, **more}
        for name, value in params.items():
            if name in named:
                setattr(self, name, value)
        return self

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = tags.input_tags.sparse = tags.input_tags.categorical = tags.input_tags.string = True
        return tags

    def __sklearn_is_fitted__(self):
        return hasattr(self, "_booster")

    # ---- Fitting ----

    def _params(self):
        """The booster's parameters, without functions."""
        params = {k: v for k, v in self.get_params(deep=False).items() if v is not None and k not in _OWN and not callable(v)}
        if not callable(self.objective):
            params.setdefault("objective", self._objective)
        if isinstance(self.random_state, np.random.RandomState):
            params["random_state"] = self.random_state.randint(2**31)
        return params

    def _check_x(self, X, reset=False):
        """Checks the features, and sets or compares their number and names."""
        if isinstance(X, np.ndarray) and X.ndim == 2 and X.dtype.kind in "fiub" and len(X) and not reset:
            if X.shape[1] == self.n_features_in_ and not hasattr(self, "feature_names_in_"):
                return X  # Nothing to complain about, and checking takes longer than predicting a row.
        table = hasattr(X, "columns") or hasattr(X, "column_names")
        if table or isinstance(X, np.ndarray) and X.dtype.kind in "OSUT" and X.ndim == 2:
            if 0 in X.shape:
                check_array(np.empty(X.shape), estimator=self, input_name="X")  # For scikit-learn's message.
        else:
            X = check_array(X, accept_sparse="csr", dtype=None, ensure_all_finite="allow-nan" if reset else False, estimator=self, input_name="X")
        validate_data(self, X, reset=reset, skip_check_array=True)
        return X

    def _dataset(self, X, y, weight, margin, cat_features, reference=None, **groups):
        if weight is not None and not groups:
            weight = _check_sample_weight(weight, X)
        return Dataset(X, y, weight=weight, base_margin=margin, cat_features=cat_features, feature_types=self.feature_types, missing=self.missing,
                       enable_categorical=self.enable_categorical, reference=reference, **groups)

    def _fit(self, X, y, params, *, sample_weight, base_margin, eval_set, sample_weight_eval_set, base_margin_eval_set, cat_features, verbose,
             xgb_model, groups=None, eval_groups=None):
        cats = self.cat_features if cat_features is None else cat_features
        data = self._dataset(X, y, sample_weight, base_margin, cats, **(groups or {}))
        evals, known = [], data if self.unseen_categories == "missing" else None
        for i, (X_eval, y_eval) in enumerate(eval_set or ()):
            weight = None if sample_weight_eval_set is None else sample_weight_eval_set[i]
            margin = None if base_margin_eval_set is None else base_margin_eval_set[i]
            own = eval_groups[i] if eval_groups else {}
            evals.append((self._dataset(self._check_x(X_eval), self._encode(y_eval), weight, margin, cats, known, **own), f"validation_{i}"))
        if isinstance(xgb_model, OrgeModel):
            xgb_model = xgb_model.get_booster()
        obj = metric = None
        if callable(self.objective):
            def obj(margins, d):
                return self.objective(d.label, margins)
        if callable(self.eval_metric):
            def metric(predictions, d):
                return getattr(self.eval_metric, "__name__", "metric"), self.eval_metric(d.label, predictions)
        self._scores = {}
        self._booster = train(params, data, self.n_estimators, evals=evals, obj=obj, custom_metric=metric, verbose_eval=verbose,
                              early_stopping_rounds=self.early_stopping_rounds, evals_result=self._scores, xgb_model=xgb_model,
                              callbacks=self.callbacks)
        return self

    def _encode(self, y):
        """The labels as numbers."""
        if y is None:
            raise ValueError(f"{type(self).__name__} requires y to be passed, but the target y is None")
        y = check_array(y, ensure_2d=False, dtype=None, input_name="y", estimator=self)
        return column_or_1d(y, warn=True) if y.ndim == 1 or y.shape[1] == 1 else y

    def fit(self, X: Any, y: ArrayLike, *, sample_weight: ArrayLike | None = None, eval_set: Sequence[tuple[Any, ArrayLike]] | None = None,
            sample_weight_eval_set: Sequence[ArrayLike | None] | None = None, base_margin: ArrayLike | None = None,
            base_margin_eval_set: Sequence[ArrayLike | None] | None = None, cat_features: Iterable[int | str] | None = None,
            verbose: bool | int = False, xgb_model: OrgeModel | Booster | ModelFile | None = None) -> Self:
        """Trains the model.

        eval_set: pairs of features and labels to score after every round; the scores are in `evals_result()`.
        cat_features: overrides the constructor's. verbose: print the scores, True for every round or a number of rounds.
        xgb_model: a model to continue: an estimator, a Booster or a path.
        """
        X = self._check_x(X, reset=True)
        return self._fit(X, self._encode(y), self._params(), sample_weight=sample_weight, base_margin=base_margin, eval_set=eval_set,
                         sample_weight_eval_set=sample_weight_eval_set, base_margin_eval_set=base_margin_eval_set, cat_features=cat_features,
                         verbose=verbose, xgb_model=xgb_model)

    # ---- Predicting ----

    def _predict(self, X, iteration_range=None, base_margin=None, **kind):
        check_is_fitted(self)
        X, booster = self._check_x(X), self._booster
        if iteration_range is None:
            best = booster.attr("best_iteration")
            iteration_range = (0, 0 if best is None or booster._info["booster"] == "gblinear" else int(best) + 1)
        if base_margin is not None:
            X = Dataset(Table(booster._read(X, self.missing, self.unseen_categories)), base_margin=base_margin)
        return booster.predict(X, iteration_range=iteration_range, missing=self.missing, unseen_categories=self.unseen_categories,
                               nthread=max(0, self.n_jobs or 0), **kind)

    def predict(self, X: Any, *, output_margin: bool = False, iteration_range: tuple[int, int] | None = None,
                base_margin: ArrayLike | None = None) -> np.ndarray:
        """Predicts with the rounds up to the best one, if training stopped early, or with those in `iteration_range`."""
        return self._predict(X, iteration_range, base_margin, output_margin=output_margin)

    def apply(self, X: Any, iteration_range: tuple[int, int] | None = None) -> np.ndarray:
        """The leaf of every tree that each row falls into."""
        return self._predict(X, iteration_range, pred_leaf=True)

    # ---- Inspection and files ----

    def get_booster(self) -> Booster:
        """The `orge.Booster` inside."""
        check_is_fitted(self)
        return self._booster

    def evals_result(self) -> dict[str, dict[str, list[float]]]:
        """The scores of each evaluation set by metric, one per round."""
        check_is_fitted(self)
        return self._scores

    @property
    def best_iteration_(self) -> int:
        """The best round found by early stopping."""
        return self.get_booster().best_iteration

    @property
    def best_score_(self) -> float:
        """The score of the best round."""
        return self.get_booster().best_score

    @property
    def feature_importances_(self) -> np.ndarray:
        """The importance of each feature, adding up to 1. A linear model shows the size of its weights."""
        booster = self.get_booster()
        kind = self.importance_type or ("weight" if booster._info["booster"] == "gblinear" else "gain")
        values = np.abs(np.nan_to_num(booster._importance(kind))).sum(axis=1)
        return values / (values.sum() or 1)

    def save_model(self, fname: str | os.PathLike) -> None:
        """Saves the model; see `Booster.save_model`."""
        self.get_booster().save_model(fname)

    def load_model(self, fname: ModelFile) -> Self:
        """Loads a model from a path or from bytes."""
        self._booster = Booster(model_file=fname)
        self._scores, self.n_features_in_ = {}, self._booster.num_features()
        if self._booster.feature_names:
            self.feature_names_in_ = np.array(self._booster.feature_names, object)
        return self


class OrgeRegressor(RegressorMixin, OrgeModel):
    __doc__ = "Regression, with one or several targets.\n" + str(OrgeModel.__doc__).partition("\n")[2]

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = True
        return tags


class OrgeClassifier(ClassifierMixin, OrgeModel):
    __doc__ = "Classification with two or more classes, whose labels may be anything.\n" + str(OrgeModel.__doc__).partition("\n")[2]

    _objective = "binary:logistic"

    @property
    def n_classes_(self) -> int:
        """The number of classes."""
        return len(self.classes_)

    def _params(self):
        params = super()._params()
        if len(self.classes_) > 2:
            params.update(objective="multi:softprob", num_class=len(self.classes_))
        return params

    def _encode(self, y):
        y = super()._encode(y)
        codes = np.searchsorted(self.classes_, y).clip(max=len(self.classes_) - 1)
        if not np.array_equal(self.classes_[codes], y):
            raise ValueError("eval_set has classes that are not in the training data")
        return codes

    def fit(self, X: Any, y: ArrayLike, **options: Any) -> Self:
        labels = OrgeModel._encode(self, y)
        check_classification_targets(labels)
        self.classes_ = np.unique(labels)
        super().fit(X, labels, **options)
        if not np.array_equal(self.classes_, np.arange(len(self.classes_))):
            self._booster.set_attr(classes=json.dumps(self.classes_.tolist()))  # For load_model.
        return self

    fit.__doc__ = OrgeModel.fit.__doc__

    def _has_probabilities(self):
        return self._booster._info["objective"] in ("binary:logistic", "multi:softprob") and not callable(self.objective)

    def predict(self, X: Any, *, output_margin: bool = False, iteration_range: tuple[int, int] | None = None,
                base_margin: ArrayLike | None = None) -> np.ndarray:
        """The class of each row, or the margins if `output_margin`."""
        check_is_fitted(self)
        margin = output_margin or not self._has_probabilities()
        values = self._predict(X, iteration_range, base_margin, output_margin=margin)
        if output_margin:
            return values
        codes = values.argmax(axis=1) if values.ndim == 2 else (values > (0 if margin else 0.5)).astype(np.int64)
        return self.classes_[codes.clip(max=len(self.classes_) - 1)]

    def predict_proba(self, X: Any, *, iteration_range: tuple[int, int] | None = None, base_margin: ArrayLike | None = None) -> np.ndarray:
        """The probability of each class, in the order of `classes_`."""
        check_is_fitted(self)
        if not self._has_probabilities():
            raise ValueError("this objective gives no probabilities")
        p = self._predict(X, iteration_range, base_margin)
        if p.ndim == 1:
            p = np.stack([1 - p, p], axis=1)
        return p[:, : len(self.classes_)]

    def load_model(self, fname: ModelFile) -> Self:
        super().load_model(fname)
        names = self._booster.attr("classes")
        self.classes_ = np.array(json.loads(names)) if names else np.arange(max(2, self._booster._info["num_class"]))
        return self


class OrgeRanker(OrgeModel):
    __doc__ = "Ranking within query groups.\n" + str(OrgeModel.__doc__).partition("\n")[2]

    _objective = "rank:ndcg"

    def fit(self, X: Any, y: ArrayLike, *, group: ArrayLike | None = None, qid: ArrayLike | None = None,
            eval_group: Sequence[ArrayLike] | None = None, eval_qid: Sequence[ArrayLike] | None = None,
            sample_weight: ArrayLike | None = None, eval_set: Sequence[tuple[Any, ArrayLike]] | None = None,
            sample_weight_eval_set: Sequence[ArrayLike | None] | None = None, base_margin: ArrayLike | None = None,
            base_margin_eval_set: Sequence[ArrayLike | None] | None = None, cat_features: Iterable[int | str] | None = None,
            verbose: bool | int = False, xgb_model: OrgeModel | Booster | ModelFile | None = None) -> Self:
        """Trains the model. The rows of a query group must follow each other: give the groups' sizes as `group`, or an id for each row
        as `qid`, and the same for each evaluation set as lists. Weights are per group. Without groups, all rows are one. For the
        rest see `OrgeRegressor.fit`."""
        X = self._check_x(X, reset=True)

        def groups(sizes, ids, X):
            return {"group": sizes if sizes is not None else [np.shape(X)[0]] if ids is None else group_sizes(ids)}

        none = [None] * len(eval_set or ())
        eval_groups = [groups(sizes, ids, pair[0]) for sizes, ids, pair in zip(eval_group or none, eval_qid or none, eval_set or ())]
        return self._fit(X, self._encode(y), self._params(), sample_weight=sample_weight, base_margin=base_margin, eval_set=eval_set,
                         sample_weight_eval_set=sample_weight_eval_set, base_margin_eval_set=base_margin_eval_set, cat_features=cat_features,
                         verbose=verbose, xgb_model=xgb_model, groups=groups(group, qid, X), eval_groups=eval_groups)
