"""The trees of an ensemble as estimators of their own, made when somebody asks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp
from sklearn.base import MetaEstimatorMixin, is_classifier

from .. import _learn
from .._estimator import Estimator

if TYPE_CHECKING:
    from .._estimator import MatrixLike


def single(cls, params, model, features, codes=None, class_lists=None, outputs=1):
    """A fitted tree around a part of a model in Blood."""
    e = cls(**{k: v for k, v in params.items() if k in cls._parameter_constraints})
    e._model, e.n_features_in_, e._flat, e._outputs, e.n_outputs_ = model, features, outputs == 1, outputs, outputs
    if class_lists is not None:
        e._class_lists = class_lists
        e.classes_ = class_lists[0] if e._flat else list(class_lists)
    e._describe()
    if codes:
        e._mask, e.tree_._n_categories = codes.mask, codes.counts
    return e


class Parts(MetaEstimatorMixin, Estimator):
    def _receive(self):
        super()._receive()
        self._made = None

    def __getstate__(self):
        return {**super().__getstate__(), "_made": None}

    @property
    def estimators_(self):
        """The fitted trees. To change this list would not change the ensemble."""
        if "_model" not in self.__dict__:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute 'estimators_'")
        if self._made is None:
            self._made = self._make()
        return self._made

    def _make(self):
        return [self._part(i) for i in range(int(self._model.fact("trees")))]

    def _part(self, i):
        cls, params = self._part_class()
        model = self._model.part(i)
        lists = [self._part_classes(c) for c in self._class_lists] if is_classifier(self) else None
        params = {**params, "random_state": int(model.fact("random_state"))}
        return single(cls, params, model, self.n_features_in_, self._codes, lists, self._outputs)

    @staticmethod
    def _part_classes(c):
        """Trees inside an ensemble know the numbers of the classes, not their names."""
        return np.arange(len(c), dtype=np.float64)

    def __len__(self) -> int:
        return len(self.estimators_)

    def __getitem__(self, i):
        return self.estimators_[i]

    def __iter__(self):
        return iter(self.estimators_)


class Draws(Estimator):
    """Remembers how rows were drawn, without the data."""

    def _send(self, X, y, sample_weight=None, init=None, folds=()):
        super()._send(X, y, sample_weight, init, folds)
        codes = self._encode(y).astype(np.int32) if is_classifier(self) else None
        self._drawn = (self._asked, X.shape, codes, sample_weight)

    def _params(self):
        self._asked = super()._params()
        return self._asked

    def _question(self, what):
        params, shape, codes, weight = self._drawn
        # Neither the features nor values to predict change a draw.
        d = _learn.Data(sp.csr_matrix(shape))
        y = np.ones((shape[0], self._outputs)) if codes is None else codes
        d.set("y", y, y.shape[1])
        if weight is not None:
            d.set("weight", weight)
        plain = {k: "None" for k in ("categorical_features", "monotonic_cst", "estimator__categorical_features", "estimator__monotonic_cst") if k in params}
        return _learn.ask(what, self._name, {**params, **plain}, d)

    @property
    def estimators_samples_(self) -> list[np.ndarray]:
        """The rows that every tree was grown on."""
        return list(self._question("samples").astype(self._row_type))

    _row_type: type = np.int32


class Stages(Estimator):
    """Predictions after every round."""

    _labels: Any

    def _stages(self, X, kind):
        return self._ask(X, "staged_" + kind).swapaxes(0, 1)

    def staged_predict(self, X: MatrixLike):
        """Predictions after every round, one round at a time."""
        for p in self._stages(X, "predict"):
            yield self._labels(p) if is_classifier(self) else p[:, 0]
