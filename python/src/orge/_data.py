"""The dataset that training and evaluation take."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from . import _table
from ._np import np, values_of
from ._lib import F32, Handle, array, call, pack
from ._table import is_sparse

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

_FLOATS = "label", "weight", "base_margin", "label_lower_bound", "label_upper_bound", "feature_weights"


class Dataset:
    """Features with their labels and other information.

    `data` is a 2D NumPy array, a SciPy sparse matrix, or a pandas, polars or Arrow table. Text columns and columns of a
    categorical type are categorical features by themselves. Name others in `cat_features`, by name or position.

    Without labels for its categories, a feature can hold codes 0, 1, 2 and so on: give it the type "c" in `feature_types`,
    which takes XGBoost's types q, int, float, i and c.

    `enable_categorical=False` refuses categorical columns that `cat_features` does not name. `reference` is for evaluation data: it
    takes the categorical features from another dataset, and a category that this one does not have is a missing value.

    The rows of a query group must follow each other. Give their sizes as `group`, or an id for each row as `qid`.
    """

    def __init__(self, data: Any, label: ArrayLike | None = None, *, weight: ArrayLike | None = None, base_margin: ArrayLike | None = None,
                 group: ArrayLike | None = None, qid: ArrayLike | None = None, label_lower_bound: ArrayLike | None = None,
                 label_upper_bound: ArrayLike | None = None, feature_weights: ArrayLike | None = None,
                 cat_features: Iterable[int | str] | None = None, feature_names: Sequence[str] | None = None,
                 feature_types: Sequence[str] | None = None, missing: float | None = math.nan, enable_categorical: bool = True,
                 reference: Dataset | None = None) -> None:
        if reference is not None and reference._labels:
            labels = [reference._labels.get(i) for i in range(reference.num_col())]
            table = _table.Categories(labels, reference.feature_names).read(data, missing, "missing")
            table.labels = reference._labels
        else:
            table = _table.read(data, missing, () if cat_features is None else cat_features, enable_categorical)
        self._shape: tuple[int, int] = table.values.shape
        self._labels: dict[int, list] = table.labels
        self._info: dict[str, np.ndarray] = {}
        self._group: np.ndarray | None = None
        self._handle = Handle("data", _create(table.values))
        self.feature_names = table.names if feature_names is None else feature_names
        types = table.types if feature_types is None else list(feature_types)
        if types is not None:
            text = ",".join(types).encode()
            self._call("data_set_text", b"feature_types", 13, text, len(text))
        for feature, labels in table.labels.items():
            if labels and isinstance(labels[0], int):
                numbers = np.array(labels, np.int64)
                self._call("data_set_integers", feature, *array(numbers, np.int64))
            else:
                offsets, texts = pack(labels)
                self._call("data_set_categories", feature, *array(offsets, np.uint64), texts, len(texts))
            if types is not None:
                types[feature] = "c"
        self._types = types
        self.set_info(label=label, weight=weight, base_margin=base_margin, group=group, qid=qid, label_lower_bound=label_lower_bound,
                      label_upper_bound=label_upper_bound, feature_weights=feature_weights)

    def _call(self, name, *arguments):
        with self._handle.lock:
            return call(name, self._handle.value, *arguments)

    def set_info(self, *, label: ArrayLike | None = None, weight: ArrayLike | None = None, base_margin: ArrayLike | None = None,
                 group: ArrayLike | None = None, qid: ArrayLike | None = None, label_lower_bound: ArrayLike | None = None,
                 label_upper_bound: ArrayLike | None = None, feature_weights: ArrayLike | None = None) -> None:
        """Sets or replaces what is not None. Weights are per row, or per group if there are groups."""
        if qid is not None:
            if group is not None:
                raise ValueError("give either group or qid")
            group = group_sizes(qid)
        if group is not None:
            sizes = np.ascontiguousarray(group)
            if sizes.dtype.kind not in "iu" and not np.array_equal(sizes, np.floor(sizes)) or (sizes < 0).any():
                raise ValueError("group must hold the number of rows of each group")
            sizes = sizes.astype(np.uint32).reshape(-1)
            self._call("data_set_groups", *array(sizes, np.uint32))
            self._group = sizes
        given = label, weight, base_margin, label_lower_bound, label_upper_bound, feature_weights
        for name, values in zip(_FLOATS, given):
            if values is None:
                continue
            values = floats(values, name)
            if len(values) != self._shape[name == "feature_weights"] and not (name == "weight" and self._group is not None):
                raise ValueError(f"{name} has {len(values)} rows, but the data has {self._shape[0]} rows and {self._shape[1]} features")
            columns = values.shape[1] if name == "label" and values.ndim == 2 else 1
            self._call("data_set_floats", name.encode(), len(name), *array(values, F32), columns)
            self._info[name] = values

    label = property(lambda self: self._info.get("label"), lambda self, x: self.set_info(label=x), doc="The labels, or None.")
    weight = property(lambda self: self._info.get("weight"), lambda self, x: self.set_info(weight=x), doc="The weights, or None.")
    group = property(lambda self: self._group, lambda self, x: self.set_info(group=x), doc="The sizes of the query groups, or None.")
    base_margin = property(lambda self: self._info.get("base_margin"), lambda self, x: self.set_info(base_margin=x), doc="The starting margins, or None.")

    def get_label(self) -> np.ndarray | None:
        """The labels, as in XGBoost and LightGBM."""
        return self.label

    def get_weight(self) -> np.ndarray | None:
        """The weights, as in XGBoost and LightGBM."""
        return self.weight

    @property
    def feature_names(self) -> list[str] | None:
        """The names of the features, or None."""
        return self._names

    @feature_names.setter
    def feature_names(self, names: Sequence[str] | None) -> None:
        if names is not None:
            names = [str(n) for n in names]
            if len(set(names)) != len(names):
                raise ValueError("the names of the features must differ")
            offsets, texts = pack(names)
            self._call("data_set_names", *array(offsets, np.uint64), texts, len(texts))
        self._names = names

    @property
    def feature_types(self) -> list[str] | None:
        """The types of the features (q, int, float, i or c), or None."""
        return self._types

    @property
    def shape(self) -> tuple[int, int]:
        """Rows and features."""
        return self._shape

    def num_row(self) -> int:
        """The number of rows."""
        return self._shape[0]

    def num_col(self) -> int:
        """The number of features."""
        return self._shape[1]

    def slice(self, rows: ArrayLike) -> Dataset:
        """The given rows as a new dataset, in the given order. Data with query groups needs `slice_groups`."""
        rows = np.asarray(rows)
        rows = np.flatnonzero(rows) if rows.dtype == bool else rows
        return self._select(rows, rows, 0)

    def slice_groups(self, groups: ArrayLike) -> Dataset:
        """The given query groups as a new dataset, in the given order."""
        sizes = self._group
        if sizes is None:
            raise ValueError("the data has no query groups")
        chosen = np.asarray(groups)
        ends = np.cumsum(sizes, dtype=np.int64)
        parts = [np.arange(end - size, end) for end, size in zip(ends[chosen].tolist(), sizes[chosen].tolist())]
        out = self._select(chosen, np.concatenate(parts or [np.arange(0)]), 1)
        out._group = sizes[chosen]
        return out

    def _select(self, chosen, rows, groups):
        if chosen.size and (chosen.dtype.kind not in "iu" or chosen.min() < 0):
            raise ValueError("rows and groups are chosen by their numbers, from 0")
        chosen = np.ascontiguousarray(chosen, np.uint32)
        out = object.__new__(Dataset)
        out._handle = Handle("data", self._call("data_select", *array(chosen, np.uint32), groups))
        out._labels = self._labels
        out._shape, out._names, out._types, out._group = (len(rows), self._shape[1]), self._names, self._types, None
        out._info = {k: v if k == "feature_weights" else v[chosen if len(v) != self._shape[0] else rows] for k, v in self._info.items()}
        return out


def _create(x):
    """Copies the values into orge."""
    if is_sparse(x):
        starts, columns = x.indptr.astype(np.uint64), x.indices.astype(np.uint32)
        return call("data_csr", *array(starts, np.uint64), *array(columns, np.uint32), *array(np.ascontiguousarray(x.data), F32), x.shape[1], math.nan)
    return call("data_dense", *array(x, F32), *x.shape, math.nan)


def floats(x, name="the array"):
    """One number per row, or several, as 32-bit floats."""
    x = np.asarray(values_of(x))
    if x.dtype.kind == "O":
        x = x.astype(np.float64)
    if x.dtype.kind not in "fiub":
        raise TypeError(f"{name} must hold numbers, not {x.dtype}")
    if x.ndim not in (1, 2):
        raise ValueError(f"{name} must have one or two dimensions, not {x.ndim}")
    with np.errstate(over="ignore"):  # orge refuses the infinity that comes of it.
        return np.ascontiguousarray(x[:, 0] if x.ndim == 2 and x.shape[1] == 1 else x, F32)


def group_sizes(qid):
    """The sizes of the groups in a column of query ids, whose equal values must follow each other."""
    qid = np.asarray(qid).reshape(-1)
    starts = np.flatnonzero(np.concatenate([[True], qid[1:] != qid[:-1]])) if len(qid) else np.arange(0)
    if len(np.unique(qid[starts])) != len(starts):
        raise ValueError("the rows of a query group must follow each other: sort the data by qid")
    return np.diff(np.append(starts, len(qid)))
