"""Reads features from NumPy, SciPy, pandas, polars and Arrow into 32-bit floats.

A category becomes a code: a whole number from 0, stored as a float. `labels` tells what the codes stand for.
"""

import math
import sys

from ._np import PLAIN, np, values_of
from ._lib import F32


class Table:
    """`values` is a dense array, row by row with NaN as missing value, or a SciPy CSR matrix. `labels` maps a categorical
    feature's index to the categories behind its codes; they are texts or whole numbers."""

    __slots__ = ("values", "names", "types", "labels")

    def __init__(self, values, names=None, types=None, labels=None):
        self.values, self.names, self.types, self.labels = values, names, types, labels or {}


def is_sparse(x):
    return hasattr(x, "tocsr")


def read(data, missing=math.nan, cat_features=(), enable_categorical=True):
    """Reads any supported input. Without `enable_categorical`, a categorical column must be named in `cat_features`."""
    if isinstance(data, Table):
        return data
    if is_sparse(data):
        return _read_sparse(data, missing, cat_features)
    names = names_of(data)
    if names is None:
        data = np.asarray(data)
        if data.ndim != 2:
            raise ValueError(f"expected a 2D array of rows and features, got {data.ndim}D. Reshape your data: use reshape(1, -1) for one row")
        if data.dtype.kind not in "OSUT":
            return _read_numbers(data, missing, cat_features)
        columns = [data[:, i] for i in range(data.shape[1])]
    elif len(set(names)) != len(names):
        raise ValueError("the names of the features must differ")
    elif not len(cat_features) and (whole := _one_type(data)) is not None:
        return Table(without(numbers(whole), missing), names, [_short_type(whole)] * len(names))
    else:
        columns = _columns_of(data, names)
    cats = feature_indices(cat_features, names, len(columns))
    values = np.empty((data.shape[0], len(columns)), F32)
    types, labels = [], {}
    for i, column in enumerate(columns):
        try:
            values[:, i], kind, categories = _column(column, i in cats)
            if kind == "c" and not enable_categorical and i not in cats:
                raise ValueError("this column holds categories; name it in cat_features, or leave enable_categorical on")
        except (TypeError, ValueError, OverflowError) as e:
            raise type(e)(f"feature {names[i] if names else i}: {e}") from None
        types.append(kind)
        if kind == "c":
            labels[i] = categories
        else:
            without(values[:, i], missing, own=True)
    return Table(values, names, types if names else None, labels)


def _read_numbers(data, missing, cat_features):
    values = without(numbers(data), missing)
    if not len(cat_features):
        return Table(values)
    values, labels = values.copy() if values is data else values, {}
    for i in feature_indices(cat_features, None, data.shape[1]):
        values[:, i], _, labels[i] = _number_column(data[:, i], True)
    return Table(values, labels=labels)


def feature_indices(features, names, count):
    """Turns names or positions of features into a set of positions."""
    out = set()
    for f in features:
        if isinstance(f, str):
            if not names or f not in names:
                raise ValueError(f"there is no feature {f!r}")
            f = names.index(f)
        elif not -count <= f < count:
            raise ValueError(f"there is no feature {f}, only {count}")
        out.add(int(f) % count)
    return out


def numbers(x):
    """`x` as C-contiguous 32-bit floats, without a copy if it is already that."""
    if x.dtype.kind not in "fiub":
        raise TypeError(f"cannot use values of type {x.dtype} as numbers")
    with np.errstate(over="ignore"):  # Too large a number becomes infinite, which orge refuses.
        return np.ascontiguousarray(x, F32)


def without(x, missing, own=False):
    """Replaces `missing` by NaN."""
    if missing is None or missing != missing:
        return x
    x = x if own else x.copy()
    x[x == F32.type(missing)] = np.nan
    return x


def _read_sparse(data, missing, cat_features):
    if len(cat_features):
        raise ValueError("cat_features needs dense data; for sparse data with codes 0, 1, 2 and so on use feature_types")
    x = data.tocsr()
    if x is data and not x.has_canonical_format:
        x = x.copy()
    x.sum_duplicates()
    if x.data.dtype != F32 or not (missing is None or missing != missing):
        x = type(x)((without(numbers(x.data), missing), x.indices, x.indptr), shape=x.shape)
    return Table(x)


def names_of(data):
    """The names of a table's columns; None for anything else."""
    kind = type(data).__module__.partition(".")[0]
    if kind == "pandas" and hasattr(data, "columns"):
        return [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in data.columns]
    if kind == "polars" and hasattr(data, "get_columns"):
        return list(data.columns)
    if kind == "pyarrow" and hasattr(data, "column_names"):
        return list(data.column_names)
    return None


def _one_type(data):
    """A table as one array if all of its columns are numbers of the same type: quicker than column by column, above all for one row."""
    if PLAIN or not len(data):
        return None
    kind = type(data).__module__.partition(".")[0]
    types = set(data.dtypes.tolist() if kind == "pandas" else data.dtypes if kind == "polars" and len(data) <= 1000 else ())
    if len(types) != 1:
        return None
    t = types.pop()
    if not isinstance(t, np.dtype) if kind == "pandas" else not (t.is_integer() or t.is_float()):
        return None
    x = data.to_numpy()
    return x if x.ndim == 2 and x.dtype.kind in "fiub" else None


def _short_type(x):
    return {"b": "i", "f": "float"}.get(x.dtype.kind, "int")


def _columns_of(data, names):
    """The columns of a table."""
    kind = type(data).__module__.partition(".")[0]
    if kind == "pandas":
        return [column for _, column in data.items()]
    return data.get_columns() if kind == "polars" else list(data.columns)


def plain_column(x):
    """A column of polars or Arrow as numbers."""
    if _column(x, False)[2] is not None:
        raise ValueError("could not convert a column of texts to numbers")
    return np.asarray(values_of(x, **({"zero_copy_only": False} if hasattr(x, "combine_chunks") else {})), np.float64)


def _column(x, categorical):
    """A column as numbers or codes, its type in XGBoost's short form, and the categories if it is categorical."""
    kind = type(x).__module__.partition(".")[0]
    if kind == "polars":
        return _polars_column(x, categorical)
    if kind == "pyarrow":
        return _arrow_column(x, categorical)
    if kind == "pandas":
        pd = sys.modules["pandas"]
        if isinstance(x.dtype, pd.CategoricalDtype):
            return _coded(x.cat.codes.to_numpy(), x.cat.categories.tolist())
        extension = pd.api.types.is_extension_array_dtype(x.dtype)
        if pd.api.types.is_string_dtype(x.dtype) if extension else x.dtype == object and pd.api.types.infer_dtype(x, skipna=True) == "string":
            codes, categories = pd.factorize(x)
            return _coded(codes, categories.tolist(), empty_is_missing=True)
        if extension:
            if not (pd.api.types.is_numeric_dtype(x.dtype) or pd.api.types.is_bool_dtype(x.dtype)):
                raise TypeError(f"cannot use a column of type {x.dtype}")
            dtype = "i" if pd.api.types.is_bool_dtype(x.dtype) else "int" if pd.api.types.is_integer_dtype(x.dtype) else "float"
            return _number_column(x.to_numpy(np.float64, na_value=np.nan), categorical, dtype)
        x = x.to_numpy()
    if x.dtype.kind in "OSUT":
        return _object_column(x.tolist(), categorical)
    return _number_column(x, categorical)


def _number_column(x, categorical, dtype=None):
    if not categorical:
        return numbers(x), dtype or _short_type(x), None
    if x.dtype.kind not in "fiub":
        raise TypeError(f"cannot use values of type {x.dtype} as categories")
    there = x == x
    categories, inverse = np.unique(x[there], return_inverse=True)
    if x.dtype.kind == "f" and not np.array_equal(categories, np.floor(categories)):
        raise ValueError("a categorical feature holds numbers that are not whole; turn them into text or do not name it in cat_features")
    codes = np.full(len(x), -1, np.int64)
    codes[there] = inverse
    return _coded(codes, categories.tolist())


def _object_column(x, categorical):
    """Python objects: categories if any of them is a text, else numbers."""
    kinds = set(map(type, x))
    if str in kinds and kinds <= {str, type(None)}:
        found = [v for v in dict.fromkeys(x) if v]
        codes = {None: -1, "": -1, **{v: i for i, v in enumerate(found)}}
        return _coded(np.array(list(map(codes.__getitem__, x)), np.int64), found)
    if not categorical and not any(isinstance(v, (str, bytes)) for v in x):
        return np.array([math.nan if v is None or _is_na(v) else v for v in x], F32), "float", None
    seen = {}
    codes = [-1 if v is None or v == "" or _is_na(v) else seen.setdefault(label(v), len(seen)) for v in x]
    return _coded(np.array(codes, np.int64), list(seen))


def _polars_column(x, categorical):
    pl = sys.modules["polars"]
    if x.dtype == pl.Enum:
        categories = x.cat.get_categories()
        return _coded(values_of(x.to_physical().cast(pl.Int64).fill_null(-1)), categories.to_list())
    if x.dtype in (pl.String, pl.Categorical):
        if len(x) < 1000 or not hasattr(x, "replace_strict"):  # The latter came with 1.0.
            return _object_column(x.to_list(), True)
        x = x.cast(pl.String)
        found = [v for v in x.unique(maintain_order=True).to_list() if v]
        codes = x.replace_strict(pl.Series(found, dtype=pl.String), pl.Series(range(len(found)), dtype=pl.Int64), default=-1, return_dtype=pl.Int64)
        return _coded(values_of(codes), found)
    if not (x.dtype.is_numeric() or x.dtype == pl.Boolean):
        raise TypeError(f"cannot use a column of type {x.dtype}")
    dtype = "i" if x.dtype == pl.Boolean else "int" if x.dtype.is_integer() else "float"
    if x.null_count() or x.dtype.is_decimal():
        x = x.cast(pl.Float64).fill_null(math.nan)
    return _number_column(values_of(x), categorical, dtype)


def _arrow_column(x, categorical):
    pa = sys.modules["pyarrow"]
    x = x.combine_chunks()
    if isinstance(x, pa.ChunkedArray):  # Older versions keep one chunk, or none for an empty column.
        x = x.chunk(0) if x.num_chunks else pa.array([], x.type)
    t = x.type
    text = str(t) in ("string", "large_string", "string_view")
    if text:
        x = x.cast(pa.large_string()).dictionary_encode()
    if text or pa.types.is_dictionary(t):
        codes = values_of(x.indices.cast(pa.int64()).fill_null(-1), zero_copy_only=False)
        return _coded(codes, x.dictionary.to_pylist(), empty_is_missing=text)
    if pa.types.is_boolean(t):
        dtype, x = "i", x.cast(pa.uint8())
    elif pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_decimal(t):
        dtype = "int" if pa.types.is_integer(t) else "float"
    else:
        raise TypeError(f"cannot use a column of type {t}")
    if x.null_count or pa.types.is_decimal(t):
        x = x.cast(pa.float64()).fill_null(math.nan)
    return _number_column(values_of(x, zero_copy_only=False), categorical, dtype)


def _coded(codes, categories, empty_is_missing=False):
    """Codes with -1 for missing values as a column. All categories become texts unless all are whole numbers."""
    codes = np.asarray(codes)
    out = codes.astype(F32)
    out[codes < 0] = np.nan
    if empty_is_missing and "" in categories:
        # The empty text leaves the list, so that the codes stay without a gap.
        gap = categories.index("")
        out[codes == gap] = np.nan
        out[codes > gap] -= 1
        categories = categories[:gap] + categories[gap + 1 :]
    categories = [label(c) for c in categories]
    if not all(type(c) is int for c in categories):
        categories = [str(c) for c in categories]
    return out, "c", categories


def label(value):
    """A category's name: a text or a whole number."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, bytes):
        return value.decode()
    return value if type(value) in (str, int) else label(value.item()) if isinstance(value, np.generic) else str(value)


def _is_na(value):
    return value != value if isinstance(value, float) else type(value).__name__ in ("NAType", "NaTType")


def unseen_error(feature, category, limit=0):
    if limit:
        return ValueError(f"feature {feature!r} has the category {category!r}, which is not among the {limit} most frequent ones that the model keeps")
    return ValueError(f"feature {feature!r} has the category {category!r}, which was not in the training data. Pass "
                      "unseen_categories=\"missing\" to treat such values as missing (for evaluation data: Dataset(..., reference=dtrain)), "
                      "or train with cat_encoding=\"ctr\", which accepts them")


class Categories:
    """Finds a model's codes for the categories of new data. A value means itself, whether it comes as a text or as a number: 3 and
    "3" are the same category."""

    # This is the only place in the package that decides what happens to a category that training did not see.
    def __init__(self, labels, names, statistics=False, limit=0):
        """`labels` has the model's categories by code for each feature, None for the others. A model with target `statistics` has a
        use for unknown categories: they get the code after the last one. With a `limit` (max_categories) the model knows the most
        frequent categories only, and the others are missing values unless the caller wants an error."""
        self.codes = {i: {str(c): k for k, c in enumerate(own)} for i, own in enumerate(labels) if own is not None}
        self.names, self.statistics, self.limit, self.features = names, statistics, limit, len(labels)

    def read(self, data, missing=math.nan, unseen=None):
        """Reads new data with the model's codes. `unseen` tells what an unknown category is: "error" or "missing"."""
        if unseen is None:
            unseen = "missing" if self.limit else "error"
        if unseen not in ("error", "missing"):
            raise ValueError(f"unseen_categories must be \"error\" or \"missing\", not {unseen!r}")
        if is_sparse(data):
            raise ValueError("this model has categories with labels, so it needs dense data")
        shape = np.shape(data)
        if len(shape) == 2 and shape[1] != self.features:
            raise ValueError(f"the data has {shape[1]} features, the model {self.features}")
        table = read(data, missing, self.codes)
        for i, own in table.labels.items():
            name = self.names[i] if self.names else i
            if i not in self.codes:
                raise ValueError(f"feature {name} holds categories, but it was not categorical in training")
            if not own:
                continue
            known, column = self.codes[i], table.values[:, i]
            new = np.array([known.get(str(c), -1) for c in own], F32)
            there = column == column
            codes = new[np.where(there, column, 0).astype(np.int64)]
            lost = there & (codes < 0)
            if lost.any():
                if unseen == "error" and not self.statistics:
                    raise unseen_error(name, own[int(column[lost.argmax()])], self.limit)
                codes[lost] = np.nan if unseen == "missing" else len(known)
            table.values[:, i] = np.where(there, codes, np.nan)
        return Table(table.values, table.names, table.types)
