"""Columns with categories: which they are, and numbers in the place of the categories."""

from __future__ import annotations

from ._np import np
from ._sk import OWN, check_array


def categorical_columns(X, given) -> np.ndarray | None:
    """A mask of the columns that `categorical_features` names, or None if there are none."""
    names = getattr(X, "columns", None)
    if given is None:
        return None
    if isinstance(given, str) and given == "from_dtype":
        if names is None:
            return None
        given = np.array([str(d).startswith(("category", "Categorical", "Enum")) for d in X.dtypes], dtype=bool)
    given = np.asarray(given)
    if given.size == 0:
        return None
    if given.dtype.kind not in "ibUO":
        raise ValueError(f"categorical_features must be an array-like of bool, int or str, got: {given.dtype.name}.")
    if given.dtype.kind == "O":
        types = {type(f).__name__ for f in given}
        if types != {"str"}:
            raise ValueError(f"categorical_features must be an array-like of bool, int or str, got: {', '.join(sorted(types))}.")
    cols = np.shape(X)[1]
    if given.dtype.kind == "b":
        if given.shape[0] != cols:
            raise ValueError(f"categorical_features set as a boolean mask must have shape (n_features,), got: {given.shape}")
        mask = given
    else:
        if given.dtype.kind == "i":
            if given.max() >= cols or given.min() < 0:
                raise ValueError("categorical_features set as integer indices must be in [0, n_features - 1]")
            places = given
        else:
            if names is None:
                raise ValueError("categorical_features should be passed as an array of integers or as a boolean mask when the model is fitted on data without feature names.")
            names = list(names)
            for f in given:
                if f not in names:
                    raise ValueError(f"categorical_features has an item value '{f}' which is not a valid feature name of the training data. Observed feature names: {names}")
            places = [names.index(f) for f in given]
        mask = np.zeros(cols, dtype=bool)
        mask[places] = True
    return mask if mask.any() else None


if OWN:
    from ._own.learn import Codes
else:
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

    class Codes:  # type: ignore[no-redef]
        """Learns the categories of the marked columns. Missing values and categories that were not there become NaN."""

        def __init__(self, X, mask, dtype):
            self.mask = mask
            encoder = OrdinalEncoder(dtype=dtype, handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)
            rest = FunctionTransformer(check_array, kw_args={"dtype": dtype, "ensure_all_finite": False})
            self.columns = ColumnTransformer([("codes", encoder, mask), ("rest", rest, ~mask)], sparse_threshold=0).set_output(transform="default")
            self.first = self._in_order(self.columns.fit_transform(X))
            # How many categories every column has; -1 for the others. A missing value comes last and is none.
            self.counts = np.full(len(mask), -1, dtype=np.intp)
            self.counts[mask] = [len(c) - bool(len(c) and c[-1] != c[-1]) for c in self.columns.named_transformers_["codes"].categories_]

        def take_first(self):
            """The codes of the data that the categories come from, which are given away once."""
            out, self.first = self.first, None
            return out

        def __call__(self, X):
            return self._in_order(self.columns.transform(X))

        def _in_order(self, found):
            """Back to the order of the columns in X; the transformer puts categories first."""
            out = np.empty(found.shape, dtype=found.dtype)
            out[:, self.mask] = found[:, self.columns.output_indices_["codes"]]
            out[:, ~self.mask] = found[:, self.columns.output_indices_["rest"]]
            return out
