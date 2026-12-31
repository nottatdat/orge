"""Differences between versions of scikit-learn."""

import re
import warnings

import scipy.sparse as sp
import sklearn
from sklearn.utils.validation import _check_sample_weight

VERSION = tuple(int(n) for n in re.findall(r"\d+", sklearn.__version__)[:2])


def is_set(v) -> bool:
    """Whether a parameter that only exists for older programs was given."""
    return not (isinstance(v, str) and v in ("deprecated", "warn"))


def deprecated(message: str, since: tuple[int, int] = (1, 10)) -> None:
    """A warning of scikit-learn, not shown to users of an older one, where the parameter is not old yet."""
    if VERSION >= since:
        warnings.warn(message, FutureWarning)


def old(since: tuple[int, int], what: str, instead: str) -> None:
    """The warning for something that 1.10 no longer takes and that scikit-learn calls old from `since` on."""
    deprecated(f"{what} belongs to older versions of scikit-learn: {instead}.", since)


def contradiction(what: str, new: str, value) -> ValueError:
    return ValueError(f"{what} contradicts {new}={value!r}. It is an old name for the same choice: use only {new}.")


try:
    from sklearn.utils._sparse import _align_api_if_sparse as align_sparse
except ImportError:

    def align_sparse(x):
        """The kind of sparse container that scikit-learn's configuration asks for."""
        return sp.csr_matrix(x) if sp.issparse(x) else x


def check_sample_weight(sample_weight, X, *, allow_all_zero_weights=False, **more):
    """scikit-learn's check; older versions do not refuse weights that are all zero, so we do."""
    if VERSION >= (1, 9):
        return _check_sample_weight(sample_weight, X, allow_all_zero_weights=allow_all_zero_weights, **more)
    out = _check_sample_weight(sample_weight, X, **more)
    if not allow_all_zero_weights and not out.any():
        raise ValueError("Sample weights must contain at least one non-zero number.")
    return out
