"""The package's own build of liborge.so against the reference build: every function of the C interface that both have, called in
the same way, gives the same results."""

import ctypes
from ctypes import c_char_p, c_float, c_int32, c_size_t, c_uint64, c_void_p

import numpy as np
import pytest
from conftest import REFERENCE

from orge import _lib


def bind(path):
    L = ctypes.CDLL(str(path))
    for name, function in vars(_lib.lib).items():
        if name.startswith("orge_") and hasattr(L, name):
            getattr(L, name).argtypes, getattr(L, name).restype = function.argtypes, function.restype
    L.orge_model_predict.argtypes = [c_uint64, c_uint64, c_int32, c_uint64, c_uint64, c_void_p, c_size_t, c_void_p, c_size_t]
    L.orge_model_predict.restype = L.orge_data_set_strings.restype = L.orge_trainer_margins.restype = c_uint64
    L.orge_data_set_strings.argtypes = [c_uint64, c_uint64, c_void_p, c_size_t, c_char_p, c_size_t, c_void_p, c_size_t]
    L.orge_data_set_strings.restype = c_int32
    L.orge_trainer_margins.argtypes = [c_uint64, c_void_p, c_size_t]
    for name in ("outputs", "rounds"):
        f = getattr(L, f"orge_model_{name}")
        f.argtypes, f.restype = [c_uint64], c_uint64
    return L


def session(L, data, towns):
    """Calls everything and yields whatever comes back."""
    error = ctypes.create_string_buffer(500)
    E = error, 500

    def told(x):
        return bool(x), error.value

    def arr(a, dtype="f4"):
        a = np.ascontiguousarray(a, dtype)
        keep.append(a)
        return a.ctypes.data, a.size

    def save(m):
        for form in (0, 1, 2):
            size = L.orge_model_save(m, form, None, 0)
            buffer = ctypes.create_string_buffer(size + 1)
            assert L.orge_model_save(m, form, buffer, size) == size
            yield buffer.raw[:size]

    keep, X, n = [], data["X"], len(data["X"])
    dense = L.orge_data_dense(*arr(X), n, 6, np.nan, *E)
    rows, columns = np.nonzero(~np.isnan(X))
    starts = np.concatenate([[0], np.cumsum((~np.isnan(X)).sum(axis=1))])
    sparse = L.orge_data_csr(*arr(starts, "u8"), *arr(columns, "u4"), *arr(X[rows, columns]), 6, np.nan, *E)
    text = L.orge_data_dense(*arr(X), n, 6, np.nan, *E)
    offsets, letters = _lib.pack(list(towns["city"]))
    yield L.orge_data_set_strings(text, 2, *arr(offsets, "u8"), letters, len(letters), *E)
    for d in (dense, sparse, text):
        yield L.orge_data_set_floats(d, b"label", 5, *arr(data["binary"]), 1, *E), L.orge_data_set_floats(d, b"weight", 6, *arr(data["weight"]), 1, *E)
        names = b"a,b,c,d,e,f"
        yield L.orge_data_set_text(d, b"feature_names", 13, names, len(names), *E)
    runs = [(dense, b"objective=binary:logistic\nnthread=2"), (sparse, b"max_depth=3\nsubsample=0.5"), (text, b"objective=binary:logistic\ncat_encoding=ctr"),
            (text, b"objective=binary:logistic\ngrow_policy=symmetric"), (dense, b"objective=multi:softprob\nnum_class=2")]
    for d, params in runs:
        first = 0
        for _ in range(2):  # The second time, continue the first model.
            t = L.orge_trainer_new(params, len(params), d, first, *E)
            yield told(t)
            k = 2 if b"multi" in params else 1
            for _ in range(4):
                yield L.orge_trainer_update(t, d, None, 0, *E)
            if b"symmetric" not in params:
                yield L.orge_trainer_update(t, d, *arr(np.tile([0.3, 1.0], n * k)), *E)
            margins = np.zeros(n * k, "f4")
            yield L.orge_trainer_margins(t, margins.ctypes.data, margins.size), margins.tobytes()
            if first:
                L.orge_model_free(first)
            first = L.orge_trainer_model(t, *E)
            L.orge_trainer_free(t)
        yield L.orge_model_outputs(first), L.orge_model_rounds(first)
        yield from save(first)
        for kind in range(6):
            out = np.zeros(n * k * 49 + n * 40, "f4")
            size = L.orge_model_predict(first, d, kind, 1, 3, *arr(out), *E)
            yield kind, size, keep[-1][:size].tobytes()
        p = L.orge_predictor_new(first, *E)
        for margin in (0, 1):
            one, many = np.zeros(k, "f4"), np.zeros(n * k, "f4")
            yield L.orge_predictor_row(p, X.ctypes.data, 6, margin, one.ctypes.data, k), one.tobytes()
            yield L.orge_predictor_rows(p, X.ctypes.data, X.size, margin, 2, many.ctypes.data, many.size), many.tobytes()
        L.orge_predictor_free(p)
        native = list(save(first))[2]
        again = L.orge_model_load(native, len(native), *E)
        yield list(save(again))
        L.orge_model_free(again)
        L.orge_model_free(first)
        yield L.orge_model_rounds(first)
    yield L.orge_data_set_groups(dense, *arr([1000, 2000], "u4"), *E)
    rank = b"objective=rank:pairwise"
    yield told(L.orge_trainer_new(rank, len(rank), dense, 0, *E))
    # Refusals and their messages.
    yield told(L.orge_data_dense(*arr(X), n, 7, np.nan, *E))
    yield told(L.orge_trainer_new(b"max_depth=x", 11, dense, 0, *E))
    yield told(L.orge_model_load(b"nonsense", 8, *E))
    yield told(L.orge_data_set_floats(dense, b"label", 5, *arr(X[0]), 1, *E))
    yield told(L.orge_data_set_groups(dense, *arr([5], "u4"), *E))
    for d in (dense, sparse, text):
        L.orge_data_free(d)


@pytest.mark.skipif(not (REFERENCE / "liborge.so").exists(), reason="no reference build")
def test_same_results_as_the_reference_build(data, towns):
    own, theirs = (list(session(bind(path), data, towns)) for path in (_lib.lib._name, REFERENCE / "liborge.so"))
    assert len(own) == len(theirs) > 100
    margins = None
    for i, (a, b) in enumerate(zip(own, theirs)):
        if a != b and a[0] == 3:
            # The reference build has a fault in approximate contributions: NaN for trees with empty leaves. The others must agree, and those
            # of a row must add up to its margin, which came two results before.
            (_, size, x), (_, same, y) = a, b
            x, y = np.frombuffer(x, "f4"), np.frombuffer(y, "f4")
            assert size == same and np.isnan(y).any() and np.isfinite(x).all() and np.array_equal(x[~np.isnan(y)], y[~np.isnan(y)])
            np.testing.assert_allclose(x.reshape(-1, 7).sum(axis=1), margins, atol=2e-5)
            continue
        assert a == b, f"result {i}"
        if isinstance(a, tuple) and len(a) == 3 and a[0] == 1:
            margins = np.frombuffer(a[2], "f4")
