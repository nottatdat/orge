"""The C interface of `learn/` in liborge.so, for `orge.linear_model`, `orge.tree` and `orge.ensemble`. Conversions only: nothing here computes a result."""

import contextlib
import ctypes
import os
import threading
import weakref
from ctypes import c_char_p, c_int32, c_size_t, c_uint64, c_void_p

import numpy as np
import scipy.sparse as sp

from . import _backend
from ._lib import lib

_ARRAY = (c_void_p, c_size_t)  # address and number of elements
_TEXT = (c_char_p, c_size_t)
_ERROR = (c_void_p, c_size_t)
_X = (*_ARRAY, *_ARRAY, *_ARRAY, c_uint64, c_uint64)  # values, starts of the rows, columns, shape

for _name, _result, *_arguments in [
    ("data", c_uint64, *_ERROR),
    ("data_set", c_int32, c_uint64, *_TEXT, *_ARRAY, c_uint64, *_ERROR),
    ("fit_lent", c_uint64, *_TEXT, *_TEXT, *_X, c_uint64, c_uint64, c_uint64, *_ARRAY, *_ERROR),
    ("ask_lent", c_uint64, *_TEXT, *_TEXT, *_TEXT, *_X, c_uint64, *_ERROR),
    ("predict_lent", c_uint64, c_uint64, *_TEXT, *_X, c_uint64, *_ARRAY, *_ERROR),
    ("score_lent", c_uint64, c_uint64, *_TEXT, *_X, c_uint64, c_uint64, *_ARRAY, *_ERROR),
    ("model_rules", c_uint64, c_uint64, *_TEXT, *_TEXT, c_uint64, c_uint64, c_uint64, c_int32, *_ARRAY, *_ERROR),
    ("model_save", c_uint64, c_uint64, *_ARRAY),
    ("model_load", c_uint64, *_TEXT, *_ERROR),
    ("model_part", c_uint64, c_uint64, c_uint64, *_ERROR),
    ("model_set", c_int32, c_uint64, *_ARRAY, *_ARRAY, *_ERROR),
    ("model_fact", c_uint64, c_uint64, *_TEXT, *_ERROR),
    ("model_text", c_uint64, c_uint64, *_TEXT, *_ARRAY),
    ("array_shape", c_uint64, c_uint64, *_ARRAY),
    ("array_values", c_uint64, c_uint64, *_ARRAY),
    ("free", None, c_uint64),
]:
    _function = getattr(lib, f"ol_{_name}")
    _function.restype, _function.argtypes = _result, _arguments


class _Error:
    """The buffer for a message at the end of the arguments."""

    __slots__ = ("arguments", "buffer")

    def __init__(self):
        self.buffer = ctypes.create_string_buffer(2000)
        self.arguments = (self.buffer, 2000)

    def check(self, result):
        if result:
            return result
        text = self.buffer.value.decode(errors="replace")
        if "step_size * alpha_scaled == 1" in text:  # scikit-learn has this one case as a division by zero
            raise ZeroDivisionError(text)
        if text:
            raise ValueError(text)
        raise RuntimeError(f"internal error in liborge.so: {(lib.blood_last_trap_msg() or b'unknown').decode(errors='replace')}")


def _text(s):
    b = s.encode()
    return b, len(b)


def _array(x, dtype=np.float64):
    """An array that the caller must keep, its address and its size."""
    x = np.ascontiguousarray(x, dtype=dtype)
    return x, x.ctypes.data if x.size else None, x.size


class _Handle:
    h = 0

    def __init__(self, h):
        self.h = h

    def __del__(self, free=lib.ol_free):
        if self.h:
            free(self.h)


class Data(_Handle):
    """Features, which stay in numpy's memory and are lent to Blood for the time of a call, and a handle for the rest."""

    def __init__(self, X):
        if sp.issparse(X):
            if X.format != "csr":
                X = X.tocsr()
            if not X.has_canonical_format:
                X = X.copy()  # do not touch the caller's
                X.sum_duplicates()
            # The bits of 32-bit indices are the same with and without sign, and Blood refuses those that are too large.
            i = X.indices.view(np.uint32) if X.indices.dtype == np.int32 else X.indices
            parts = [_array(X.data), _array(X.indptr, np.uint64), _array(i, np.uint32)]
        else:
            parts = [_array(X), (None, None, 0), (None, None, 0)]
        self._kept = parts
        self.x = [v for _, address, size in parts for v in (address, size)] + [int(n) for n in X.shape]

    def _open(self):
        if not self.h:
            e = _Error()
            self.h = e.check(lib.ol_data(*e.arguments))
        return self.h

    def set(self, name, values, cols=1):
        """Gives `y`, `weight`, `init` or a `fold`."""
        e = _Error()
        v, address, size = _array(values)
        e.check(lib.ol_data_set(self._open(), *_text(name), address, size, cols, *e.arguments))


def _take(h):
    """The numpy array for an array in Blood, which is freed."""
    try:
        shape = np.zeros(lib.ol_array_shape(h, None, 0), dtype=np.uint64)
        lib.ol_array_shape(h, shape.ctypes.data, shape.size)
        out = np.empty(lib.ol_array_values(h, None, 0))
        lib.ol_array_values(h, out.ctypes.data, out.size)
        return out.reshape([int(n) for n in shape])
    finally:
        lib.ol_free(h)


def _lines(params):
    return "".join(f"{k}={v}\n" for k, v in params.items())


def ask(what, name, params, data):
    """What an estimator would do with the data (`samples`, `weights`, `pruning_path`), without the model."""
    e = _Error()
    return _take(e.check(lib.ol_ask_lent(*_text(what), *_text(name), *_text(_lines(params)), *data.x, data._open(), *e.arguments)))


_forking = threading.Lock()
_models: "weakref.WeakSet[Model]" = weakref.WeakSet()
_held: "list[Model]" = []


def _before_fork():
    # A model that another thread is asking would stay busy forever in the new process, so wait for the calls under way.
    _forking.acquire()
    _held[:] = _models
    for m in _held:
        m._lock.acquire()


def _after_fork():
    for m in _held:
        m._lock.release()
    _held.clear()
    _forking.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork, after_in_parent=_after_fork, after_in_child=_after_fork)


class Model(_Handle):
    """A fitted model in Blood. It serves one call at a time, so that calls from several threads wait for each other."""

    def __init__(self, name, params, data, old=None, threads=1, backend=_backend.OURS):
        e = _Error()
        self._guard()
        with old._lock if old else contextlib.nullcontext(), _backend.limited(backend, threads):
            self.h = e.check(lib.ol_fit_lent(*_text(name), *_text(_lines(params)), *data.x, data._open(), old.h if old else 0, threads, *backend.table, *e.arguments))

    @classmethod
    def _of(cls, h):
        out = cls.__new__(cls)
        out.h = h
        out._guard()
        return out

    def _guard(self):
        self._lock = threading.Lock()
        with _forking:
            _models.add(self)

    @classmethod
    def load(cls, file):
        e = _Error()
        return cls._of(e.check(lib.ol_model_load(file, len(file), *e.arguments)))

    def save(self):
        with self._lock:
            n = lib.ol_model_save(self.h, None, 0)
            buffer = ctypes.create_string_buffer(n)
            lib.ol_model_save(self.h, buffer, n)
        return buffer.raw

    def __reduce__(self):
        return Model.load, (self.save(),)

    def part(self, i):
        """Tree `i` of an ensemble as a model of its own."""
        e = _Error()
        with self._lock:
            return Model._of(e.check(lib.ol_model_part(self.h, i, *e.arguments)))

    def text(self, what):
        """The lines of `facts` or `warnings`."""
        with self._lock:
            n = lib.ol_model_text(self.h, *_text(what), None, 0)
            buffer = ctypes.create_string_buffer(n + 1)
            lib.ol_model_text(self.h, *_text(what), buffer, n)
        return [s for s in buffer.raw[:n].decode().split("\n") if s]

    def fact(self, name):
        """A fitted attribute, or None."""
        e = _Error()
        with self._lock:
            h = lib.ol_model_fact(self.h, *_text(name), *e.arguments)
        if not h:
            if e.buffer.value:
                e.check(0)
            return None
        return _take(h)

    def with_coefficients(self, coef, intercept):
        """A copy with other coefficients. Copies of an estimator may share this model."""
        out = Model.load(self.save())
        e = _Error()
        a, a_address, a_size = _array(coef)
        b, b_address, b_size = _array(intercept)
        e.check(lib.ol_model_set(out.h, a_address, a_size, b_address, b_size, *e.arguments))
        return out

    def rules(self, features, classes, max_depth, spacing, decimals, weights):
        def write(buffer, n):
            e = _Error()
            with self._lock:
                return e.check(lib.ol_model_rules(self.h, *_text("\n".join(features)), *_text("\n".join(classes)), max_depth, spacing, decimals, weights, buffer, n, *e.arguments))

        n = write(None, 0)
        buffer = ctypes.create_string_buffer(n)
        write(buffer, n)
        return buffer.raw.decode()

    def predict(self, X, kind="predict", threads=1, backend=_backend.OURS):
        e = _Error()
        d = Data(X)
        with self._lock, _backend.limited(backend, threads):
            h = lib.ol_predict_lent(self.h, *_text(kind), *d.x, threads, *backend.table, *e.arguments)
        return _take(e.check(h))

    def score(self, X, y, sample_weight=None, scoring="None", threads=1, backend=_backend.OURS):
        e = _Error()
        d = Data(X)
        d.set("y", y, y.shape[1] if y.ndim == 2 else 1)
        if sample_weight is not None:
            d.set("weight", sample_weight)
        with self._lock, _backend.limited(backend, threads):
            h = lib.ol_score_lent(self.h, *_text(scoring), *d.x, d._open(), threads, *backend.table, *e.arguments)
        return float(_take(e.check(h)))
