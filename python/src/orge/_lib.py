"""The C interface of orge (liborge.so), called through ctypes."""

from ._np import np

import ctypes
import itertools
import os
import threading
from ctypes import c_char_p, c_float, c_int32, c_size_t, c_uint64, c_void_p


F32 = np.dtype(np.float32)


class OrgeError(ValueError):
    """An error reported by orge."""


def _load():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "liborge.so")
    try:
        return ctypes.CDLL(path)
    except OSError as e:
        if "ISA level" in str(e):
            e = "this processor is too old: orge needs x86-64-v3 (AVX2, FMA, BMI2), which Intel has had since 2013 and AMD since 2015"
        raise ImportError(f"cannot load {path}: {e}") from None


lib = _load()

_IN = (c_void_p, c_size_t)  # An array: address and number of elements.
_TEXT = (c_char_p, c_size_t)
_ERROR = (c_void_p, c_size_t)

for _name, _result, *_arguments in [
    *((f"floats_from_{k}", None, *_IN, *_IN) for k in ("doubles", "i64", "i32", "u8")),
    *((f"doubles_from_{k}", None, *_IN, *_IN) for k in ("floats", "i64", "i32", "u8")),
    ("look_floats", c_int32, *_IN),
    ("look_doubles", c_int32, *_IN),
    ("data_dense", c_uint64, *_IN, c_uint64, c_uint64, c_float, *_ERROR),
    ("data_csr", c_uint64, *_IN, *_IN, *_IN, c_uint64, c_float, *_ERROR),
    ("data_set_floats", c_int32, c_uint64, *_TEXT, *_IN, c_uint64, *_ERROR),
    ("data_set_groups", c_int32, c_uint64, *_IN, *_ERROR),
    ("data_set_text", c_int32, c_uint64, *_TEXT, *_TEXT, *_ERROR),
    ("data_set_names", c_int32, c_uint64, *_IN, *_TEXT, *_ERROR),
    ("data_set_categories", c_int32, c_uint64, c_uint64, *_IN, *_TEXT, *_ERROR),
    ("data_set_integers", c_int32, c_uint64, c_uint64, *_IN, *_ERROR),
    ("data_select", c_uint64, c_uint64, *_IN, c_int32, *_ERROR),
    ("data_open", c_uint64, *_TEXT, c_uint64, c_uint64, *_ERROR),
    ("data_describe", c_uint64, c_uint64, c_void_p, c_size_t),
    ("data_floats", c_uint64, c_uint64, *_TEXT, *_IN),
    ("data_groups", c_uint64, c_uint64, *_IN),
    ("data_save", c_int32, c_uint64, *_TEXT, c_int32, c_uint64, c_uint64, *_ERROR),
    ("data_free", None, c_uint64),
    ("trainer_new", c_uint64, *_TEXT, c_uint64, c_uint64, *_ERROR),
    ("trainer_plan", c_int32, c_uint64, c_uint64, c_int32),
    ("trainer_update", c_int32, c_uint64, c_uint64, *_IN, *_ERROR),
    ("trainer_set_learning_rate", c_int32, c_uint64, c_float, *_ERROR),
    ("trainer_metrics", c_uint64, c_uint64, c_void_p, c_size_t),
    ("trainer_score", c_int32, c_uint64, c_uint64, c_uint64, *_IN, *_ERROR),
    ("trainer_predictions", c_uint64, c_uint64, c_uint64, c_int32, *_IN),
    ("trainer_model", c_uint64, c_uint64, *_ERROR),
    ("trainer_free", None, c_uint64),
    ("watch_new", c_uint64, c_uint64, c_uint64, *_ERROR),
    ("watch_free", None, c_uint64),
    ("model_load", c_uint64, *_TEXT, *_ERROR),
    ("model_save", c_uint64, c_uint64, c_int32, c_void_p, c_size_t),
    ("model_describe", c_uint64, c_uint64, *_TEXT, c_void_p, c_size_t),
    ("model_set_attribute", c_int32, c_uint64, *_TEXT, *_TEXT, c_int32, *_ERROR),
    ("model_slice", c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, *_ERROR),
    ("model_average", c_uint64, *_IN, *_ERROR),
    ("model_dump", c_uint64, c_uint64, *_TEXT, c_int32, *_TEXT, c_void_p, c_size_t, *_ERROR),
    ("model_report", c_uint64, c_uint64, c_uint64, c_uint64, *_IN, *_TEXT, c_uint64, c_void_p, c_size_t, *_ERROR),
    ("model_importance", c_uint64, c_uint64, *_TEXT, *_IN, *_ERROR),
    ("model_predict_on", c_uint64, c_uint64, c_uint64, c_int32, c_uint64, c_uint64, c_uint64, *_IN, *_ERROR),
    ("model_free", None, c_uint64),
    ("predictor_new", c_uint64, c_uint64, *_ERROR),
    ("predictor_row", c_int32, c_uint64, *_IN, c_int32, *_IN),
    ("predictor_rows", c_int32, c_uint64, *_IN, c_int32, c_uint64, *_IN),
    ("predictor_batch", c_int32, c_uint64, *_IN, c_int32, c_uint64, *_IN, *_ERROR),
    ("predictor_free", None, c_uint64),
]:
    _function = getattr(lib, f"orge_{_name}")
    _function.restype, _function.argtypes = _result, _arguments
lib.blood_last_trap_msg.restype = c_char_p


def call(name, *arguments):
    """Calls a function that ends with an error buffer and returns 0 on failure."""
    error = ctypes.create_string_buffer(1000)
    result = getattr(lib, "orge_" + name)(*arguments, error, len(error))
    if not result:
        raise OrgeError(message(error))
    return result


def message(error):
    text = error.value or lib.blood_last_trap_msg() or b"unknown error"
    return text.decode("utf-8", "replace")


def read_bytes(write, guess=65536):
    """The bytes from a function that fills a buffer and returns the size, whether they fit or not."""
    while True:
        buffer = ctypes.create_string_buffer(guess)
        size = write(buffer, guess)
        if size <= guess:
            return buffer.raw[:size]
        guess = size


def array(values, dtype):
    """Address and length of a one-dimensional view. The caller must keep `values` alive, and pass the right dtype."""
    assert values.dtype == dtype and values.flags.c_contiguous
    return values.ctypes.data, values.size


def pack(texts):
    """Texts as offsets and bytes."""
    encoded = [t.encode() for t in texts]
    return np.array(list(itertools.accumulate(map(len, encoded), initial=0)), np.uint64), b"".join(encoded)


class Handle:
    """Owns an object inside orge. Models and predictors serve any number of threads at once. Data, trainers and watches serve one call at a
    time, so a call must hold their `lock`."""

    __slots__ = ("value", "lock", "_free")

    def __init__(self, kind, value):
        self.value, self.lock, self._free = value, threading.Lock(), getattr(lib, f"orge_{kind}_free")

    def __del__(self):
        self._free(self.value)
