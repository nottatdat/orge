"""Stands in for numpy where it is not installed: the part of it that this package uses, under numpy's names.

The numbers are in one block of memory, row by row, as Blood wants them. Every selection is a copy; assignment to a selection works. Moving large data
in and out is quick, because Python's `array` does it. Calculations go through Python's numbers: enough for labels and results, not for much more.
"""

import builtins
import contextlib
import itertools
import math
import operator
import os
import random as _python_random
from array import array as _store

_all, _any, _abs, _min, _max, _sum, _bool = all, any, abs, min, max, sum, bool

inf, nan = math.inf, math.nan
bool_ = _bool


class generic:
    """numpy's single values. Ours are Python's own, so nothing is an instance."""


class dtype:
    """The type of the elements; one object for each."""

    _known: dict = {}

    def __new__(cls, t):
        found = cls._known.get(t if isinstance(t, (str, type)) else None)
        if isinstance(t, dtype):
            return t
        if found is None:
            raise TypeError(f"cannot interpret {t!r} as a data type")
        return found

    @classmethod
    def _make(cls, name, kind, code, size, *more):
        """`code` is the letter of Python's `array`; without one, the elements are objects in a list."""
        d = object.__new__(cls)
        d.name, d.kind, d.code, d.itemsize = name, kind, code, size
        d.type = type(name, (generic,), {"__new__": lambda c, v=0: d._cast([v])[0], "_dtype": d})
        for k in (name, d.type, *more):
            cls._known[k] = d
        return d

    def _cast(self, values):
        """Python values as elements of this type, in a store."""
        if self.code is None:
            return list(map(str, values)) if self.kind == "U" else list(values)
        if self.kind == "f":
            return _store(self.code, values)
        if self.kind == "b":
            return _store("B", map(_bool, values))
        if isinstance(values, _store) and values.typecode not in "fd":
            return values[:] if values.typecode == self.code else _store(self.code, values)
        return _store(self.code, map(int, values))

    def __eq__(self, other):
        try:
            return dtype(other) is self
        except TypeError:
            return False

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        return f"dtype('{self.name}')"

    __str__ = lambda self: self.name

    def __reduce__(self):
        return dtype, (self.name,)

    def newbyteorder(self, _):
        return self


for _spec in [
    ("bool", "b", "B", 1, _bool, "?"), ("int8", "i", "b", 1), ("int16", "i", "h", 2), ("int32", "i", "i", 4, "i4"), ("int64", "i", "q", 8, int, "i8"),
    ("uint8", "u", "B", 1), ("uint16", "u", "H", 2), ("uint32", "u", "I", 4), ("uint64", "u", "Q", 8), ("float32", "f", "f", 4, "f4"), ("float64", "f", "d", 8, float, "f8"),
    ("object", "O", None, 8, object, "O"), ("str", "U", None, 4, str, "U"), ("bytes", "S", None, 1, bytes, "S"),
]:
    _d = dtype._make(*_spec)
    if _spec[0] not in ("bool", "object", "str", "bytes"):
        globals()[_spec[0]] = _d.type
_BOOL, _OBJECT, _TEXT, _BYTES, _I64, _F64 = (dtype(k) for k in ("bool", "object", "str", "bytes", "int64", "float64"))
intp, intc = int64, int32  # noqa: F821
_LETTERS = {"b": "int8", "h": "int16", "i": "int32", "l": "int64", "q": "int64", "B": "uint8", "H": "uint16", "I": "uint32", "L": "uint64", "Q": "uint64", "f": "float32", "d": "float64", "?": "bool"}


def result_type(*types):
    """The type that holds the values of all."""
    types = [getattr(t, "dtype", t) for t in types]
    ds = {dtype(t) for t in types}
    if len(ds) == 1:
        return ds.pop()
    for d in (_OBJECT, _TEXT, _BYTES):
        if d in ds:
            return _OBJECT if d is _BYTES else d
    size = lambda kinds: _max((d.itemsize for d in ds if d.kind in kinds), default=0)
    if size("f"):
        return dtype("float64" if size("iu") > 2 or size("f") == 8 else "float32")
    i, u = size("i"), size("u")
    if i and u:
        return dtype("float64") if u == 8 else dtype(f"int{8 * _max(i, 2 * u)}")
    return dtype(f"{'int' if i else 'uint'}{8 * (i or u)}") if i or u else _BOOL


class _Address:
    def __init__(self, x):
        self._x = x
        self.data = x._v.buffer_info()[0] if isinstance(x._v, _store) else None


class _Flags:
    c_contiguous = True
    writeable = True


class ndarray:
    """An array of one to a few dimensions."""

    __slots__ = ("_v", "shape", "dtype", "_locked", "__weakref__")
    __hash__ = None

    def __init__(self, values, shape, d):
        self._v, self.shape, self.dtype, self._locked = values, shape, d, False

    # ---- facts ----

    ndim = property(lambda self: len(self.shape))
    size = property(lambda self: math.prod(self.shape))
    nbytes = property(lambda self: self.size * self.dtype.itemsize)
    ctypes = property(_Address)
    base = None

    @property
    def flags(self):
        f = _Flags.__new__(_LockedFlags)
        object.__setattr__(f, "_x", self)
        return f

    def __len__(self):
        if not self.shape:
            raise TypeError("len() of an array without dimensions")
        return self.shape[0]

    def __iter__(self):
        if not self.shape:
            raise TypeError("cannot iterate over an array without dimensions")
        if len(self.shape) == 1:
            return iter(self.tolist())
        return (self[i] for i in range(self.shape[0]))

    def __contains__(self, value):
        return value in self._flat()

    def _flat(self):
        """All elements as Python values."""
        if self.dtype.kind == "b":
            return list(map(_bool, self._v))
        return self._v if self.dtype.code is None else self._v.tolist()

    def tolist(self):
        out = self._flat()
        if not self.shape:
            return out[0]
        for n in reversed(self.shape[1:]):
            count = len(out) // n if n else 0
            out = [out[i * n : (i + 1) * n] for i in range(count)] if n else [[] for _ in range(math.prod(self.shape[:-1]))]
        return list(out)

    def item(self, *at):
        if at:
            return self[at if len(at) > 1 else at[0]] if len(at) > 1 or self.ndim < 2 else self._flat()[at[0]]
        if self.size != 1:
            raise ValueError("can only convert an array of size 1 to a Python value")
        return self._flat()[0]

    def __buffer__(self, _flags=0):
        return self.data

    @property
    def data(self):
        """The memory as a `memoryview`."""
        if not isinstance(self._v, _store):
            raise TypeError(f"an array of type {self.dtype} has no buffer")
        return memoryview(self._v).cast("B").cast(self.dtype.code, self.shape) if self.size else memoryview(self._v)

    def tobytes(self):
        return self._v.tobytes()

    def __array__(self, dtype=None, copy=None):
        import numpy  # Somebody has it after all.

        return numpy.array(self.tolist(), dtype=dtype or self.dtype.name).reshape(self.shape)

    def __repr__(self):
        rows = self.tolist()
        shown = repr(rows) if self.size <= 1000 else f"<{' x '.join(map(str, self.shape))} values>"
        return f"array({shown}, dtype={self.dtype})"

    def __reduce__(self):
        return ndarray, (self._v, self.shape, self.dtype)

    def __copy__(self):
        return self.copy()

    def __deepcopy__(self, _memo):
        return self.copy()

    # ---- other forms ----

    def copy(self, order="C"):
        return ndarray(self._v[:], self.shape, self.dtype)

    def astype(self, t, copy=True):
        d = dtype(t)
        if d is self.dtype:
            return self.copy() if copy else self
        if self.dtype.kind in "US" and d.kind == "f":
            return ndarray(_store(d.code, map(float, self._v)), self.shape, d)
        if d.kind == "f" and len(self._v) >= _MANY and (d.code, self.dtype.code) in _QUICK:
            return ndarray(_converted(self._v, d.code), self.shape, d)
        if d.code == "f" and self.dtype.code == "d" or d.kind == "f" and self.dtype.kind in "iu":
            return ndarray(_store(d.code, self._v), self.shape, d)
        if d.kind == "f" and self.dtype is _OBJECT:
            return ndarray(_store(d.code, (nan if v is None else float(v) for v in self._v)), self.shape, d)
        if d.kind in "iu" and self.dtype.kind == "f" and not _all(map(math.isfinite, self._v)):
            return ndarray(_store(d.code, (int(v) if math.isfinite(v) else 0 for v in self._v)), self.shape, d)
        return ndarray(d._cast(self._flat() if self.dtype.kind == "b" else self._v), self.shape, d)

    def view(self, t):
        d = dtype(t)
        out = _store(d.code)
        out.frombytes(self._v.tobytes())
        return ndarray(out, self.shape, d)

    def reshape(self, *shape, order="C"):
        shape = tuple(int(n) for n in (shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape))
        if -1 in shape:
            known = -math.prod(shape)
            shape = tuple((self.size // known if known else 0) if n == -1 else n for n in shape)
        if math.prod(shape) != self.size:
            raise ValueError(f"cannot reshape an array of size {self.size} into shape {shape}")
        return ndarray(self._v, shape, self.dtype)  # The same memory, as in numpy.

    def ravel(self, order="C"):
        return self.reshape(-1)

    def flatten(self):
        return self.copy().reshape(-1)

    def squeeze(self):
        return self.reshape(tuple(n for n in self.shape if n != 1))

    def transpose(self, *axes):
        axes = tuple(axes[0] if len(axes) == 1 and not isinstance(axes[0], int) else axes) or tuple(reversed(range(self.ndim)))
        shape = tuple(self.shape[a] for a in axes)
        if self.ndim < 2 or not self.size:
            return ndarray(self._v[:], shape, self.dtype)
        if self.ndim == 2 and axes == (1, 0):
            out = self._v[:]
            rows, cols = self.shape
            for j in range(cols):
                out[j * rows : (j + 1) * rows] = self._v[j::cols]
            return ndarray(out, shape, self.dtype)
        steps = _steps(self.shape)
        return ndarray(_pick(self._v, _offsets([range(n) for n in shape], [steps[a] for a in axes]), self.dtype), shape, self.dtype)

    T = property(lambda self: self.transpose())

    def swapaxes(self, a, b):
        axes = list(range(self.ndim))
        axes[a], axes[b] = axes[b], axes[a]
        return self.transpose(axes)

    def sort(self):
        self._v[:] = array(_sorted(self._flat()), self.dtype)._v

    def fill(self, value):
        self[...] = value

    # ---- selection ----

    def __getitem__(self, key):
        v = self._v
        if type(key) is slice and len(self.shape) == 1:
            v = v[key]
            return ndarray(v, (len(v),), self.dtype)
        if type(key) is int and len(self.shape) == 1:
            return _bool(v[key]) if self.dtype.kind == "b" else v[key]
        if type(key) is tuple and len(key) == 2 == len(self.shape) and type(key[1]) is int and key[0] == slice(None):  # A column.
            n = self.shape[1]
            if not -n <= key[1] < n:
                raise IndexError(f"index {key[1]} is out of bounds for {n} columns")
            return ndarray(v[key[1] % n :: n], (self.shape[0],), self.dtype)
        offsets, shape = _locate(self.shape, key)
        if not shape and shape is not None and not isinstance(key, ndarray) and not (key is ... or key == (...,)):
            x = v[offsets[0]]
            return _bool(x) if self.dtype.kind == "b" else x
        return ndarray(_pick(v, offsets, self.dtype), shape, self.dtype)

    def __setitem__(self, key, value):
        if self._locked:
            raise ValueError("assignment destination is read-only")
        if type(key) is tuple and len(key) == 2 == len(self.shape) and type(key[1]) is int and key[0] == slice(None) and isinstance(value, ndarray) and value.shape == self.shape[:1]:
            self._v[key[1] % self.shape[1] :: self.shape[1]] = value.astype(self.dtype, copy=False)._v
            return
        offsets, shape = _locate(self.shape, key)
        if isinstance(value, ndarray) or isinstance(value, (list, tuple)) and self.dtype is not _OBJECT or isinstance(value, (list, tuple)) and shape:
            new = broadcast_to(asarray(value), shape).astype(self.dtype, copy=False)._v
            for at, x in zip(offsets, new):
                self._v[at] = x
        else:
            x = self.dtype._cast([value])[0]
            for at in offsets:
                self._v[at] = x

    # ---- arithmetic ----

    def _with(self, other, f, d=None, turned=False):
        if not isinstance(other, ndarray):
            if isinstance(other, (list, tuple)):
                other = asarray(other)
            elif d is None:  # As in numpy, a single Python number does not widen the type.
                d = self.dtype if isinstance(other, _bool) or self.dtype.kind == "f" and isinstance(other, (int, float)) or self.dtype.kind in "iu" and isinstance(other, int) else (
                    _I64 if self.dtype is _BOOL and isinstance(other, int) else _F64)
        a = self
        if isinstance(other, ndarray):
            d = d or result_type(a.dtype, other.dtype)
            shape = _common(a.shape, other.shape)
            x, y = broadcast_to(a, shape)._flat(), broadcast_to(other, shape)._flat()
        else:
            shape, x, y = a.shape, a._flat(), itertools.repeat(other)
        return ndarray(d._cast(map(f, y, x) if turned else map(f, x, y)), shape, d)

    def _float(self):
        return self.dtype if self.dtype.kind == "f" else _F64

    __add__ = __radd__ = lambda self, o: self._with(o, operator.add)
    __mul__ = __rmul__ = lambda self, o: self._with(o, operator.mul)
    __sub__ = lambda self, o: self._with(o, operator.sub)
    __rsub__ = lambda self, o: self._with(o, operator.sub, turned=True)
    __truediv__ = lambda self, o: self._with(o, _divide, None if self.dtype.kind == "f" else _F64)
    __rtruediv__ = lambda self, o: self._with(o, _divide, self._float(), turned=True)
    __pow__ = lambda self, o: self._with(o, operator.pow)
    __neg__ = lambda self: ndarray(self.dtype._cast(map(operator.neg, self._v)), self.shape, self.dtype)
    __abs__ = lambda self: ndarray(self.dtype._cast(map(_abs, self._v)), self.shape, self.dtype)
    __lt__ = lambda self, o: self._with(o, operator.lt, _BOOL)
    __le__ = lambda self, o: self._with(o, operator.le, _BOOL)
    __gt__ = lambda self, o: self._with(o, operator.gt, _BOOL)
    __ge__ = lambda self, o: self._with(o, operator.ge, _BOOL)
    __eq__ = lambda self, o: self._with(o, operator.eq, _BOOL)
    __ne__ = lambda self, o: self._with(o, operator.ne, _BOOL)
    __and__ = lambda self, o: self._with(o, operator.and_)
    __or__ = lambda self, o: self._with(o, operator.or_)
    __invert__ = lambda self: ndarray(self.dtype._cast(map(operator.not_ if self.dtype is _BOOL else operator.invert, self._v)), self.shape, self.dtype)

    def __isub__(self, other):
        self[...] = self - other
        return self

    def __bool__(self):
        if self.size != 1:
            raise ValueError("the truth value of an array with several elements is ambiguous: use any() or all()")
        return _bool(self._v[0])

    __float__ = lambda self: float(self.item())
    __int__ = lambda self: int(self.item())

    def __index__(self):
        if self.size == 1 and self.dtype.kind in "iu":
            return self.item()
        raise TypeError("only an integer array with one element can be an index")

    # ---- summaries ----

    def _over(self, axis, f, d=None):
        """`f` of the lists along an axis, or of everything."""
        if axis is None or self.ndim == 1:
            return f(self._flat())
        axis %= self.ndim
        n = self.shape[axis]
        x = (self if axis == self.ndim - 1 else self.transpose([a for a in range(self.ndim) if a != axis] + [axis]))._flat()
        shape = self.shape[:axis] + self.shape[axis + 1 :]
        d = d or self.dtype
        return ndarray(d._cast(f(x[i * n : (i + 1) * n]) for i in range(math.prod(shape))), shape, d)

    def sum(self, axis=None):
        return self._over(axis, _total, _I64 if self.dtype.kind in "biu" else None)

    def mean(self, axis=None):
        return self._over(axis, lambda x: _total(x) / len(x) if len(x) else nan, self._float())

    def std(self, axis=None):
        def spread(x):
            m = _total(x) / len(x)
            return math.sqrt(_total([(v - m) ** 2 for v in x]) / len(x))

        return self._over(axis, spread, self._float())

    def min(self, axis=None):
        return self._over(axis, lambda x: _extreme(x, _min))

    def max(self, axis=None):
        return self._over(axis, lambda x: _extreme(x, _max))

    def any(self, axis=None):
        return self._over(axis, _any, _BOOL)

    def all(self, axis=None):
        return self._over(axis, _all, _BOOL)

    def argmax(self, axis=None):
        def first(x):
            if self.dtype.kind == "f":
                for i, v in enumerate(x):
                    if v != v:
                        return i
            return x.index(_max(x))

        return self._over(axis, first, _I64)

    def argsort(self):
        x = self._flat()
        return ndarray(_store("q", sorted(range(len(x)), key=lambda i: _order(x[i]))), self.shape, _I64)

    def cumsum(self, axis=None, dtype=None):
        d = _dtype(dtype) or (_I64 if self.dtype.kind in "biu" else self.dtype)
        return ndarray(d._cast(itertools.accumulate(self._flat())), (self.size,), d)

    def clip(self, min=None, max=None):
        low, high = -inf if min is None else min, inf if max is None else max
        if self.dtype.kind in "iu" and self.size and low <= _min(self._v) and _max(self._v) <= high:
            return self.copy()
        return ndarray(self.dtype._cast(v if v != v else low if v < low else high if v > high else v for v in self._v), self.shape, self.dtype)


class _LockedFlags(_Flags):
    @property
    def writeable(self):
        return not self._x._locked

    @writeable.setter
    def writeable(self, value):
        self._x._locked = not value


# ---- helpers ----

# Blood converts many numbers at once; for a few, the way to it takes longer than the work. By the letters of the new type and the old one.
_MANY = 64
_QUICK = {("f", "d"): "floats_from_doubles", ("f", "q"): "floats_from_i64", ("f", "i"): "floats_from_i32", ("f", "B"): "floats_from_u8",
          ("d", "f"): "doubles_from_floats", ("d", "q"): "doubles_from_i64", ("d", "i"): "doubles_from_i32", ("d", "B"): "doubles_from_u8"}


def _converted(values, code):
    """A store of numbers as one of 32-bit or 64-bit floats."""
    from .._lib import lib

    out = _store(code, bytes(8 if code == "d" else 4)) * len(values)
    getattr(lib, "orge_" + _QUICK[code, values.typecode])(*values.buffer_info(), *out.buffer_info())
    return out


def not_finite(x):
    """Whether NaN and whether infinity is among floats."""
    if len(x._v) < _MANY:
        return _any(v != v for v in x._v), _any(v in (inf, -inf) for v in x._v)
    from .._lib import lib

    found = (lib.orge_look_floats if x.dtype.code == "f" else lib.orge_look_doubles)(*x._v.buffer_info())
    return _bool(found & 1), _bool(found & 2)


def _dtype(t):
    return None if t is None else dtype(t)


def _divide(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return nan if a == 0 or a != a else math.copysign(inf, a) * math.copysign(1.0, b)


def _total(x):
    if len(x) and isinstance(x[0], float):
        try:
            return math.fsum(x)
        except (OverflowError, ValueError):  # Infinities.
            return _sum(x)
    return _sum(x)


def _has_nan(x):
    return _any(map(operator.ne, x, x))


def _extreme(x, f):
    if not len(x):
        raise ValueError("the smallest or largest of no elements does not exist")
    return nan if _has_nan(x) else f(x)


def _order(v):
    return (v != v, v)  # NaN last.


def _sorted(x):
    return sorted(x, key=_order) if _has_nan(x) else sorted(x)


def _steps(shape):
    """How far apart neighbours are along each axis."""
    return [math.prod(shape[i + 1 :]) for i in range(len(shape))]


def _offsets(chosen, steps):
    """The places in memory of all combinations of the chosen positions."""
    if len(chosen) == 1 and steps[0] == 1:
        return chosen[0]
    out = [0]
    for positions, step in zip(chosen, steps):
        out = [o + p * step for o in out for p in positions]
    return out


def _pick(values, offsets, d):
    if d.code is None:
        return [values[o] for o in offsets]
    return _store(values.typecode, map(values.__getitem__, offsets))


def _locate(shape, key):
    """The places in memory that `key` selects, and the shape of the selection."""
    keys = list(key) if type(key) is tuple else [key]
    keys = [asarray(k) if isinstance(k, (list, tuple, range)) else k for k in keys]
    if len(keys) == 1 and isinstance(keys[0], ndarray) and keys[0].dtype is _BOOL and keys[0].ndim > 1:
        if keys[0].shape != shape:
            raise IndexError("the mask has another shape than the array")
        chosen = [i for i, v in enumerate(keys[0]._v) if v]
        return chosen, (len(chosen),)
    used = _sum(k is not None and k is not ... for k in keys)
    if used > len(shape):
        raise IndexError(f"too many indices: the array has {len(shape)} dimensions")
    where = next((i for i, k in enumerate(keys) if k is ...), len(keys))
    keys[where : where + 1] = [slice(None)] * (len(shape) - used)
    steps, chosen, sizes, axis = _steps(shape), [], [], 0
    for k in keys:
        if k is None:
            sizes.append((1,))
            continue
        n = shape[axis]
        if isinstance(k, slice):
            p = range(n)[k]
            sizes.append((len(p),))
        elif isinstance(k, ndarray):
            if k.dtype is _BOOL:
                if k.shape != (n,):
                    raise IndexError(f"the mask has {k.size} elements, the axis {n}")
                p = [i for i, v in enumerate(k._v) if v]
                sizes.append((len(p),))
            elif k.dtype.kind in "iu" or not k.size:
                p = k._v if k.size and k.dtype.kind in "iu" and _min(k._v) >= 0 and _max(k._v) < n else [_place(int(i), n) for i in k._v]
                sizes.append(k.shape)
            else:
                raise IndexError("an array of indices must hold integers or booleans")
        else:
            p = (_place(operator.index(k), n),)
            sizes.append(())
        chosen.append(p)
        axis += 1
    return _offsets(chosen, steps), tuple(itertools.chain.from_iterable(sizes))


def _place(i, n):
    if not -n <= i < n:
        raise IndexError(f"index {i} is out of bounds for an axis of size {n}")
    return i + n if i < 0 else i


def _common(a, b):
    """The shape that both can be stretched to."""
    out = []
    for x, y in itertools.zip_longest(reversed(a), reversed(b), fillvalue=1):
        if x != y and 1 not in (x, y):
            raise ValueError(f"the shapes {a} and {b} do not fit together")
        out.append(y if x == 1 else x)
    return tuple(reversed(out))


# ---- making arrays ----


def asarray(x, dtype=None):
    """An array of numbers, texts or objects from an array, a buffer, a number or nested lists."""
    d = _dtype(dtype)
    if isinstance(x, ndarray):
        return x if d is None or d is x.dtype else x.astype(d)
    own = _from_buffer(x)
    if own is None:
        x = _listed(x)
        values, shape, kinds = _flatten(x)
        own = _typed(values, shape, d, kinds)
    return own if d is None or d is own.dtype else own.astype(d)


def _from_buffer(x):
    if isinstance(x, (str, bytes, list, tuple)) or x is None:
        return None
    try:
        m = memoryview(x)
    except TypeError:
        return None
    letter = m.format.lstrip("@=<")
    if letter not in _LETTERS:
        raise TypeError(f"cannot read a buffer of format {m.format!r}")
    d, shape = dtype(_LETTERS[letter]), tuple(m.shape)
    out = _store(d.code)
    out.frombytes(m.cast("B") if m.c_contiguous and m.nbytes else m.tobytes())
    return ndarray(out, shape, d)


def _listed(x):
    """Plain lists from the containers of other libraries, which all have a method for it."""
    for name in ("tolist", "to_list", "to_pylist"):
        if hasattr(x, name):
            return getattr(x, name)()
    if hasattr(x, "__array__") and not hasattr(x, "__len__"):
        raise TypeError(f"cannot read a {type(x).__name__} without numpy")
    return x if isinstance(x, (list, tuple)) else list(x) if hasattr(x, "__iter__") and not isinstance(x, (str, bytes, dict)) else x


def _flatten(x):
    shape = ()
    if not isinstance(x, (list, tuple)):
        return [x], shape, {type(x)}
    flat = x
    while True:
        shape += (len(flat) // (math.prod(shape) or 1) if shape else len(flat),)
        kinds = set(map(type, flat))
        if not len(flat) or not isinstance(flat[0], (list, tuple, ndarray)):
            break
        sizes = set(map(len, flat)) if kinds <= {list, tuple} else {len(v) if isinstance(v, (list, tuple)) else v.shape if isinstance(v, ndarray) else -1 for v in flat}
        if len(sizes) != 1:
            raise ValueError("setting an array element with a sequence: the rows have different lengths")
        if isinstance(flat[0], ndarray):
            d = result_type(*(v.dtype for v in flat))
            return ndarray(d._cast(itertools.chain.from_iterable(v._flat() for v in flat)), None, d), shape + flat[0].shape, None
        if not len(flat[0]):
            return [], (*shape, 0), set()
        flat = list(itertools.chain.from_iterable(flat))
    if _any(issubclass(k, (list, tuple, ndarray)) for k in kinds):
        raise ValueError("setting an array element with a sequence: the rows have different lengths")
    return flat, shape, kinds


def _typed(values, shape, d, kinds=None):
    """Values as an array of type `d`, or of the type that fits `kinds`, the types that are among them."""
    if isinstance(values, ndarray):
        return ndarray(values._v, shape, values.dtype)
    kinds = set(map(type, values)) if kinds is None else kinds
    if d is None:
        if not values or kinds <= {float, int} and float in kinds:
            d = _F64
        elif kinds == {_bool}:
            d = _BOOL
        elif kinds <= {int, _bool}:
            d = _I64 if _max(values) < 1 << 63 else dtype("uint64")
        elif kinds == {bytes}:
            d = _BYTES
        elif kinds <= {float, int, _bool}:
            d = _F64
        elif str in kinds and kinds <= {str, float, int, _bool}:
            d = _TEXT
        else:
            d = _OBJECT
    elif d.kind == "f" and type(None) in kinds:
        values = [nan if v is None else v for v in values]
    if d.kind == "f" and _any(isinstance(v, str) for v in values[:1]):
        values = [float(v) for v in values]
    return ndarray(d._cast(values), shape, d)


def array(x, dtype=None, copy=True):
    out = asarray(x, dtype)
    return out.copy() if out is x else out


def ascontiguousarray(x, dtype=None):
    out = asarray(x, dtype)
    return out if out.ndim else out.reshape(1)


def _filled(shape, value, d):
    shape = (int(shape),) if not isinstance(shape, (tuple, list)) else tuple(int(n) for n in shape)
    return ndarray(d._cast([value]) * math.prod(shape), shape, d)


def zeros(shape, dtype=float):
    d = _dtype(dtype)
    return _filled(shape, None if d is _OBJECT else 0, d)


empty = zeros


def ones(shape, dtype=float):
    return _filled(shape, 1, _dtype(dtype))


def full(shape, value, dtype=None):
    return _filled(shape, value, _dtype(dtype) or asarray(value).dtype)


def arange(*bounds, dtype=None):
    out = ndarray(_store("q", range(*map(int, bounds))), (len(range(*map(int, bounds))),), _I64)
    return out if dtype is None else out.astype(dtype)


def broadcast_to(x, shape):
    x = asarray(x)
    shape = (shape,) if isinstance(shape, int) else shape
    if x.shape == tuple(shape):
        return x
    own = (1,) * (len(shape) - x.ndim) + x.shape
    if len(shape) < x.ndim or _any(a not in (1, b) for a, b in zip(own, shape)):
        raise ValueError(f"cannot stretch the shape {x.shape} to {tuple(shape)}")
    if x.size == 1:
        return ndarray(x._v * math.prod(shape), tuple(shape), x.dtype)
    steps = [0 if a == 1 else s for a, s in zip(own, _steps(own))]
    return ndarray(_pick(x._v, _offsets([range(n) for n in shape], steps), x.dtype), tuple(shape), x.dtype)


# ---- numpy's functions ----


def ndim(x):
    return len(shape(x))


def shape(x):
    s = getattr(x, "shape", None)
    return tuple(s) if s is not None else asarray(x).shape


def ravel(x):
    return asarray(x).reshape(-1)


def squeeze(x):
    return asarray(x).squeeze()


def moveaxis(x, source, target):
    axes = [a for a in range(x.ndim) if a != source % x.ndim]
    axes.insert(target % x.ndim, source % x.ndim)
    return x.transpose(axes)


def atleast_1d(x):
    x = asarray(x)
    return x if x.ndim else x.reshape(1)


def atleast_2d(x):
    x = asarray(x)
    return x if x.ndim > 1 else x.reshape(1, -1)


def array_equal(a, b):
    a, b = asarray(a), asarray(b)
    return a.shape == b.shape and _all(map(operator.eq, a._flat(), b._flat()))


def where(mask, a, b):
    mask = asarray(mask)
    a, b = asarray(a), asarray(b)
    d = a.dtype if b.ndim == 0 and a.dtype.kind == "f" else b.dtype if a.ndim == 0 and b.dtype.kind == "f" else result_type(a.dtype, b.dtype)
    x, y = broadcast_to(a, mask.shape)._flat(), broadcast_to(b, mask.shape)._flat()
    return ndarray(d._cast(p if m else q for m, p, q in zip(mask._v, x, y)), mask.shape, d)


def flatnonzero(x):
    return ndarray((v := _store("q", (i for i, t in enumerate(asarray(x)._v) if t))), (len(v),), _I64)


def concatenate(parts, axis=0):
    parts = [asarray(p) for p in parts]
    if axis % parts[0].ndim:
        return concatenate([p.swapaxes(0, axis) for p in parts]).swapaxes(0, axis)
    if len({p.shape[1:] for p in parts}) > 1:
        raise ValueError("all arrays must have the same shape except along the axis that joins them")
    d = result_type(*(p.dtype for p in parts))
    out = d._cast([])
    for p in parts:
        out.extend(p.astype(d, copy=False)._v)
    return ndarray(out, (_sum(p.shape[0] for p in parts), *parts[0].shape[1:]), d)


def vstack(parts):
    return concatenate([atleast_2d(p) for p in parts])


def stack(parts, axis=0):
    parts = [asarray(p) for p in parts]
    if len({p.shape for p in parts}) > 1:
        raise ValueError("all arrays must have the same shape")
    axis %= parts[0].ndim + 1
    return concatenate([p.reshape(*p.shape[:axis], 1, *p.shape[axis:]) for p in parts], axis=axis)


def column_stack(parts):
    return concatenate([p.reshape(-1, 1) if p.ndim == 1 else p for p in map(asarray, parts)], axis=1)


def append(x, more):
    return concatenate([ravel(x), ravel(more)])


def split(x, ends, axis=0):
    n = x.shape[axis]
    if isinstance(ends, int):
        ends = [n // ends * (i + 1) for i in range(ends - 1)]
    bounds = [0, *(int(e) for e in ends), n]
    return [x[(slice(None),) * axis + (slice(a, b),)] for a, b in zip(bounds, bounds[1:])]


def array_split(x, count):
    small, more = divmod(len(x), count)
    ends = list(itertools.accumulate([small + 1] * more + [small] * (count - more)))
    return split(x, ends[:-1])


def pad(x, widths):
    """Zeros around a table."""
    (top, bottom), (left, right) = widths
    out = zeros((x.shape[0] + top + bottom, x.shape[1] + left + right), x.dtype)
    out[top : top + x.shape[0], left : left + x.shape[1]] = x
    return out


def cumsum(x, dtype=None):
    return asarray(x).cumsum(dtype=dtype)


def diff(x):
    return x[1:] - x[:-1]


def unique(x, return_inverse=False):
    x = asarray(x)
    values = x._flat()
    if x.dtype.kind == "f" and _has_nan(values):
        found = [*sorted({v for v in values if v == v}), nan]
    else:
        found = sorted(set(values))
    out = _typed(found, (len(found),), x.dtype)
    if not return_inverse:
        return out
    codes = {v: i for i, v in enumerate(found)}
    if x.dtype.kind != "f" or found and found[-1] == found[-1]:  # no NaN
        return out, ndarray(_store("q", map(codes.__getitem__, values)), x.shape, _I64)
    return out, ndarray(_store("q", (codes[v] if v == v else len(found) - 1 for v in values)), x.shape, _I64)


def searchsorted(sorted_values, x):
    import bisect

    known, x = sorted_values._flat(), asarray(x)
    return ndarray(_store("q", map(bisect.bisect_left, itertools.repeat(known), x._flat())), x.shape, _I64)


def unravel_index(i, shape):
    out = []
    for n in reversed(shape):
        i, r = divmod(i, n)
        out.append(r)
    return tuple(reversed(out))


def isnan(x):
    if not isinstance(x, ndarray):
        return x != x
    return x != x


def nan_to_num(x):
    limit = finfo(x.dtype).max
    return ndarray(x.dtype._cast(0.0 if v != v else _max(-limit, _min(limit, v)) for v in x._v), x.shape, x.dtype)


def floor(x):
    x = asarray(x)
    d = x._float()
    if x.dtype.kind == "f" and _all(map(float.is_integer, x._v)):
        return x.copy()
    return ndarray(d._cast(v if v != v or v in (inf, -inf) else math.floor(v) for v in x._v), x.shape, d)


def isfinite(x):
    x = asarray(x)
    return ndarray(_BOOL._cast(map(math.isfinite, x._v)), x.shape, _BOOL)


def _summary(name):
    def function(x, axis=None):
        return getattr(asarray(x), name)(axis=axis)

    function.__name__ = name
    return function


sum, mean, std, argmax, min, max, any, all = map(_summary, ("sum", "mean", "std", "argmax", "min", "max", "any", "all"))


def abs(x):
    return builtins.abs(asarray(x))


@contextlib.contextmanager
def errstate(**_):
    yield


class finfo:
    """The limits of a type of floating-point numbers."""

    def __init__(self, t):
        self.eps, self.max, self.tiny = (2.0**-23, (2 - 2.0**-23) * 2.0**127, 2.0**-126) if dtype(t).itemsize == 4 else (2.0**-52, (2 - 2.0**-52) * 2.0**1023, 2.0**-1022)


# ---- random numbers ----


class RandomState:
    """numpy's old generator: the Mersenne Twister, which Python has too, with numpy's way from a seed to its state. The numbers are the same."""

    def __init__(self, seed=None):
        self._r = _python_random.Random()
        if seed is None:
            seed = int.from_bytes(os.urandom(4), "little")
        seed = operator.index(seed)
        if not 0 <= seed < 1 << 32:
            raise ValueError("Seed must be between 0 and 2**32 - 1")
        state = [seed]
        for i in range(1, 624):
            state.append(1812433253 * (state[-1] ^ state[-1] >> 30) + i & 0xFFFFFFFF)
        self._r.setstate((3, (*state, 624), None))

    def _below(self, top):
        """A number from 0 to `top`, both included."""
        if top == 0:
            return 0
        mask, bits = (1 << top.bit_length()) - 1, 32 if top < 1 << 32 else 64
        while True:
            v = self._r.getrandbits(32)
            if bits == 64:
                v = v << 32 | self._r.getrandbits(32)
            if v & mask <= top:
                return v & mask

    def randint(self, low, high=None):
        low, high = (0, low) if high is None else (low, high)
        return low + self._below(high - low - 1)

    def shuffle(self, x):
        v = x._v
        for i in range(len(v) - 1, 0, -1):
            j = self._below(i)
            v[i], v[j] = v[j], v[i]

    def permutation(self, n):
        out = arange(n) if isinstance(n, int) else n.copy()
        self.shuffle(out)
        return out


class random:
    RandomState = RandomState

    class mtrand:
        _rand = RandomState()
