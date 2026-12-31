"""The quick ways into the package give what the general ones give."""

import math

import numpy as np
import pytest

from orge import _table
from orge._own import arrays


def test_conversions_are_those_of_numpy():
    r = np.random.RandomState(0)
    hard = [0.0, -0.0, math.inf, -math.inf, math.nan, 1e300, -1e39, 1e-46, 3.4028235677973366e38, 16777217.0, 1 + 2**-24, 1 + 3 * 2**-24]
    whole = [0, -1, 2**24 + 1, 2**53 + 1, 2**60 + 2**36 + 1, -(2**63), 2**63 - 1]
    for n in (12, 63, 64, 65, 1000):
        for x in (np.resize(hard, n), r.randn(n), np.resize(whole, n), r.randint(-9, 9, n).astype(np.int32), r.rand(n) < 0.5, np.resize(hard[:5] + [1.5], n).astype(np.float32)):
            own = arrays.asarray(memoryview(x))
            for t in (np.float32, np.float64):
                with np.errstate(over="ignore"):
                    want = x.astype(t)
                if n < 64 and x.dtype == np.int64:
                    continue  # Python rounds whole numbers beyond 2**53 twice.
                assert np.asarray(own.astype(t.__name__).data).tobytes() == want.tobytes(), (n, x.dtype, t)
            if x.dtype.kind == "f":
                assert arrays.not_finite(own) == (np.isnan(x).any(), np.isinf(x).any())


def test_buffers_of_any_layout():
    x = np.arange(600.0).reshape(20, 30)
    frozen = x.copy()
    frozen.flags.writeable = False
    for v in (x, frozen, x.T, x[::2, 1::3], x[::-1], np.asfortranarray(x), x[:0], x[:, :0]):
        own = arrays.asarray(memoryview(v))
        assert own.shape == v.shape and own.tolist() == v.tolist()
    kept = arrays.asarray(memoryview(x))
    x[:] = 0
    assert kept.tolist()[1][0] == 30.0  # A copy, so nothing depends on the caller's memory.
    with pytest.raises(TypeError, match="format"):
        arrays.asarray(memoryview(x.astype(">f8")))


@pytest.mark.parametrize("x", [[1, 2.5], [[1, 2], [3, 4]], [(1.0, 2), [3, True]], [[True, False]], [[]], [], [[1, None]], ["a", 1], [[["a"], ["b"]]], [[1, "2"]], 3.5])
def test_lists(x):
    own, theirs = arrays.asarray(x), np.asarray(x)
    assert own.shape == theirs.shape and own.dtype.kind == theirs.dtype.kind and own.tolist() == theirs.tolist()


@pytest.mark.parametrize("x", [[[1, 2], [3]], [[1, 2], 3], [1, [2, 3]], [[1, [2]], [3, 4]], [[[1], [2]], [[1], 2]]])
def test_uneven_lists(x):
    for module in (arrays, np):
        with pytest.raises(ValueError, match="setting an array element with a sequence"):
            module.asarray(x)


def test_lookups():
    r = np.random.RandomState(1)
    x, known = r.randint(0, 9, 500), np.arange(1, 8)
    a, b = arrays.asarray(memoryview(x)), arrays.asarray(memoryview(known))
    assert arrays.searchsorted(b, a).tolist() == np.searchsorted(known, x).tolist()
    assert a.clip(0, 9).tolist() == x.tolist() and a.clip(2, 5).tolist() == x.clip(2, 5).tolist()
    assert b[a.clip(0, 6)].tolist() == known[x.clip(0, 6)].tolist() and b[arrays.asarray([-1, 2])].tolist() == [7, 3]
    with pytest.raises(IndexError):
        b[a]
    for v in (x, x / 2, np.where(x == 3, np.nan, x)):
        (u, i), (nu, ni) = arrays.unique(arrays.asarray(memoryview(v)), return_inverse=True), np.unique(v, return_inverse=True)
        assert np.array_equal(u.tolist(), nu, equal_nan=True) and i.tolist() == ni.tolist()


def general(x):
    """Texts and missing values one by one."""
    seen = {}
    codes = [math.nan if v is None or v != v or v == "" else seen.setdefault(str(v), len(seen)) for v in x]
    return codes, list(seen)


def check(column, values):
    codes, kind, found = _table._column(column, False)
    want, names = general(values)
    assert kind == "c" and found == names and np.array_equal(codes, np.array(want, np.float32), equal_nan=True)


@pytest.mark.parametrize("n", [5, 3000])
def test_texts(n):
    r = np.random.RandomState(2)
    x = [["b", "a", "", None, "ü", "3"][i] for i in r.randint(0, 6, n)]
    check(np.array(x, object), x)
    pd = pytest.importorskip("pandas")
    check(pd.Series(x, dtype=object), x)
    check(pd.Series([math.nan if v is None else v for v in x], dtype=object), x)
    pl = pytest.importorskip("polars")
    check(pl.Series(x), x)
    check(pl.Series(x).cast(pl.Categorical), x)
    check(pl.Series([None] * n + ["z"], dtype=pl.String), [None] * n + ["z"])


def test_mixed_objects_stay_as_they_were():
    pd = pytest.importorskip("pandas")
    for x in (["a", 1, 1.0, b"c", None], ["a", True, 2.5]):
        got = _table._column(pd.Series(x, dtype=object), False)
        assert got[2] == [str(_table.label(v)) for v in dict.fromkeys(map(_table.label, x)) if v != "None"]
    assert _table._column(pd.Series([1, None, 2.5], dtype=object), False)[1] == "float"


@pytest.mark.parametrize("library", ["pandas", "polars"])
@pytest.mark.parametrize("rows", [0, 1, 40, 2000])
@pytest.mark.parametrize("type_", ["float64", "float32", "int64", "int8", "bool"])
def test_tables_of_one_type(library, rows, type_, monkeypatch):
    module = pytest.importorskip(library)
    r = np.random.RandomState(3)
    data = {k: (r.randn(rows) * 9).astype(type_) for k in "abc"}
    if type_ == "float64" and rows:
        data["b"][0] = math.nan
    table = module.DataFrame(data)
    before = table.to_numpy().copy()
    for missing in (math.nan, 1):
        quick = _table.read(table, missing)
        with monkeypatch.context() as m:
            m.setattr(_table, "_one_type", lambda data: None)
            slow = _table.read(table, missing)
        assert quick.values.dtype == np.float32 and quick.values.flags.c_contiguous
        assert np.array_equal(quick.values, slow.values, equal_nan=True) and (quick.names, quick.types, quick.labels) == (slow.names, slow.types, slow.labels)
    assert np.array_equal(table.to_numpy(), before, equal_nan=type_[0] == "f")


def test_polars_with_nulls():
    pl = pytest.importorskip("polars")
    table = pl.DataFrame({"a": [1, None, 3], "b": [4, 5, None]})
    assert np.array_equal(_table.read(table).values, [[1, 4], [math.nan, 5], [3, math.nan]], equal_nan=True)
