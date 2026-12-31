"""The choice of the library that multiplies matrices."""
import ctypes
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
import textwrap
import threading

import numpy as np
import pytest
from estimators import OURS, data, make
from joblib import Parallel, delayed

import orge
import orge.linear_model as L
from orge import _backend

BACKENDS = ["builtin", "auto"]
try:
    _backend._mkl()
    BACKENDS.append("mkl")
except ImportError:
    pass

X = np.random.RandomState(0).randn(3000, 120)
y = X @ np.arange(120) + np.random.RandomState(1).randn(3000)


def threads():
    return [c.get_num_threads() for c in _backend._scipy().controllers]


def test_scipy_is_found():
    info = orge.backend_info()
    assert info["library"] in ("openblas", "mkl", "blis") and info["version"] and os.path.exists(info["path"]) and info["reason"] is None and info["threads"] >= 1


def test_show(capsys):
    orge.show_backend()
    assert "openblas" in capsys.readouterr().out or orge.backend_info()["library"] != "openblas"
    with orge.config_context(backend="builtin"):
        orge.show_backend()
    assert "builtin" in capsys.readouterr().out


def test_where_the_choice_holds():
    assert orge.get_config() == {"backend": "auto"}
    seen = []
    with orge.config_context(backend="builtin"):
        assert _backend.current().name == "builtin"
        t = threading.Thread(target=lambda: seen.append(orge.get_config()["backend"]))
        t.start()
        t.join()
        with orge.config_context(backend="auto"):
            assert orge.get_config() == {"backend": "auto"}
    assert seen == ["auto"] and orge.get_config() == {"backend": "auto"}
    orge.set_config(backend="builtin")
    assert orge.get_config() == {"backend": "builtin"}
    orge.set_config()
    assert orge.get_config() == {"backend": "builtin"}
    orge.set_config(backend="auto")
    for f in (orge.set_config, lambda backend: orge.config_context(backend=backend).__enter__()):
        with pytest.raises(ValueError, match="'auto', 'builtin', 'mkl'"):
            f(backend="cuda")


def run(code, **env):
    return subprocess.run([sys.executable, "-W", "ignore", "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=60, env={**os.environ, **env})


def test_environment_variable():
    code = "import orge as o; print(o.get_config()['backend'], o.backend_info()['library'])"
    assert run(code, ORGE_BACKEND="builtin").stdout == "builtin builtin\n"
    assert "ValueError: backend must be one of" in run(code, ORGE_BACKEND="fast").stderr


@pytest.mark.parametrize("name", [n for n in OURS if OURS[n].__module__.split(".")[1] == "linear_model"])
def test_all_models(name):
    a, b = data(name, rows=600)
    a = np.hstack([a, np.random.RandomState(0).rand(600, 116)])  # large enough for the library to be asked
    out = []
    for backend in BACKENDS:
        with orge.config_context(backend=backend):
            m = make(OURS[name]).fit(a, b)
            out.append((m, m.predict(a)))
    for _, p in out[1:]:
        assert np.mean(p == out[0][1]) > 0.99 if p.dtype.kind == "i" else np.allclose(p, out[0][1], rtol=1e-3, atol=1e-3 * np.ptp(p))


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_library_is_called(backend, monkeypatch):
    """With the address of a function of our own in the table, a fit must reach it."""
    calls = []
    with orge.config_context(backend=backend):
        library = _backend.current()
        if library.name == "builtin":
            assert library.table == (None, 0)
            return
        kind = ctypes.CFUNCTYPE(None, *[ctypes.c_void_p] * 10)
        real = kind(int(library._addresses[0]))

        @kind
        def syrk(*a):
            calls.append(1)
            real(*a)

        fake = _backend.Library([ctypes.cast(syrk, ctypes.c_void_p).value, *map(int, library._addresses[1:])], library.controllers, "fake")
        want = L.Ridge().fit(X, y).coef_
        monkeypatch.setattr(_backend, "current", lambda: fake)
        got = L.Ridge().fit(X, y).coef_
    assert calls and np.allclose(got, want, rtol=1e-12)


def test_builtin_does_not_depend_on_threads(monkeypatch):
    from orge import _threads

    out = []
    with orge.config_context(backend="builtin"):
        for n in (1, 2, 5):
            monkeypatch.setattr(_threads, "usual", lambda n=n: n)
            out.append([L.Ridge().fit(X, y).coef_, L.LinearRegression().fit(X, y).coef_, L.BayesianRidge().fit(X, y).coef_])
    assert all(np.array_equal(a, b) for o in out[1:] for a, b in zip(out[0], o))


def test_threads_are_set_and_restored(monkeypatch):
    before = threads()
    library = _backend._scipy()
    (c,) = library.controllers
    with _backend.limited(library, 2):
        assert c.get_num_threads() == 2
        with _backend.limited(library, 1):
            assert c.get_num_threads() == 1
    assert threads() == before
    with pytest.raises(ValueError):
        L.Ridge(alpha=-1).fit(X, y)
    L.Ridge().fit(X, y).predict(X)
    assert threads() == before
    # Calls that overlap in several threads
    jobs = [threading.Thread(target=lambda: [L.Ridge().fit(X, y) for _ in range(20)]) for _ in range(4)]
    for t in jobs:
        t.start()
    for t in jobs:
        t.join()
    assert threads() == before


def test_pickles_move_between_backends():
    out = {}
    for backend in BACKENDS:
        with orge.config_context(backend=backend):
            out[backend] = pickle.dumps(L.Ridge().fit(X, y))
    for text in out.values():
        for backend in BACKENDS:
            with orge.config_context(backend=backend):
                m = pickle.loads(text)
                assert np.allclose(m.predict(X), out_predict(out["builtin"]), rtol=1e-9, atol=1e-9)
                assert np.allclose(m.fit(X, y).coef_, pickle.loads(out["builtin"]).coef_, rtol=1e-9)


def out_predict(text):
    with orge.config_context(backend="builtin"):
        return pickle.loads(text).predict(X)


def fit(_):
    m = L.LinearRegression().fit(X, y)
    return m.coef_, m.predict(X), orge.backend_info()["library"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("how", ["loky", "threading", "multiprocessing"])
def test_joblib(how, backend, monkeypatch):
    monkeypatch.setenv(_backend.VARIABLE, backend)
    if how == "loky":
        from joblib.externals.loky import get_reusable_executor

        get_reusable_executor().shutdown(wait=True)  # the workers read the variable when they start
    want = fit(0)
    for coef, predicted, name in Parallel(2, backend=how)(delayed(fit)(i) for i in range(4)):
        assert np.allclose(coef, want[0], rtol=1e-9) and np.allclose(predicted, want[1], rtol=1e-9, atol=1e-9)
        # From Python 3.14 on, a server that keeps the variables of its start makes the processes of `multiprocessing`.
        assert name == want[2] or how == "multiprocessing" and mp.get_start_method() != "fork"


@pytest.mark.parametrize("backend", BACKENDS)
def test_fork(backend):
    out = run("""
        import multiprocessing as mp, numpy as np, orge.linear_model as L
        X = np.random.RandomState(0).randn(5000, 100); y = X @ np.arange(100.0)
        def f(_=0): return L.LinearRegression().fit(X, y).predict(X)
        want = f()
        with mp.get_context("fork").Pool(2) as pool:
            print(all(np.allclose(want, p, atol=1e-6) for p in pool.map_async(f, range(6)).get(40)))
    """, ORGE_BACKEND=backend, OMP_NUM_THREADS="3")
    assert out.stdout == "True\n", out.stderr


def test_fork_during_a_fit():
    # Not with OpenBLAS: a fork while another thread is inside it can hang, with numpy alone too.
    out = run("""
        import os, signal, threading, numpy as np, orge.linear_model as L
        from orge import _backend
        X = np.random.RandomState(0).randn(20000, 100); y = X[:, 0]
        before = [c.get_num_threads() for c in _backend.current().controllers]
        stop = False
        def loop():
            while not stop: L.Ridge().fit(X, y)
        t = threading.Thread(target=loop); t.start()
        bad = 0
        for i in range(10):
            pid = os.fork()
            if pid == 0:
                signal.alarm(20)
                L.Ridge().fit(X[:3000], y[:3000])
                os._exit(before != [c.get_num_threads() for c in _backend.current().controllers])
            bad += os.waitpid(pid, 0)[1] != 0
        stop = True; t.join()
        print("bad", bad)
    """, OMP_NUM_THREADS="2", ORGE_BACKEND="builtin")
    assert out.stdout == "bad 0\n", out.stdout + out.stderr


# ---- a SciPy that we do not know ----


class Module:
    def __init__(self, **capsules):
        from scipy.linalg import cython_blas, cython_lapack

        self.__pyx_capi__ = {**cython_blas.__pyx_capi__, **cython_lapack.__pyx_capi__, **capsules}


def capsule(signature, _kept=[]):
    new = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p)(("PyCapsule_New", ctypes.pythonapi))
    _kept.append(ctypes.create_string_buffer(signature))
    return new(1, ctypes.cast(_kept[-1], ctypes.c_char_p), None)


GOOD = b"void (char *, char *, int *, int *, double *, double *, int *, double *, double *, int *)"


@pytest.mark.parametrize("text", [GOOD.replace(b"int *", b"long *"), GOOD.replace(b"double", b"float"), GOOD.replace(b"int *", b"__pyx_t_5scipy_6linalg_11cython_blas_blas_int *"), GOOD.replace(b", int *)", b")"), b"int (void)"])
def test_another_signature(text, monkeypatch):
    with pytest.raises(ValueError, match="dsyrk has another signature"):
        _backend._addresses([Module(dsyrk=capsule(text))])
    import scipy.linalg

    monkeypatch.setattr(scipy.linalg, "cython_blas", Module(dsyrk=capsule(text)))
    _backend._scipy.cache_clear()
    try:
        info = orge.backend_info()
        assert info["library"] == "builtin" and "another signature" in info["reason"]
        assert np.isfinite(L.Ridge().fit(X, y).coef_).all()
    finally:
        _backend._scipy.cache_clear()


def test_missing_functions():
    assert _backend._addresses([Module(dsyrk=capsule(GOOD))])[0] == 1
    m = Module()
    del m.__pyx_capi__["dgesdd"]
    with pytest.raises(ValueError, match="no dgesdd"):
        _backend._addresses([m])


def test_our_way_to_the_threads_is_that_of_threadpoolctl():
    threadpoolctl = pytest.importorskip("threadpoolctl")
    for own in _backend._scipy().controllers:
        theirs = next(c for c in threadpoolctl.ThreadpoolController().lib_controllers if c.filepath and os.path.realpath(c.filepath) == own.filepath)
        assert (own.internal_api, own.version) == (theirs.internal_api, theirs.version)
        before = own.get_num_threads()
        try:
            for n in (1, 2, 3):
                own.set_num_threads(n)
                assert own.get_num_threads() == theirs.get_num_threads() == n
        finally:
            own.set_num_threads(before)


def test_a_library_that_we_do_not_know(monkeypatch):
    monkeypatch.setattr(_backend, "_controllers", lambda path: [])
    _backend._scipy.cache_clear()
    try:
        info = orge.backend_info()
        assert info["library"] == "builtin" and "do not know" in info["reason"]
    finally:
        _backend._scipy.cache_clear()


@pytest.mark.skipif("mkl" in BACKENDS, reason="MKL is here")
def test_no_mkl():
    with pytest.raises(ImportError, match="pip install mkl"):
        orge.set_config(backend="mkl")
    assert orge.get_config() == {"backend": "auto"}


@pytest.mark.skipif("mkl" not in BACKENDS, reason="needs MKL")
def test_mkl():
    with orge.config_context(backend="mkl"):
        assert orge.backend_info()["library"] == "mkl" and "mkl" in orge.backend_info()["path"]
    assert "64 bits" in run("import orge as o; o.set_config(backend='mkl')", MKL_INTERFACE_LAYER="ILP64").stderr
