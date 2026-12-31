"""Which library multiplies and factorizes matrices for the linear models: SciPy's own (OpenBLAS or Intel's MKL, whatever SciPy was built with), an installed MKL, or our kernels."""

from __future__ import annotations

import contextlib
import ctypes
import functools
import glob
import os
import re
import sys
import threading
from collections.abc import Iterator
from contextvars import ContextVar

from . import _threads
from ._np import np

BACKENDS = ("auto", "builtin", "mkl")
VARIABLE = __name__.partition(".")[0].upper() + "_BACKEND"

# The functions in the order in which Blood takes their addresses, with their arguments: c for char, i for a 32-bit int, d for double, all by address.
FUNCTIONS = {"dsyrk": "cciiddiddi", "dgemm": "cciiiddididdi", "dgemv": "ciiddididdi", "dpotrf": "cidii", "dsyevd": "ccididdiiii", "dgesdd": "ciididdididiii"}


class Library:
    """Addresses of the six functions and the means to set the number of threads. Without addresses: our own kernels."""

    def __init__(self, addresses=(), controllers=(), name="builtin", version=None, path=None, reason=None):
        self._addresses = np.array(addresses, dtype=np.uint64)
        self.table = (self._addresses.ctypes.data if addresses else None, len(addresses))
        self.controllers, self.name, self.version, self.path, self.reason = controllers, name, version, path, reason


OURS = Library(reason="chosen")


def _signature(text: str) -> str:
    """The arguments of a C function as one letter each, `?` for any other type."""
    kinds = {"char *": "c", "int *": "i", "double *": "d"}
    text = re.sub(r"__pyx_t_\w+cython_(blas|lapack)_d\b", "double", text)
    found = re.fullmatch(r"void \((.*)\)", text)
    return "".join(kinds.get(a.strip(), "?") for a in found.group(1).split(",")) if found else "?"


def _addresses(modules) -> list[int]:
    """The functions in SciPy's public C interface, which is made for other packages to call. Raises ValueError if one is not what we expect."""
    name_of = ctypes.PYFUNCTYPE(ctypes.c_char_p, ctypes.py_object)(("PyCapsule_GetName", ctypes.pythonapi))
    pointer = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(("PyCapsule_GetPointer", ctypes.pythonapi))
    out = []
    for name, arguments in FUNCTIONS.items():
        capsule = next((m.__pyx_capi__[name] for m in modules if name in m.__pyx_capi__), None)
        if capsule is None:
            raise ValueError(f"SciPy has no {name}")
        text = name_of(capsule)
        if _signature(text.decode()) != arguments:
            raise ValueError(f"SciPy's {name} has another signature: {text.decode()}")
        out.append(pointer(capsule, text))
    return out


class _Place(ctypes.Structure):
    _fields_ = [("file", ctypes.c_char_p), ("base", ctypes.c_void_p), ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]


def _file_behind(path: str) -> str | None:
    """The library in which the functions of an extension module end up."""
    if not hasattr(os, "RTLD_NOW"):
        return None
    module = ctypes.CDLL(path)
    for symbol in ("scipy_dsyrk_", "dsyrk_", "dsyrk"):
        if hasattr(module, symbol):
            return _path_of(getattr(module, symbol))
    return None


def _path_of(function) -> str | None:
    """The file that a loaded function is in."""
    place, find = _Place(), ctypes.CDLL(None).dladdr
    find.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Place)]
    return os.path.realpath(os.fsdecode(place.file)) if find(ctypes.cast(function, ctypes.c_void_p), place) and place.file else None


class _Threads:
    """Reads and sets the number of threads of OpenBLAS or MKL, through the functions that they have for it."""

    def __init__(self, path: str):
        self.filepath, library = path, ctypes.CDLL(path)
        for name, prefixes, suffixes, (get, put, about) in (
            ("openblas", ("", "scipy_"), ("", "64_", "_64"), ("openblas_get_num_threads", "openblas_set_num_threads", "openblas_get_config")),
            ("mkl", ("",), ("",), ("MKL_Get_Max_Threads", "MKL_Set_Num_Threads", None)),
        ):
            for a, z in ((a, z) for a in prefixes for z in suffixes if hasattr(library, f"{a}{get}{z}")):
                self.internal_api, self._get, self._set = name, getattr(library, f"{a}{get}{z}"), getattr(library, f"{a}{put}{z}")
                self.version = _version_of_openblas(getattr(library, f"{a}{about}{z}", None)) if about else _version_of_mkl(library)
                return
        raise ValueError(f"{path} is neither OpenBLAS nor MKL")

    def get_num_threads(self) -> int:
        return self._get()

    def set_num_threads(self, n: int) -> None:
        self._set(ctypes.c_int(n))


def _version_of_openblas(config) -> str | None:
    if config is None:
        return None
    config.restype = ctypes.c_char_p
    found = re.search(rb"OpenBLAS ([\w.]+)", config() or b"")
    return found.group(1).decode() if found else None


def _version_of_mkl(library) -> str | None:
    text = ctypes.create_string_buffer(200)
    library.mkl_get_version_string(text, len(text))
    found = re.search(rb"Version ([\w.]+)", text.value)
    return found.group(1).decode() if found else None


def _controllers(path: str | None) -> list:
    """What sets the threads of the library in a file: our own way, or for other libraries threadpoolctl's if it is there."""
    try:
        return [_Threads(path)] if path else []
    except (OSError, ValueError, AttributeError):
        pass
    try:
        from threadpoolctl import ThreadpoolController
    except ImportError:
        return []
    return [c for c in ThreadpoolController().lib_controllers if c.user_api == "blas" and os.path.realpath(c.filepath) == path]


@functools.cache
def _scipy() -> Library:
    try:
        from scipy.linalg import cython_blas, cython_lapack

        addresses = _addresses((cython_blas, cython_lapack))
    except (ImportError, AttributeError, ValueError) as e:
        return Library(reason=str(e))
    path = _file_behind(cython_blas.__file__)
    found = _controllers(path)
    if not found:
        # Also slow reference versions of BLAS come here.
        return Library(reason=f"we do not know how to set the threads of SciPy's library ({path or 'not found'})", path=path)
    return Library(addresses, found, found[0].internal_api, found[0].version, path)


@functools.cache
def _mkl() -> Library:
    if "ILP64" in os.environ.get("MKL_INTERFACE_LAYER", ""):
        raise ImportError('backend="mkl" needs MKL with 32-bit integers, but MKL_INTERFACE_LAYER asks for 64 bits')
    places = [os.path.join(p, d) for p in dict.fromkeys((sys.prefix, sys.base_prefix)) for d in ("lib", os.path.join("Library", "bin"))]
    files = [f for p in places for n in ("libmkl_rt.so*", "mkl_rt*.dll") for f in sorted(glob.glob(os.path.join(p, n)), reverse=True)]
    for file in [*files, "libmkl_rt.so.3", "libmkl_rt.so.2", "libmkl_rt.so"]:
        try:
            library = ctypes.CDLL(file)
            addresses = [ctypes.cast(getattr(library, f"{n}_"), ctypes.c_void_p).value for n in FUNCTIONS]
        except (OSError, AttributeError):
            continue
        found = _Threads(file)
        return Library(addresses, [found], "mkl", found.version, _path_of(library.MKL_Set_Num_Threads))
    raise ImportError('backend="mkl" needs Intel\'s library: `pip install mkl`, or a SciPy that was built with it and backend="auto"')


def _check(backend: str) -> str:
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {', '.join(map(repr, BACKENDS))}, got {backend!r}")
    if backend == "mkl":
        _mkl()  # a missing library is an error here and not in the next fit
    return backend


_everywhere: str | None = None
_here: ContextVar[str | None] = ContextVar("backend", default=None)


def _chosen() -> str:
    return _here.get() or _everywhere or os.environ.get(VARIABLE) or "auto"


def current() -> Library:
    backend = _chosen()
    if backend == "builtin":
        return OURS
    return _scipy() if _check(backend) == "auto" else _mkl()


# ---- threads ----

_lock = threading.Lock()
_users = 0
_before: list = []


@contextlib.contextmanager
def limited(library: Library, threads: int) -> Iterator[None]:
    """Gives the library the threads of one call. The number belongs to the whole process, so the last of several calls at the same time brings the old one back."""
    global _users
    if not library.controllers:
        yield
        return
    with _lock:
        if _users == 0:
            _before[:] = [(c, c.get_num_threads()) for c in library.controllers]
        _users += 1
        for c in library.controllers:
            c.set_num_threads(threads)
    try:
        yield
    finally:
        with _lock:
            _users -= 1
            if _users == 0:
                for c, n in _before:
                    c.set_num_threads(n)


def _after_fork():
    # Calls of other threads do not go on in the new process.
    global _lock, _users
    _lock = threading.Lock()
    if _users:
        for c, n in _before:
            c.set_num_threads(n)
    _users = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


# ---- for the user ----


def set_config(*, backend: str | None = None) -> None:
    """Sets options for the whole program. `backend` says who multiplies and factorizes matrices for the linear models:

    - "auto": the BLAS and LAPACK library that SciPy uses, which is OpenBLAS or Intel's MKL; "builtin" if there is none that we can use. The last digits can depend on the number of threads.
    - "builtin": our own kernels. Results are the same with any number of threads.
    - "mkl": Intel's MKL, also if SciPy uses something else. It must be installed.
    """
    global _everywhere
    if backend is not None:
        _everywhere = _check(backend)


def get_config() -> dict[str, str]:
    """The options that hold here."""
    return {"backend": _chosen()}


@contextlib.contextmanager
def config_context(*, backend: str | None = None) -> Iterator[None]:
    """`set_config` for the length of a `with` block, and only for the thread that runs it."""
    token = _here.set(_here.get() if backend is None else _check(backend))
    try:
        yield
    finally:
        _here.reset(token)


def backend_info() -> dict[str, object]:
    """What the next fit would use: the option, the library with version and file, the number of threads, and for "builtin" the reason."""
    library = current()
    return {"backend": _chosen(), "library": library.name, "version": library.version, "threads": _threads.usual(), "path": library.path, "reason": library.reason}


def show_backend() -> None:
    """Prints `backend_info`."""
    for k, v in backend_info().items():
        if v is not None:
            print(f"{k + ':':9} {v}")
