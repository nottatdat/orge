"""The package in `python/` as the scripts of this folder use it: which matrix library it takes, and a count of every training and prediction in Blood, with the estimator's name and the
parameters that differ from their defaults.

ORGE_BACKEND here is `builtin`, `scipy` (the default) or the path of a library such as MKL's. The package has its own words for the same things."""
import ctypes
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
# An installed package goes first, so that the same scripts can measure a wheel.
sys.path.append(str(ROOT.parent / "python" / "src"))

from orge import _learn, _threads, backend_info  # noqa: E402


def _backend(word):
    """Makes the package take the library and returns the word if that is what it uses."""
    if "/" in word:
        # The package then finds the loaded library by its name. The variable is for processes that we start.
        ctypes.CDLL(word)
        os.environ["LD_LIBRARY_PATH"] = os.path.dirname(word)
    os.environ["ORGE_BACKEND"] = {"scipy": "auto", "auto": "auto", "builtin": "builtin"}.get(word, "mkl")
    used = backend_info()
    good = os.path.realpath(used["path"]) == os.path.realpath(word) if "/" in word else (used["library"] == "builtin") == (word == "builtin")
    if not good:
        raise ImportError(f"asked for {word}, but the package uses {used}")
    return word


BACKEND_NAME = _backend(os.environ.get("ORGE_BACKEND", "scipy"))
CALLS = {"fit": 0, "predict": 0, "names": set(), "params": set()}
THREADS = _threads.usual()
Data, Model = _learn.Data, _learn.Model


def _defaults():
    """The parameters of every estimator with their defaults, from the table in Blood."""
    table = (ROOT / "src" / "registry.blood").read_text()
    return {w[0]: dict(p.split("=", 1) for p in w[1:]) for w in (line.split() for line in table.splitlines() if line.startswith("    ")) if w and all("=" in p for p in w[1:])}


DEFAULTS = _defaults()


def _note(name, params):
    CALLS["fit"] += 1
    CALLS["names"].add(name)
    CALLS["params"].update(f"{name}.{k}" for k, v in params.items() if DEFAULTS[name].get(k) != v)


def _count():
    fit, predict, ask = Model.__init__, Model.predict, _learn.ask

    def counted_fit(self, name, params, data, *a, **k):
        _note(name, params)
        fit(self, name, params, data, *a, **k)

    def counted_predict(self, *a, **k):
        CALLS["predict"] += 1
        return predict(self, *a, **k)

    def counted_ask(what, name, params, data):
        _note(name, params)
        return ask(what, name, params, data)

    Model.__init__, Model.predict, _learn.ask = counted_fit, counted_predict, counted_ask


_count()
