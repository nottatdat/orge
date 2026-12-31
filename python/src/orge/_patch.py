"""Puts our estimators in the place of scikit-learn's, for programs whose imports you do not want to change. Only when asked for."""

from __future__ import annotations

import ast
import contextlib
import importlib
import inspect
import sys
from collections.abc import Iterable, Iterator
from types import ModuleType

from ._sk import OWN

PACKAGE = __name__.partition(".")[0]
MODULES = ("linear_model", "tree", "ensemble")

_pairs: dict[str, tuple[object, object]] = {}  # name: scikit-learn's, ours; for the names that are replaced now
_own: set[tuple[str, str]] = set()  # places that had ours before, because the program imported them itself
_changed: set[tuple[str, str]] = set()  # places that a patch has changed


def _all_pairs() -> dict[str, tuple[object, object]]:
    if OWN:
        raise ImportError("scikit-learn is not installed, so there is nothing to patch: import the estimators from orge")
    out = {}
    for m in MODULES:
        ours, theirs = importlib.import_module(f"{PACKAGE}.{m}"), importlib.import_module(f"sklearn.{m}")
        for name in ours.__all__:
            old = _pairs[name][0] if name in _pairs else getattr(theirs, name, None)
            if old is not None and old is not getattr(ours, name):
                out[name] = (old, getattr(ours, name))
    return out


def _places() -> Iterator[tuple[str, dict]]:
    """The namespaces to change: scikit-learn's three public modules and everything outside of scikit-learn. What its private modules import from each other stays."""
    for key, module in list(sys.modules.items()):
        root, _, rest = key.partition(".")
        if isinstance(module, ModuleType) and root != PACKAGE and (root != "sklearn" or rest in MODULES):
            yield key, vars(module)


def _replace(changes: dict[int, object], skip) -> None:
    for key, names in _places():
        for name, value in list(names.items()):
            if id(value) in changes and not skip(key, name):
                names[name] = changes[id(value)]
                _changed.add((key, name))


def patch_sklearn(names: Iterable[str] | None = None) -> None:
    """Replaces scikit-learn's classes and functions, or those in `names`, by ours: in `sklearn.linear_model`, `sklearn.tree` and `sklearn.ensemble`, and in all modules
    that have already imported them. Existing objects stay what they are, and so do names inside functions, classes and containers."""
    pairs = _all_pairs()
    if names is not None:
        names = [names] if isinstance(names, str) else list(names)
        unknown = [n for n in names if n not in pairs]
        if unknown:
            raise ValueError(f"{PACKAGE} has no {', '.join(unknown)}")
        pairs = {n: pairs[n] for n in names}
    new = {n: p for n, p in pairs.items() if n not in _pairs}
    ours = {id(p[1]) for p in new.values()}
    _own.update((key, name) for key, space in _places() for name, value in space.items() if id(value) in ours)
    _pairs.update(new)
    _replace({id(old): own for old, own in new.values()}, lambda key, name: False)


def unpatch_sklearn() -> None:
    """Undoes `patch_sklearn`, also in modules that were imported since. Places that had our classes before keep them."""
    asked = {}

    def skip(key, name):
        if (key, name) in _changed or (key, name) in _own:
            return (key, name) in _own
        if key not in asked:
            asked[key] = _imported_by_name(sys.modules[key])
        return name in asked[key] or "*" in asked[key]

    _replace({id(own): old for old, own in _pairs.values()}, skip)
    _pairs.clear()
    _own.clear()
    _changed.clear()


def _imported_by_name(module: ModuleType) -> set[str]:
    """The names that a module's source imports from this package."""
    try:
        tree = ast.parse(inspect.getsource(module))
    except (OSError, TypeError, SyntaxError):
        return set()
    found = (n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0 and (n.module or "").partition(".")[0] == PACKAGE)
    return {a.asname or a.name for n in found for a in n.names}


@contextlib.contextmanager
def patched(names: Iterable[str] | None = None) -> Iterator[None]:
    """`patch_sklearn` for the length of a `with` block. Inside another patch it ends with the state before."""
    before = list(_pairs)
    patch_sklearn(names)
    try:
        yield
    finally:
        unpatch_sklearn()
        if before:
            patch_sklearn(before)
