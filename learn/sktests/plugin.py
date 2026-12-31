"""A pytest plugin that puts our estimators in the place of scikit-learn's before any test module is imported, and records which tests reached Blood."""
import json
import os
import sys

import pytest

OURS = os.environ.get("SK_SIDE", "ours") == "ours"
LOG = os.environ.get("SK_LOG")

if OURS:
    import blood
    import adapter
    import sklearn.ensemble
    import sklearn.linear_model
    import sklearn.tree

    originals = adapter.load()
    # Test modules import the names from these modules. scikit-learn's private modules keep what they imported from each other,
    # so that estimators we do not replace go on working with scikit-learn's own.
    for name, module in list(sys.modules.items()):
        if name in ("sklearn.linear_model", "sklearn.tree", "sklearn.ensemble") or name.startswith(("sklearn.linear_model._", "sklearn.tree._classes", "sklearn.ensemble._")):
            for key, value in list(vars(module).items()):
                if callable(value) and getattr(value, "__hash__", None) and value in originals and (name.count(".") == 1 or value.__module__ == name):
                    setattr(module, key, originals[value])


def pytest_collection_modifyitems(config, items):
    """Of the generic checks, those of the estimators that we have. Meta-estimators that only contain one of them are out of scope."""
    if os.environ.get("SK_ONLY_CHECKS"):
        import adapter
        adapter.load()
        items[:] = [i for i in items if i.name.startswith("test_estimators[") and i.name[len("test_estimators["):].split("(")[0] in adapter.CLASSES]


def pytest_runtest_setup(item):
    if OURS:
        blood.CALLS.update(fit=0, predict=0, names=set(), params=set())


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    r = outcome.get_result()
    if LOG is None or not (r.when == "call" or r.outcome != "passed"):
        return
    row = {"id": item.nodeid.split("site-packages/")[-1], "backend": blood.BACKEND_NAME if OURS else None, "when": r.when, "outcome": "xfailed" if hasattr(r, "wasxfail") and r.outcome == "skipped" else r.outcome,
           "fits": blood.CALLS["fit"] if OURS else None, "predicts": blood.CALLS["predict"] if OURS else None, "names": sorted(blood.CALLS["names"]) if OURS else None,
           "params": sorted(blood.CALLS["params"]) if OURS else None}
    if r.outcome == "failed":
        row["error"] = str(call.excinfo.value)[:600] if call.excinfo else ""
        row["type"] = call.excinfo.type.__name__ if call.excinfo else ""
        row["where"] = f"{call.excinfo.traceback[-1].path.name}:{call.excinfo.traceback[-1].lineno + 1}" if call.excinfo else ""
    with open(LOG, "a") as f:
        f.write(json.dumps(row) + "\n")
