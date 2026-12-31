"""Audits expected.txt. A test stops at its first failed check, which hides those after it. This pytest plugin compiles the listed tests again so that a failed check
is noted and the test goes on. Run by soft.sh; the results do not count as passes. scikit-learn's files are not changed."""
import ast
import json
import os
import pathlib
import traceback

import pytest

LISTED = {}
for text in (pathlib.Path(__file__).parent / "expected.txt").read_text().splitlines():
    if text and not text.startswith("#"):
        name, _, reason, _ = (p.strip() for p in text.split("|", 3))
        LISTED[name] = reason
notes = []


class Soft:
    """Notes what a check raises, and goes on."""

    def __init__(self, line):
        self.line = line

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if kind is None:
            notes.append((self.line, True, ""))
            return False
        if issubclass(kind, (pytest.skip.Exception, pytest.xfail.Exception, KeyboardInterrupt, SystemExit)):
            return False
        notes.append((self.line, False, f"{kind.__name__}: {error}"[:300]))
        return True


def is_check(node):
    if isinstance(node, ast.Assert):
        return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        return "assert" in ast.unparse(node.value.func)
    # Code in these blocks is there to raise or warn. Blocks that set names used later are checks all the same: what misses then stops the test.
    return isinstance(node, ast.With) and any("pytest.raises" in ast.unparse(i.context_expr) or "pytest.warns" in ast.unparse(i.context_expr) for i in node.items)


class Rewrite(ast.NodeTransformer):
    def visit(self, node):
        if isinstance(node, ast.stmt) and is_check(node):
            call = ast.Call(ast.Name("__soft", ast.Load()), [ast.Constant(node.lineno)], [])
            return ast.fix_missing_locations(ast.copy_location(ast.With([ast.withitem(call)], [node]), node))
        return self.generic_visit(node)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    items[:] = [i for i in items if i.nodeid.split("site-packages/sklearn/")[-1].split("[")[0] in LISTED]
    trees, done = {}, set()
    for i in items:
        f = i.obj
        path = f.__code__.co_filename
        if path not in trees:
            trees[path] = ast.parse(pathlib.Path(path).read_text())
        for node in ast.walk(trees[path]):
            if isinstance(node, ast.FunctionDef) and node.name == f.__name__:
                if node not in done:
                    done.add(node)
                    Rewrite().generic_visit(node)
                node.decorator_list = []
                ast.fix_missing_locations(node)
                space = {}
                f.__globals__["__soft"] = Soft
                exec(compile(ast.Module([node], []), path, "exec"), f.__globals__, space)
                i.obj = space[node.name]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    notes.clear()
    outcome = yield
    error = outcome.excinfo
    line = None
    if error:
        t = [e for e in traceback.extract_tb(error[2]) if e.filename.endswith(item.path.name)]
        line = t[-1].lineno if t else None
    with open(os.environ["SK_SOFT_LOG"], "a") as f:
        f.write(json.dumps({"id": item.nodeid.split("site-packages/sklearn/")[-1], "notes": notes, "stopped": [line, f"{error[0].__name__}: {error[1]}"[:300]] if error else None}) + "\n")
