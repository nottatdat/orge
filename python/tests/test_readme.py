"""The examples in README.md run."""

import pathlib
import re

import pytest


def test_examples(monkeypatch, tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    readme = pathlib.Path(__file__).parents[1] / "README.md"
    monkeypatch.chdir(tmp_path)
    blocks, names = re.findall(r"```python\n(.*?)```", readme.read_text(encoding="utf-8"), re.DOTALL), {}
    assert len(blocks) == 11
    for block in blocks:
        exec(compile(block, "README.md", "exec"), names)
    names["orge"].set_config(backend="auto")
