"""Prints the failed checks of a run of soft.sh by reason and test: soft_report.py FILE.jsonl [reason]"""
import collections
import json
import pathlib
import sys

import sklearn
from soft import LISTED

root = pathlib.Path(sklearn.__file__).parent
groups = collections.OrderedDict()
for line in open(sys.argv[1]):
    r = json.loads(line)
    name = r["id"].split("[")[0]
    g = groups.setdefault(name, {"cases": 0, "clean": 0, "failed": collections.Counter(), "passed": 0, "stopped": collections.Counter(), "words": {}})
    g["cases"] += 1
    bad = {n[0]: n[2] for n in r["notes"] if not n[1]}
    g["passed"] += sum(n[1] for n in r["notes"])
    g["clean"] += not bad and not r["stopped"]
    for k, w in bad.items():
        g["failed"][k] += 1
        g["words"].setdefault(k, w)
    if r["stopped"]:
        g["stopped"][r["stopped"][0]] += 1
        g["words"].setdefault(r["stopped"][0], r["stopped"][1])
for name, g in groups.items():
    if len(sys.argv) > 2 and LISTED[name] != sys.argv[2]:
        continue
    print(f"{name} [{LISTED[name]}]: {g['cases']} cases, {g['clean']} without a failure, {g['passed']} checks passed")
    lines = (root / name.split("::")[0]).read_text().splitlines()
    for word in ("failed", "stopped"):
        for k, count in sorted(g[word].items(), key=lambda v: v[0] or 0):
            print(f"    {word} {count}x line {k}: {lines[k - 1].strip()[:110] if k else ''} | {' '.join(g['words'][k].split())[:170]}")
