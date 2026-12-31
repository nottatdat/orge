"""Lists the failures of a run, grouped by test function and message: failures.py FILE.jsonl [-a]"""
import collections
import json
import re
import sys

groups = collections.OrderedDict()
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r["outcome"] == "failed":
        key = (r["id"].split("[")[0].split("::", 1)[1], r["type"] + " " + r["where"], re.sub(r"[-\d.e+]+", "#", r["error"])[:int(sys.argv[2]) if len(sys.argv) > 2 else 160])
        groups.setdefault(key, []).append(r["id"].split("[", 1)[-1])
for (name, where, error), ids in groups.items():
    print(f"{len(ids):4} {name} | {where} | {error!r} | {ids[0][:60]}")
