"""Compares the logs of all runs with one matrix library with expected.txt and counts results per estimator: check.py [builtin|scipy|LIBRARY]
Fails on any unexpected failure or pass, and if a log is missing, older than the code, or from another matrix library.
check.py --current BACKEND FILE only says whether the log of a test file is current; --folder SIDE BACKEND names the folder of the logs."""
import collections
import json
import pathlib
import re
import subprocess
import sys

here = pathlib.Path(__file__).resolve().parent


def folder(side, backend):
    return "theirs" if side == "theirs" else "ours-" + backend.split("/")[-1].split(".")[0]


def path(backend, file):
    return here / "log" / folder("theirs" if backend == "theirs" else "ours", backend) / (file.replace("/", ".") + ".jsonl")


# What a result depends on: the package with its library, and the code that puts it in scikit-learn's place.
PACKAGE = here.parents[1] / "python" / "src" / "orge"
CODE = [PACKAGE / "liborge.so", *PACKAGE.rglob("*.py"), here / "adapter.py", here / "blood.py", here / "plugin.py"]
CHANGED = max(p.stat().st_mtime for p in CODE)


def problem(backend, file):
    log = path(backend, file)
    if not log.exists():
        return "no log"
    if log.stat().st_mtime < CHANGED:
        return "the log is older than the code"
    used = {json.loads(line)["backend"] for line in open(log)}
    if used - {backend if backend != "theirs" else None}:
        return f"the run used {used}"


if sys.argv[1:2] == ["--folder"]:
    print(folder(*sys.argv[2:4]))
    sys.exit()
if sys.argv[1:2] == ["--current"]:
    sys.exit(problem(*sys.argv[2:4]) is not None)
backend = sys.argv[1] if len(sys.argv) > 1 else "builtin"
expected = {}
for line in (here / "expected.txt").read_text().splitlines():
    if line and not line.startswith("#"):
        name, count, reason, words = (p.strip() for p in line.split("|", 3))
        assert name not in expected, name
        expected[name] = (int(count), reason)

ESTIMATORS = set(re.findall(r"^    (\w+) \w+=", (here.parent / "src/registry.blood").read_text(), re.M))
failed, bad = collections.Counter(), 0
files, names, reasons = {}, collections.defaultdict(collections.Counter), collections.Counter()
seen_files = set()
for file in subprocess.run([here / "files.sh"], capture_output=True, text=True, check=True).stdout.split():
    if why := problem(backend, file):
        print(f"{file}: {why}")
        bad += 1
        continue
    log = path(backend, file)
    count = collections.Counter()
    for r in {json.loads(line)["id"]: json.loads(line) for line in open(log)}.values():
        seen_files.add(r["id"].split("::")[0])
        outcome = r["outcome"]
        if outcome == "passed" and not r["fits"]:
            outcome = "not applicable"  # never reached Blood
        if outcome == "failed":
            name = r["id"].split("[")[0]
            failed[name] += 1
            if name not in expected:
                print("UNEXPECTED FAILURE", r["id"], r["type"], r["where"])
                bad += 1
            else:
                reasons[expected[name][1]] += 1
        count[outcome] += 1
        # A test that trains nothing in Blood counts for the estimators in its name, otherwise for its file.
        for n in r["names"] or set(re.findall(r"[A-Za-z_]+", r["id"].split("::", 1)[1])) & ESTIMATORS or ["(none named) " + r["id"].split("::")[0].split("/")[-1]]:
            names[n][outcome] += 1
    files[log.name[:-6]] = count
for name, (count, reason) in expected.items():
    if name.split("::")[0] in seen_files and failed[name] != count:
        print(f"{name}: {failed[name]} cases fail, {count} expected")
        bad += 1


def table(title, rows):
    print(f"\n{title:52} {'passed':>7} {'failed':>7} {'not appl.':>9} {'skipped':>8} {'xfail':>6}")
    for k, v in rows.items():
        print(f"{k:52} {v['passed']:7} {v['failed']:7} {v['not applicable']:9} {v['skipped']:8} {v['xfailed']:6}")


table("file", files)
table("estimator (a test counts for each it trains)", dict(sorted(names.items())))
print("\nfailures by reason:", dict(reasons))
print(f"{backend}: " + (f"{bad} PROBLEMS, see above" if bad else f"nothing unexpected in {len(files)} files"))
sys.exit(1 if bad else 0)
