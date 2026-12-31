"""Threads and processes: same results everywhere, no hangs, and no more threads than processors."""
import os
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from estimators import data
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, cross_val_score

import orge.ensemble as E
import orge.linear_model as L
from orge import _threads

big = np.random.RandomState(0).rand(4000, 20)
target = big @ np.arange(20) + big[:, 0] ** 2


@pytest.mark.parametrize("m", [E.RandomForestRegressor(8, random_state=0), E.HistGradientBoostingRegressor(max_iter=10), L.Ridge(), L.LassoCV(), E.GradientBoostingRegressor(n_estimators=3)], ids=lambda m: type(m).__name__)
def test_results_do_not_depend_on_threads(m, monkeypatch):
    monkeypatch.setenv("ORGE_BACKEND", "builtin")
    out = []
    for n in ("1", "2", "7"):
        monkeypatch.setenv("OMP_NUM_THREADS", n)
        monkeypatch.setattr(_threads, "usual", lambda n=int(n): n)
        out.append(m.fit(big, target).predict(big))
    if "n_jobs" in m.get_params():
        out.append(m.set_params(n_jobs=3).fit(big, target).predict(big))
    assert all(np.array_equal(out[0], o) for o in out)


def work(seed):
    X, y = data("Ridge", seed=seed)
    a = E.RandomForestRegressor(5, random_state=seed).fit(X, y).predict(X)
    return a, L.Ridge().fit(X, y).predict(X), _threads.count(None), os.getpid()


@pytest.mark.parametrize("backend", ["loky", "threading", "multiprocessing"])
def test_joblib(backend):
    want = [work(i) for i in range(6)]
    got = Parallel(2, backend=backend)(delayed(work)(i) for i in range(6))
    for a, b in zip(want, got, strict=True):
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        assert b[2] * 2 <= max(2, os.cpu_count())
        assert (a[3] == b[3]) == (backend == "threading")


def test_two_threads_fit_at_once():
    want = [work(i)[:2] for i in range(8)]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda i: work(i)[:2], list(range(8)) * 3))
    for i, g in enumerate(got):
        assert all(np.array_equal(a, b) for a, b in zip(g, want[i % 8], strict=True))


def test_one_model_in_many_threads():
    m = E.RandomForestRegressor(20, random_state=0).fit(big, target)
    want = m.predict(big[:50])
    with ThreadPoolExecutor(8) as pool:
        assert all(np.array_equal(p, want) for p in pool.map(lambda i: m.predict(big[:50]), range(100)))


def test_other_threads_run_during_a_fit():
    ticks, stop = [], threading.Event()

    def tick():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.001)

    t = threading.Thread(target=tick)
    t.start()
    start = time.perf_counter()
    E.RandomForestRegressor(30, n_jobs=1, random_state=0).fit(big, target)
    end = time.perf_counter()
    stop.set()
    t.join()
    assert end - start < 0.05 or sum(start < x < end for x in ticks) > 5  # the lock of Python is free


def run(code):
    return subprocess.run([sys.executable, "-W", "ignore", "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=60)


def test_fork_after_threads():
    out = run("""
        import multiprocessing as mp, numpy as np, os
        import orge.ensemble as E, orge.linear_model as L
        X = np.random.RandomState(0).rand(3000, 10); y = X @ np.arange(10.0)
        m = E.RandomForestRegressor(8, n_jobs=3, random_state=0).fit(X, y)
        ridge = L.Ridge().fit(X, y)
        def child(n):
            a = E.RandomForestRegressor(8, n_jobs=n, random_state=0).fit(X, y).predict(X)
            assert np.array_equal(a, m.predict(X)) and np.array_equal(L.Ridge().fit(X, y).coef_, ridge.coef_)
            return True
        with mp.get_context("fork").Pool(2) as pool:
            print(pool.map_async(child, [1, 3, 3, 1]).get(40))
        print(child(3))
    """)
    assert out.stdout.split("\n")[:2] == ["[True, True, True, True]", "True"], out.stderr


def test_a_fork_during_a_prediction():
    # The lock of a model may be held by another thread when the process forks.
    out = run("""
        import os, threading, numpy as np, orge.ensemble as E
        X = np.random.RandomState(0).rand(3000, 10); y = X[:, 0]
        m = E.RandomForestRegressor(50, n_jobs=1, random_state=0).fit(X, y)
        stop = False
        def loop():
            while not stop: m.predict(X)
        t = threading.Thread(target=loop); t.start()
        bad = 0
        for i in range(10):
            pid = os.fork()
            if pid == 0:
                import signal; signal.alarm(10)
                m.predict(X[:5]); os._exit(0)
            bad += os.waitpid(pid, 0)[1] != 0
        stop = True; t.join()
        print("bad", bad)
    """)
    assert out.stdout.strip() == "bad 0", out.stdout + out.stderr


def test_nested_jobs():
    X, y = data("Ridge")
    search = GridSearchCV(E.RandomForestRegressor(5, n_jobs=2, random_state=0), {"max_depth": [2, 3]}, n_jobs=2, cv=2).fit(X, y)
    alone = GridSearchCV(E.RandomForestRegressor(5, random_state=0), {"max_depth": [2, 3]}, cv=2).fit(X, y)
    assert np.array_equal(search.cv_results_["mean_test_score"], alone.cv_results_["mean_test_score"])
    assert np.array_equal(cross_val_score(L.LassoCV(n_jobs=-1), X, y, n_jobs=2), cross_val_score(L.LassoCV(), X, y))


def test_interrupted_exit():
    # A program that ends while a thread still fits must not hang or crash.
    out = run("""
        import threading, numpy as np, orge.ensemble as E
        X = np.random.RandomState(0).rand(20000, 10); y = X[:, 0]
        threading.Thread(target=lambda: E.RandomForestRegressor(20, random_state=0).fit(X, y), daemon=True).start()
        print("end")
    """)
    assert out.returncode == 0 and out.stdout == "end\n", out.stderr
