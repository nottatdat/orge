"""How many threads a call may use. Results never depend on it."""

import functools
import multiprocessing
import os
import sys
import threading

try:
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
except ModuleNotFoundError:
    _openmp_effective_n_threads = None


@functools.cache
def _allowed() -> tuple[int, int]:
    """The processors that this process may use, and how many cores they are."""
    try:
        mine = os.sched_getaffinity(0)
    except AttributeError:
        return os.cpu_count() or 1, os.cpu_count() or 1
    share = len(mine)
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:  # The limit of a container.
            quota, period = f.read().split()
        share = min(share, max(1, -(-int(quota) // int(period)))) if quota != "max" else share
    except (OSError, ValueError):
        pass
    cores = set()
    for cpu in mine:
        try:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as f:
                cores.add(f.read())
        except OSError:
            cores.add(cpu)
    return share, min(share, len(cores))


def usual():
    """The number that scikit-learn's own parallel loops take: the cores that the process may use, OMP_NUM_THREADS, threadpoolctl's limit, or in a joblib worker its share.
    Without scikit-learn the first two."""
    if _openmp_effective_n_threads is not None:
        return _openmp_effective_n_threads()
    given = os.environ.get("OMP_NUM_THREADS", "").partition(",")[0].strip()
    return int(given) if given.isdigit() and int(given) else _allowed()[1]


def count(n_jobs=None):
    """None is the usual number, or that of a surrounding `joblib.parallel_config`. Negative numbers count back from all processors, as in joblib."""
    if n_jobs == 0:
        raise ValueError("n_jobs == 0 in Parallel has no meaning")
    joblib = sys.modules.get("joblib")  # Whoever uses it has imported it.
    backend, context = joblib.parallel.get_active_backend() if joblib else (None, None)
    if multiprocessing.current_process().daemon:
        return 1  # a worker of a multiprocessing pool
    if backend is not None and backend.nesting_level:
        if threading.current_thread() is not threading.main_thread():
            return 1  # a thread of joblib: the others have work too
        return usual() if n_jobs is None or n_jobs < 0 else min(n_jobs, usual())
    if n_jobs is None:
        n_jobs = context
    if n_jobs is None:
        return usual()
    every = joblib.cpu_count() if joblib else _allowed()[0]
    return max(1, every + 1 + n_jobs) if n_jobs < 0 else min(n_jobs, every)
