"""How many threads a call may use. Results never depend on it."""

import multiprocessing
import threading

import joblib
from sklearn.utils._openmp_helpers import _openmp_effective_n_threads


def usual():
    """The number that scikit-learn's own parallel loops take: the processors that the process may use, OMP_NUM_THREADS, threadpoolctl's limit, or in a joblib worker its share."""
    return _openmp_effective_n_threads()


def count(n_jobs=None):
    """None is the usual number, or that of a surrounding `joblib.parallel_config`. Negative numbers count back from all processors, as in joblib."""
    if n_jobs == 0:
        raise ValueError("n_jobs == 0 in Parallel has no meaning")
    backend, context = joblib.parallel.get_active_backend()
    if multiprocessing.current_process().daemon:
        return 1  # a worker of a multiprocessing pool
    if backend.nesting_level:
        if threading.current_thread() is not threading.main_thread():
            return 1  # a thread of joblib: the others have work too
        return usual() if n_jobs is None or n_jobs < 0 else min(n_jobs, usual())
    if n_jobs is None:
        n_jobs = context
    if n_jobs is None:
        return usual()
    every = joblib.cpu_count()
    return max(1, every + 1 + n_jobs) if n_jobs < 0 else min(n_jobs, every)
