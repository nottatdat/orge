"""Turns Python parameters into the `name=value` lines that orge reads."""

from ._np import np


THREADS = "nthread", "n_jobs", "thread_count"


def pairs(params):
    """Parameters as a list of names and values. A dictionary or a list of pairs; None as a value means the default."""
    given = params.items() if hasattr(params, "items") else params or ()
    return [(str(k), v) for k, v in given if v is not None]


def text(params, names):
    """The lines for orge. `names` are the features' names, for the parameters that may use them."""
    lines = []
    for key, value in params:
        if key == "eval_metric" and isinstance(value, (list, tuple)):
            lines += [(key, _plain(v)) for v in value]
        elif key == "monotone_constraints" and isinstance(value, dict):
            index = {_feature(k, names): v for k, v in value.items()}
            lines.append((key, _plain([index.get(i, 0) for i in range(max(index, default=-1) + 1)])))
        elif key == "interaction_constraints" and not isinstance(value, str):
            lines.append((key, _plain([[_feature(f, names) for f in group] for group in value])))
        elif key in THREADS and not isinstance(value, str) and value < 0:
            lines.append((key, "0"))
        else:
            lines.append((key, _plain(value)))
    for key, value in lines:
        if "\n" in key + value or "=" in key:
            raise ValueError(f"parameter {key!r} has an invalid name or value")
    return "\n".join(f"{k}={v}" for k, v in lines).encode()


def threads(params):
    """The number of threads for prediction, 0 for all."""
    return max(0, int(next((v for k, v in reversed(params) if k in THREADS), 0)))


def _feature(f, names):
    if not isinstance(f, str):
        return int(f)
    if not names or f not in names:
        raise ValueError(f"a constraint names the feature {f!r}, which is not in the data")
    return names.index(f)


def _plain(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return "[" + ",".join(_plain(v) for v in value) + "]"
    return str(value.item() if isinstance(value, np.generic) else value)
