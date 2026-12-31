"""numpy and scipy.sparse, or our own small stand-ins where they are not installed. All other modules take `np` and `sp` from here."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import scipy.sparse as sp

    PLAIN = False
else:
    try:
        import numpy as np

        PLAIN = False
    except ModuleNotFoundError as e:
        if e.name != "numpy":
            raise
        from ._own import arrays as np

        PLAIN = True  # without numpy


def __getattr__(name: str) -> Any:
    """`sp` waits until it is asked for: SciPy takes a while to import, and boosting does not need it."""
    if name != "sp":
        raise AttributeError(name)
    global sp
    try:
        import scipy.sparse as sp
    except ModuleNotFoundError:
        from ._own import sparse as sp
    return sp


def values_of(x: Any, **options: Any) -> np.ndarray:
    """A column or an array of another library."""
    return x.to_numpy(**options) if not PLAIN and hasattr(x, "to_numpy") else np.asarray(x)
