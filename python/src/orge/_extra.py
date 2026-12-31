"""Importing this first gives a clear error where scikit-learn is missing or too old. It brings SciPy, joblib and threadpoolctl. `import orge` alone needs none of them."""

import re

_HOW = 'pip install "pyorge[scikit-learn]"'
try:
    import sklearn
except ImportError as e:
    raise ImportError(f"this part of orge needs scikit-learn: {_HOW}") from e
if [int(n) for n in re.findall(r"\d+", sklearn.__version__)[:2]] < [1, 6]:
    raise ImportError(f"this part of orge needs scikit-learn 1.6 or newer, and {sklearn.__version__} is installed: {_HOW}")
