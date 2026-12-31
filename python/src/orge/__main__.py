"""python -m PACKAGE script.py [arguments], or -m PACKAGE -m module [arguments]: runs a program with our estimators in the place of scikit-learn's."""

import os
import runpy
import sys

from . import patch_sklearn


def main() -> None:
    package = __package__ or ""
    arguments = sys.argv[1:]
    as_module = arguments[:1] == ["-m"]
    arguments = arguments[as_module:]
    if not arguments or arguments[0] in ("-h", "--help"):
        print((__doc__ or "").replace("PACKAGE", package))
        raise SystemExit(0 if arguments else 2)
    patch_sklearn()
    sys.argv = arguments
    if as_module:
        runpy.run_module(arguments[0], run_name="__main__", alter_sys=True)
    else:
        # Python puts the folder of a script first in the path, and that of the caller for `-m`.
        sys.path[0] = os.path.dirname(os.path.abspath(arguments[0]))
        runpy.run_path(arguments[0], run_name="__main__")


if __name__ == "__main__":
    main()
