#!/bin/sh
# clean.sh PYTHON [PACKAGE...]: installs the built wheel and the packages in a new environment and runs the tests there.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
env=$here/.venv-clean
python=$1; shift
rm -rf "$env"
"$python" -m venv "$env"
"$env/bin/pip" install -q --disable-pip-version-check "$here"/dist/*.whl pytest "$@"
cd "$here/tests"
"$env/bin/python" -c "import orge, numpy, sys; print(sys.version.split()[0], 'numpy', numpy.__version__, orge.__file__)"
"$env/bin/python" -m pytest -q --tb=short -W ignore -p no:cacheprovider --rootdir="$here/tests" .
