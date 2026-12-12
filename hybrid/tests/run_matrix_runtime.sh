#!/usr/bin/env bash
set -euo pipefail
expected_version="${1:?Python major.minor required}"
: "${VEXDB_MATRIX_WHEELS:?Wheel directory required}"
mkdir -p build/hybrid-matrix
python -c 'import sys; assert ".".join(map(str,sys.version_info[:2])) == sys.argv[1]' "$expected_version"
python -m pip install "$VEXDB_MATRIX_WHEELS/"*.whl
# -I excludes the working tree: integration imports the installed wheel.
python -I hybrid/tests/matrix_api.py | tee "build/hybrid-matrix/python-$expected_version.log"
