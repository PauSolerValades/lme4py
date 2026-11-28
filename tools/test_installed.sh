#!/bin/sh
# Run the test suite against an *installed* lme4python (wheel or sdist), not the
# repository copy: pytest.ini's `pythonpath = .` would import ./lme4python, so the
# tests run from a copy with their own config, in a scrubbed environment.
# Usage: tools/test_installed.sh /path/to/venv/bin/python [pytest args...]
set -eu
py=$1; shift
repo=$(cd "$(dirname "$0")/.." && pwd)
run=$(mktemp -d "${TMPDIR:-/tmp}/lme4python-installed.XXXXXX")
trap 'rm -rf "$run"' EXIT
cp -r "$repo/tests" "$run/tests"
printf '[pytest]\ntestpaths = tests\npythonpath = tests\nmarkers =\n    slow: large-model tests\n' > "$run/pytest.ini"
cd "$run"
env -i PATH=/usr/bin:/bin LME4PYTHON_TEST_INSTALLED=1 "$py" -m pytest -p no:cacheprovider "$@"
