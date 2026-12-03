#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [ ! -x .venv-instructor/bin/python ]; then
    echo 'Run setup-macos.command first / Önce setup-macos.command ile kurun.' >&2
    exit 2
fi
.venv-instructor/bin/python scripts/instructor.py launch "$@"
