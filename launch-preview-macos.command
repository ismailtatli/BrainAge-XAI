#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [ ! -x .venv-preview/bin/python ]; then
    echo 'Run preview-setup first; see INSTALLATION.md / Önce önizleme kurulumunu yapın.' >&2
    exit 2
fi
.venv-preview/bin/python scripts/instructor.py preview "$@"
