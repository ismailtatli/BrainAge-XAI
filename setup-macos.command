#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
trap 'code=$?; if [ "$code" -ne 0 ] && [ -t 0 ]; then read -r -p "Setup failed / Kurulum başarısız. Press Enter..." _; fi' EXIT
"${BRAINAGE_PYTHON:-python3.11}" scripts/instructor.py setup "$@"
