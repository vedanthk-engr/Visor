#!/bin/sh
# V.I.S.O.R. v2 launcher (macOS/Linux): Mission Control + live MuJoCo viewer + report_v2.html
cd "$(dirname "$0")/.." || exit 1
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
exec "$PY" scripts/launch_all_v2.py "$@"
