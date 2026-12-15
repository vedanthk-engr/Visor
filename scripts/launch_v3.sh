#!/bin/sh
# V.I.S.O.R. v3: Mission Control + MuJoCo viewer + report
cd "$(dirname "$0")/.." || exit 1
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
exec "$PY" scripts/launch_v3.py "$@"
