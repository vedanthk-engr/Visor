#!/usr/bin/env bash
# quiet validation helper: scripts/v.sh TAG [validate_v3 args...]
export VISOR_QUIET=1
t=$1; shift
.venv/Scripts/python -W ignore scripts/validate_v3.py --tag "$t" "$@" 2>&1 | grep -E "^\[$t\]|^   [a-z]+: |Error|error" 
