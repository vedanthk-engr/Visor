#!/bin/sh
# Upgrade on/off ablations on the 14 standard validation scenes (same seeds, r0 checkpoint). Appends to
# results/v2/validation_log.csv; one JSON per run in results/v2/val_<tag>_sim.json.
PY=.venv/Scripts/python
$PY scripts/validate.py --tag abl_none --workers 4 --set touch=0 stall=0 conformal=0 value=0 ik_table=0
$PY scripts/validate.py --tag abl_noA  --workers 4 --set touch=0
$PY scripts/validate.py --tag abl_noC  --workers 4 --set stall=0
$PY scripts/validate.py --tag abl_noE  --workers 4 --set conformal=0
$PY scripts/validate.py --tag abl_plusB --workers 4 --set value=1
$PY scripts/validate.py --tag abl_plusJ --workers 4 --set ik_table=1
