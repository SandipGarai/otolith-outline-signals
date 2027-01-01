#!/usr/bin/env bash
# One command to reproduce everything: ./run_all.sh  [--gpu | --no-gpu]
# Uses .venv/bin/python if present, else python3. On a shared server, cap the
# number of CPU workers, e.g.  OTOLITH_N_JOBS=16 ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3 )}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$PY" run_all.py "$@"
