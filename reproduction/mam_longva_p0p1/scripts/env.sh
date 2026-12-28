O=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
R=$(dirname "$(dirname "$O")")
export R O OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="" MPLCONFIGDIR=$O/large/mpl NUMBA_CACHE_DIR=$O/large/numba
export PY=$(realpath "$R/mam_reactor")/../.venv/bin/python
cd "$O"
