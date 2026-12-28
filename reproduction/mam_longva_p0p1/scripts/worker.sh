set -eu
source "$(dirname "$0")/env.sh"
export NT=48 OMP_WAIT_POLICY=passive CUDA_VISIBLE_DEVICES=$1
unit=gpu
if [ "$1" = cpu ];then unit=cpu;fi
"$PY" scripts/job.py E12_parity_$1 recomputed_stats variable.cpp configs/parity_$1 bash -c '"$PY" scripts/check_eval.py "$1" && touch configs/parity_$1' _ "$1"
"$PY" scripts/job.py E12_dist_$1 reevaluated large/val1 large/scores1/complete "$PY" -u scripts/eval.py "$1"
