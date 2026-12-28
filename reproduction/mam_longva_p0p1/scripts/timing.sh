set -eu
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=1
until [ -f large/E09/done.json ];do sleep 8;done
"$PY" scripts/job.py E07_test inferred configs/test.csv configs/timing.json "$PY" -u scripts/timing.py
bash scripts/worker.sh 1
