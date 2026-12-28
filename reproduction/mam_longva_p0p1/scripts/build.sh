set -eu
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=$2
exec 8>logs/build$1.lock
flock -n 8 || exit 0
for split in train val;do
 "$PY" scripts/job.py E01_${split}$1 inferred configs/$split.csv large/$split$1/complete.json "$PY" -u scripts/build.py "$1" "$split"
done
