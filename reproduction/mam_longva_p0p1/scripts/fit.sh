set -eu
source "$(dirname "$0")/env.sh"
s=$1
export CUDA_VISIBLE_DEVICES=$2
exec 7>logs/fit$s.lock
flock -n 7 || exit 0
until [ -e large/val$s/complete.json ];do sleep 8;done
case $s in
 1) list="E04 E03 E05";;
 2) list=E09;;
 3) list=E10;;
esac
for e in $list;do
 "$PY" scripts/job.py ${e}_fit trained large/train$s large/$e/done.json "$PY" -u scripts/fit.py $e
done
