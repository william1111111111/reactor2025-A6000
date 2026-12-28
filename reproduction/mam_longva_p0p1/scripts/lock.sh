set -eu
source "$(dirname "$0")/env.sh"
for s in 1 2 3;do (
 until [ -e large/scores$s/complete ];do sleep 12;done
 case $s in
 1)m=E05;;
 2)m=E09;;
 3)m=E10;;
 esac
 "$PY" scripts/job.py E03_lock$s recomputed_stats large/scores$s configs/$m/selection.json "$PY" scripts/select.py $s
) & done
wait
