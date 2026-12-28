set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 8>logs/resume.lock
flock -n 8 || { "$PY" scripts/status.py; exit 0; }
job(){ "$PY" scripts/job.py "$@"; }
if [[ -s REPORT.md && -s configs/verified.json && -s Mam-Reactor-LongVA-TEST.tar.gz ]];then
 "$PY" scripts/status.py
 exit 0
fi
if [[ ! -s scripts/tile.so ]];then
 g++ -march=native -O3 -ffp-contract=off -fopenmp -fPIC -shared scripts/tile.cpp -o scripts/tile.tmp
 mv scripts/tile.tmp scripts/tile.so
fi
if [[ ! -s large/scores1/complete || ! -s large/scores2/complete || ! -s large/scores3/complete ]];then
 bash scripts/lock.sh & pid=$!
 if ! pgrep -u "$(id -u)" -f 'python.*scripts/eval[.]py ' >/dev/null;then
  export NT=32 OMP_WAIT_POLICY=passive
  job E03_val_recovery reevaluated large/val1 large/scores2/complete "$PY" -u scripts/eval.py cpu_recovery
 fi
 wait "$pid"
fi
for s in 1 2 3;do
 case $s in 1)m=E05;;2)m=E09;;3)m=E10;;esac
 job E03_lock$s recomputed_stats large/scores$s configs/$m/selection.json "$PY" scripts/select.py "$s"
done
job E03_select recomputed_stats configs tables/val_seed_selected.csv "$PY" scripts/collect.py selection
job E01_retire_val recomputed_stats tables/val_seed_selected.csv configs/retired_val3.json "$PY" scripts/retire.py val
flock logs/continue.lock true
if [[ ! -s large/t_seeds/complete || ! -s large/t_main/complete || ! -s large/t_loss/complete ]];then bash scripts/continue.sh;fi
for stage in main loss seeds;do test -s large/t_$stage/complete;done
job E12_queries recomputed_stats large/t_main tables/queries.csv "$PY" scripts/collect.py queries
job E03_test recomputed_stats large/t_loss tables/test_ablation.csv "$PY" scripts/collect.py loss
job E09_seeds recomputed_stats large/t_seeds tables/seeds.csv "$PY" scripts/collect.py seeds
job E15_verify recomputed_stats tables configs/verified.json "$PY" scripts/verify.py
job E01_retire_test recomputed_stats configs/verified.json configs/retired_test3.json "$PY" scripts/retire.py test
job E15_report recomputed_stats configs/verified.json REPORT.md "$PY" scripts/publish_local.py
"$PY" scripts/package.py
